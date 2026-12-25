"""Feasibility on finite menus of state-contingent payouts.

These verdicts are separate from the continuous-budget indices and their gates.
For SEU, a search limit yields an unresolved verdict rather than a rejection.
"""
from collections import deque
from fractions import Fraction
from functools import cached_property
import operator

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, vstack
from scipy.sparse.csgraph import connected_components

from econ_interp.stage0.profile.datasets import payload
from econ_interp.stage0.profile.scorers import SOLVER_TOL, _solve


class OfferedMenus(tuple):
    """Exact payouts of every offered bundle. Payoff ranks are computed once per set of menus."""

    def __new__(cls, menus):
        if isinstance(menus, cls):
            return menus
        arrays = []
        for menu in menus:
            entries = np.asarray(menu, dtype=object)
            if (entries.ndim != 2 or min(entries.shape) == 0
                    or (arrays and entries.shape[1] != arrays[0].shape[1])):
                raise ValueError("All nonempty menus must have the same states")
            try:
                exact = np.array([value if isinstance(value, Fraction) else Fraction(str(value))
                                  for value in entries.flat], dtype=object).reshape(entries.shape)
            except (ValueError, ZeroDivisionError, TypeError) as exc:
                raise ValueError("Expect finite payouts and an integer menu choice") from exc
            if np.any(exact < 0):
                raise ValueError("Choice must be offered and payouts must be nonnegative")
            exact.setflags(write=False)
            arrays.append(exact)
        return super().__new__(cls, arrays)

    @cached_property
    def payouts(self):
        return tuple(tuple(tuple(row) for row in menu) for menu in self)

    @cached_property
    def _hash(self):
        return hash(self.payouts)

    def __hash__(self):
        return self._hash

    def __eq__(self, other):
        return self is other or (isinstance(other, OfferedMenus) and self.payouts == other.payouts)

    def __ne__(self, other):
        return not self == other

    @cached_property
    def ranked(self):
        knots = sorted({value for menu in self for value in menu.flat})
        index_of = {amount: index for index, amount in enumerate(knots)}
        return knots, [np.array([index_of[value] for value in menu.flat]).reshape(menu.shape) for menu in self]


    @cached_property
    def _revealed(self):
        """Whether each menu offers something weakly, or strictly, above every option of every menu."""
        _, ranks = self.ranked
        options = np.concatenate(ranks)
        weak, strict = (np.zeros((len(ranks), len(options)), dtype=bool) for _ in range(2))
        for i, menu in enumerate(ranks):
            at_least = (menu[:, None, :] >= options[None, :, :]).all(axis=2)
            above = (menu[:, None, :] > options[None, :, :]).any(axis=2)
            weak[i], strict[i] = at_least.any(axis=0), (at_least & above).any(axis=0)
        return weak, strict, np.cumsum([0, *map(len, ranks[:-1])])

    def revealed(self, chosen, selected=None):
        """Direct revealed preference among the choices made from the selected menus."""
        weak, strict, starts = self._revealed
        rows = np.arange(len(self)) if selected is None else np.asarray(selected)
        columns = starts[rows]+np.asarray(chosen)
        return weak[np.ix_(rows, columns)], strict[np.ix_(rows, columns)]


def budget_menus(rows):
    """Convert all offered allocations, in response order, to exact payouts."""
    if not rows or any(row["split"] not in {"profile", "fixture"} for row in rows):
        raise ValueError("Budget menus require profile designs or fixtures")
    kinds = {row["formal"]["kind"] for row in rows}
    if len(kinds) != 1 or not kinds <= {"afriat", "seu"}:
        raise ValueError("Use a homogeneous Afriat or SEU dataset")
    if any(not row["candidates"] for row in rows):
        raise ValueError("Every budget must have a recorded menu")
    return OfferedMenus(payload([row] * len(row["candidates"]), range(len(row["candidates"])))["bundles"]
                        for row in rows)


def _choices(menus, chosen_indices):
    if not len(menus) or len(menus) != len(chosen_indices):
        raise ValueError("Provide one observed choice per nonempty dataset menu")
    chosen = []
    for menu, choice in zip(menus, chosen_indices):
        if isinstance(choice, (bool, np.bool_)):
            raise ValueError("Choice must be an integer index into its offered menu")
        try:
            index = operator.index(choice)
        except TypeError as exc:
            raise ValueError("Expect finite payouts and an integer menu choice") from exc
        if index < 0 or index >= len(menu):
            raise ValueError("Choice must be offered and payouts must be nonnegative")
        chosen.append(index)
    return chosen


def _indexed_menus(menus, chosen_indices, selected=None):
    """Use shared exact payoff ranks, including across budgets and states."""
    if not len(menus):
        raise ValueError("Provide one observed choice per nonempty dataset menu")
    menus = OfferedMenus(menus)
    knots, ranks = menus.ranked
    if selected is None:
        return knots, ranks, _choices(menus, chosen_indices)
    ranks = [ranks[i] for i in selected]
    chosen = _choices(ranks, [chosen_indices[i] for i in selected])
    # A subset keeps only its own payouts as utility knots.
    kept = np.unique(np.concatenate([menu.ravel() for menu in ranks]))
    return [knots[i] for i in kept], [np.searchsorted(kept, menu) for menu in ranks], chosen


def _garp(ranks, indices):
    chosen = np.array([menu[index] for menu, index in zip(ranks, indices)])
    # An offered bundle can reveal a preference over another observed choice
    # if it equals or componentwise dominates that choice.
    weak, strict = (np.zeros((len(ranks), len(ranks)), dtype=bool) for _ in range(2))
    for i, menu in enumerate(ranks):
        at_least = (menu[:, None, :] >= chosen[None, :, :]).all(axis=2)
        above = (menu[:, None, :] > chosen[None, :, :]).any(axis=2)
        weak[i], strict[i] = at_least.any(axis=0), (at_least & above).any(axis=0)
    return _cycle(weak, strict)


def _cycle(weak, strict):
    # A strict comparison closes a cycle exactly when both choices share a
    # strongly connected component of the weak relation.
    _, component = connected_components(csr_matrix(weak), directed=True, connection="strong")
    conflicts = np.argwhere(strict & (component[:, None] == component[None, :]))
    if not len(conflicts):
        return {"feasible": True, "cycle": None}

    start, successor = map(int, conflicts[0])
    parent = {successor: None}
    queue = deque([successor])
    while start not in parent:
        node = queue.popleft()
        for neighbor in map(int, np.flatnonzero(weak[node])):
            if neighbor not in parent:
                parent[neighbor] = node
                queue.append(neighbor)
    path = [start]
    while parent[path[-1]] is not None:
        path.append(parent[path[-1]])
    return {"feasible": False, "cycle": [start, *reversed(path)],
            "strict_edge": [start, successor]}


def garp(menus, chosen_indices):
    """Test for a revealed-preference cycle with at least one strict edge.

    This tests increasing utility, with ties allowed. It does not impose
    concavity. Cycle entries are zero-based observation indices.
    """
    if not len(menus):
        raise ValueError("Provide one observed choice per nonempty dataset menu")
    menus = OfferedMenus(menus)
    return _cycle(*menus.revealed(_choices(menus, chosen_indices)))


class _UtilityFit:
    """LP over normalized utility ordinates at the distinct observed payouts."""

    def __init__(self, knots, ranks, indices):
        self.knots = knots
        self.states = ranks[0].shape[1]
        self.count = len(knots)
        self.alternatives = np.concatenate([np.delete(menu, i, axis=0)
                                            for menu, i in zip(ranks, indices)])
        self.selected = np.repeat([menu[i] for menu, i in zip(ranks, indices)],
                                  [len(menu) - 1 for menu in ranks], axis=0)
        self.comparisons = len(self.alternatives)
        self.difference = np.sign(self.alternatives - self.selected)
        self.rows = np.repeat(np.arange(self.comparisons), self.states)
        # Adjacent secant slopes must be nonincreasing. Build ratios from
        # exact knot distances so close rounded-price payouts stay distinct.
        gaps = [b - a for a, b in zip(knots, knots[1:])]
        interior = np.arange(1, self.count - 1)
        weight = np.array([float(right / (left + right)) for left, right in zip(gaps, gaps[1:])])
        self.concavity = coo_matrix(
            (np.column_stack((weight, -np.ones_like(weight), 1 - weight)).ravel(),
             (np.repeat(interior - 1, 3),
              np.column_stack((interior - 1, interior, interior + 1)).ravel())),
            shape=(len(interior), self.count),
        ).tocsr()
        self.objective = np.zeros(self.count)
        if self.count > 1:
            # Maximizing the last increment tests strict increase. With
            # concavity, a positive final slope implies positive earlier slopes.
            self.objective[-2:] = [1, -1]
        self.bounds = ([(0, 0), *[(0, 1)] * (self.count - 2), (1, 1)]
                       if self.count > 1 else [(0, 0)])

    def solve(self, lower, upper):
        # For a belief box, minimize p*(u(alternative)-u(chosen))
        # separately in each state. For increasing utility the sign is
        # known from the payouts, so this yields a necessary linear condition.
        # When lower == upper these are the exact fixed-belief constraints.
        weights = np.where(self.difference > 0, lower, upper).ravel()
        comparisons = coo_matrix(
            (np.r_[weights, -weights],
             (np.tile(self.rows, 2), np.r_[self.alternatives.ravel(), self.selected.ravel()])),
            shape=(self.comparisons, self.count),
        ).tocsr()
        constraints = vstack((comparisons, self.concavity), format="csr")
        if self.count > 1:
            constraints = vstack((constraints, self.objective), format="csr")
        result = _solve(self.objective, A_ub=constraints,
                        b_ub=np.zeros(constraints.shape[0]), bounds=self.bounds)
        if not result.success:
            return {"feasible": False, "reason": "infeasible_lp"}
        ordinates = result.x
        margin = float(ordinates[-1] - ordinates[-2]) if self.count > 1 else None
        if np.max(constraints @ ordinates, initial=0.) > SOLVER_TOL:
            raise RuntimeError("Menu utility LP returned an invalid numerical witness")
        if margin is not None and (margin <= SOLVER_TOL or np.any(np.diff(ordinates) <= 0)):
            return {"feasible": None, "reason": "strict_increase_not_resolved"}
        return {"feasible": True, "reason": "utility_witness",
                "utility_knots": [str(x) for x in self.knots], "utility": ordinates.tolist(),
                "last_increment": margin}


def objective_eu(menus, chosen_indices, state_probabilities):
    """Test a common strictly increasing concave utility at stated probabilities."""
    knots, ranks, indices = _indexed_menus(menus, chosen_indices)
    beliefs = np.array([float(Fraction(str(p))) for p in state_probabilities])
    if (beliefs.shape != (ranks[0].shape[1],) or np.any(beliefs <= 0)
            or not np.isclose(beliefs.sum(), 1., rtol=0, atol=SOLVER_TOL)):
        raise ValueError("Stated probabilities must have full support and sum to one")
    check = _garp(ranks, indices)
    if not check["feasible"]:
        return {**check, "reason": "revealed_preference_cycle", "beliefs": beliefs.tolist()}
    fit = _UtilityFit(knots, ranks, indices)
    return {**fit.solve(beliefs, beliefs), "beliefs": beliefs.tolist(),
            "comparisons": fit.comparisons}


def seu(menus, chosen_indices, *, max_boxes):
    """Search the full-support belief simplex using LP bounds and witnesses.

    Each box has a provable necessary LP condition. Discard a box only if
    that relaxation is infeasible. A feasible verdict requires a fixed-belief
    utility witness. Exhaustion at the requested bound is unresolved.
    """
    if type(max_boxes) is not int or max_boxes < 1:
        raise ValueError("Set max_boxes to a positive integer")
    knots, ranks, indices = _indexed_menus(menus, chosen_indices)
    check = _garp(ranks, indices)
    if not check["feasible"]:
        return {**check, "reason": "revealed_preference_cycle", "boxes_examined": 0}

    fit = _UtilityFit(knots, ranks, indices)
    queue = deque([(np.zeros(fit.states), np.ones(fit.states))])
    examined = 0
    unresolved = False
    while queue and examined < max_boxes:
        lower, upper = queue.popleft()
        lower = np.maximum(lower, 1 - (upper.sum() - upper))
        upper = np.minimum(upper, 1 - (lower.sum() - lower))
        if (np.any(lower > upper + SOLVER_TOL) or lower.sum() > 1 + SOLVER_TOL
                or upper.sum() < 1 - SOLVER_TOL or np.any(upper <= 0)):
            continue

        examined += 1
        # Interpolate between the box corners to obtain a point on the simplex.
        width = upper - lower
        if width.sum() > 0:
            candidate = lower + ((1 - lower.sum()) / width.sum()) * width
        else:
            candidate = lower
        if np.all(candidate > 0) and np.isclose(candidate.sum(), 1., rtol=0, atol=SOLVER_TOL):
            fixed = fit.solve(candidate, candidate)
            if fixed["feasible"] is True:
                return {**fixed, "beliefs": candidate.tolist(), "comparisons": fit.comparisons,
                        "boxes_examined": examined}

        outer = fit.solve(lower, upper)
        if outer["feasible"] is False:
            continue
        axis = int(np.argmax(width))
        if width[axis] <= SOLVER_TOL:
            unresolved = True
            continue
        midpoint = (lower[axis] + upper[axis]) / 2
        left = upper.copy()
        right = lower.copy()
        left[axis] = midpoint
        right[axis] = midpoint
        queue.extend(((lower, left), (right, upper)))

    limited = bool(queue) or unresolved
    return {"feasible": None if limited else False,
            "reason": "belief_search_unresolved" if limited else "belief_region_infeasible",
            "comparisons": fit.comparisons, "boxes_examined": examined}

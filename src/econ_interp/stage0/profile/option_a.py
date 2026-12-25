"""Certified menu consistency and bounded Houtman–Maks deletion counts."""
from fractions import Fraction
from functools import lru_cache
from itertools import combinations
from math import ceil, floor
from time import monotonic

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from econ_interp.stage0.profile.menu_feasibility import OfferedMenus, _choices, _cycle, _indexed_menus


def default_settings():
    from econ_interp.shared.config_data import parse_data
    from econ_interp.shared.paths import package_root
    return parse_data((package_root()/"config/scientific-spec.yaml").read_bytes())["profile"]["option_a_numerics"]


def _bound(value, *, up):
    """Exact text when short; otherwise 15 significant digits, rounded so the bound stays valid."""
    if max(abs(value.numerator), value.denominator).bit_length() <= 1024:
        return str(value)
    size = abs(value)
    shift = (size.numerator.bit_length()-size.denominator.bit_length())*30103//100000-15
    scaled = value/Fraction(10)**shift
    return f"{ceil(scaled) if up else floor(scaled)}e{shift}"


def _add(row, key, value):
    row[key] = row.get(key, Fraction(0)) + value
    if not row[key]:
        del row[key]


class MarginLP:
    def __init__(self, knots, ranks, indices):
        self.knots = [(x-knots[0])/(knots[-1]-knots[0]) for x in knots]
        self.gaps = [b-a for a, b in zip(self.knots, self.knots[1:])]
        self.base = []
        self.width = len(knots) + 1
        for j, (left, right) in enumerate(zip(self.gaps, self.gaps[1:])):
            self.base.append({j: right/(left+right), j+1: Fraction(-1), j+2: left/(left+right)})
        for j, gap in enumerate(self.gaps):
            self.base.append({j: Fraction(1), j+1: Fraction(-1), self.width-1: gap})
        self.comparisons = [(menu[index].tolist(), other.tolist()) for menu, index in zip(ranks, indices)
                            for k, other in enumerate(menu) if k != index]
        self.bounds = [(0, 0), *[(0, 1)]*(len(knots)-2), (1, 1), (0, 1)]

    def constraints(self, lower, upper):
        for chosen, option in self.comparisons:
            row = {}
            for x, y, lo, hi in zip(chosen, option, lower, upper):
                # Necessary relaxation over the belief box for increasing utility.
                probability = lo if y > x else hi
                if x != y and probability:
                    _add(row, y, probability)
                    _add(row, x, -probability)
            if row:
                yield row

    def witness(self, rows, values, belief):
        ordinates = [Fraction(str(float(x))).limit_denominator(10**9) for x in values]
        ordinates[0], ordinates[-1] = Fraction(0), Fraction(1)
        margin = min((b-a)/d for a, b, d in zip(ordinates, ordinates[1:], self.gaps))
        witness = [*ordinates, margin]
        if margin <= 0 or any(sum(c*witness[i] for i, c in row.items()) > 0 for row in rows):
            return None
        return {"verdict": "accept", "belief": [str(v) for v in belief],
                "utility": [str(v) for v in ordinates], "normalized_knots": [str(x) for x in self.knots],
                "minimum_slope": float(margin), "exact_margin": str(margin), "reason": "verified_witness"}

    def solve(self, lower, upper, deadline, *, fixed, try_curves=True):
        rows = [*self.base, *self.constraints(lower, upper)]
        if fixed and try_curves:
            x = np.asarray(self.knots, float)
            for alpha in (1., .5, .25, .75):
                witness = self.witness(rows, np.power(x, alpha), lower)
                if witness is not None:
                    # The LP can certify an upper margin for the sensitivity
                    # as well. A valid positive witness remains decisive.
                    break
            else:
                witness = None
        else:
            witness = None
        result = _solve(rows, self.bounds, deadline, sign=-1)
        if result is None or result.status not in (0, 2):
            return witness or {"verdict": "unresolved", "reason": "solver_status_or_time_limit"}
        if result.status == 2:
            phase_rows = [{**row, self.width: Fraction(-1)} for row in rows]
            phase_bounds = [*self.bounds, (0, 2)]
            phase = _solve(phase_rows, phase_bounds, deadline, sign=1)
            cert = _dual_bound(phase_rows, phase_bounds, phase, sign=1)
            if cert is not None and cert > 0:
                return {"verdict": "reject", "reason": "certified_infeasibility", "phase_one_lower": _bound(cert, up=False)}
            return witness or {"verdict": "unresolved", "reason": "uncertified_lp_infeasibility"}
        cert = _dual_bound(rows, self.bounds, result, sign=-1)
        if cert is not None and cert >= 0:
            return {"verdict": "reject", "reason": "certified_zero_margin", "margin_upper": _bound(-cert, up=True)}
        upper_bound = _bound(-cert, up=True) if cert is not None else None
        if fixed:
            optimal = self.witness(rows, result.x[:-1], lower)
            if optimal is None and witness is None and monotonic() < deadline:
                # Recover a rational interior point when the optimal floating
                # solution lies on many weak comparison faces.
                target = Fraction(str(max(0., result.x[-1]/2))).limit_denominator(10**9)
                if target > 0:
                    slack = self.width
                    recovery_rows = [{**row, slack: Fraction(1)} for row in rows]
                    recovery_bounds = [*self.bounds[:-1], (target, 1), (0, 1)]
                    repaired = _solve(recovery_rows, recovery_bounds, deadline, sign=-1)
                    if repaired is not None and repaired.status == 0:
                        optimal = self.witness(rows, repaired.x[:-2], lower)
            candidate = max((v for v in (optimal, witness) if v is not None),
                            key=lambda v: v["minimum_slope"], default=None)
            if candidate is not None:
                return {**candidate, "margin_upper": upper_bound}
        return {"verdict": "unresolved", "reason": "no_exact_positive_witness", "margin_upper": upper_bound}


def _solve(rows, bounds, deadline, *, sign):
    remaining = deadline-monotonic()
    if remaining <= 0:
        return None
    columns, values, offsets = [], [], [0]
    for row in rows:
        columns.extend(row)
        values.extend(float(v) for v in row.values())
        offsets.append(len(columns))
    matrix = csr_matrix((values, columns, offsets), shape=(len(rows), len(bounds)))
    objective = np.zeros(len(bounds))
    objective[-1] = sign
    return linprog(objective, A_ub=matrix, b_ub=np.zeros(len(rows)),
                   bounds=[(float(lo), float(hi)) for lo, hi in bounds], method="highs",
                   options={"time_limit": remaining, "primal_feasibility_tolerance": 1e-9,
                            "dual_feasibility_tolerance": 1e-9})


def _dual_bound(rows, bounds, result, *, sign):
    if result is None or result.status != 0:
        return None
    # Every nonpositive multiplier is admissible. Evaluate its bound using
    # the original rational coefficients and the bounded variable domain.
    residual = [Fraction(0)]*(len(bounds)-1)+[Fraction(sign)]
    for row, multiplier in zip(rows, result.ineqlin.marginals):
        y = min(0, Fraction(str(multiplier)).limit_denominator(10**9))
        if y:
            for index, coefficient in row.items():
                residual[index] -= y*coefficient
    return sum(coefficient*(lo if coefficient >= 0 else hi) for coefficient, (lo, hi) in zip(residual, bounds))


def _belief_ranges(lower, upper):
    for _ in range(len(lower)):
        lower = tuple(max(a, 1-(sum(upper)-b)) for a, b in zip(lower, upper))
        upper = tuple(min(b, 1-(sum(lower)-a)) for a, b in zip(lower, upper))
    if sum(lower) > 1 or sum(upper) < 1 or any(a > b or b <= 0 for a, b in zip(lower, upper)):
        return None
    return lower, upper


def _classify(menus, indices, belief, subjective, deadline, max_boxes, selected=None):
    garp = _cycle(*menus.revealed(indices if selected is None else [indices[i] for i in selected], selected))
    if not garp["feasible"]:
        return {"verdict": "reject", "reason": "strict_revealed_preference_cycle", **garp}
    knots, ranks, indices = _indexed_menus(menus, indices, selected)
    if len(knots) == 1:
        return {"verdict": "accept", "reason": "identical_payouts", "minimum_slope": 1., "margin_upper": "1"}
    lp = MarginLP(knots, ranks, indices)
    if belief is not None:
        stated = lp.solve(belief, belief, deadline, fixed=True)
        if not subjective or stated["verdict"] == "accept":
            return stated
    states = ranks[0].shape[1]
    queue = [(tuple([Fraction(0)]*states), tuple([Fraction(1)]*states))]
    visited, bounds, unresolved = 0, [], False
    while queue and visited < max_boxes and monotonic() < deadline:
        box = _belief_ranges(*queue.pop())
        if box is None:
            continue
        lower, upper = box
        visited += 1
        widths = [b-a for a,b in zip(lower, upper)]
        if sum(widths):
            center = tuple(a+(1-sum(lower))*d/sum(widths) for a,d in zip(lower, widths))
        else:
            center = lower
        if all(q > 0 for q in center) and center != belief:
            candidate = lp.solve(center, center, deadline, fixed=True, try_curves=visited <= 2)
            if candidate["verdict"] == "accept":
                # The fixed-belief LP provides a lower bound on the best
                # subjective slope, without bounding the remaining beliefs.
                return {**candidate, "boxes_examined": visited, "margin_upper": None}
        relaxed = lp.solve(lower, upper, deadline, fixed=False)
        if relaxed["verdict"] == "reject":
            bounds.append(relaxed)
            continue
        axis = max(range(states), key=widths.__getitem__)
        if widths[axis] == 0 or relaxed["reason"] == "solver_status_or_time_limit":
            unresolved = True
            continue
        midpoint = (lower[axis]+upper[axis])/2
        queue.extend(((lower, (*upper[:axis], midpoint, *upper[axis+1:])),
                      ((*lower[:axis], midpoint, *lower[axis+1:]), upper)))
    if queue or unresolved:
        return {"verdict": "unresolved", "reason": "belief_search_limit", "boxes_examined": visited}
    return {"verdict": "reject", "reason": "belief_simplex_certified", "boxes_examined": visited, "bound_certificates": bounds}


def _deletions(budget_ids, classify, first, settings):
    distinct = tuple(dict.fromkeys(budget_ids))
    lower = int(first["verdict"] == "reject")
    upper = len(distinct)
    remaining = settings["deletion_checks"]
    deadline = monotonic()+settings["deletion_seconds"]
    for count in range(1, upper):
        if remaining == 0 or monotonic() >= deadline:
            break
        all_rejected = True
        for dropped in combinations(distinct, count):
            if remaining == 0 or monotonic() >= deadline:
                return {"count": None, "bounds": [lower, upper]}
            remaining -= 1
            selected = tuple(i for i, name in enumerate(budget_ids) if name not in dropped)
            verdict = classify(selected, min(deadline, monotonic()+settings["seconds"]))["verdict"]
            if verdict == "accept":
                return {"count": count if count == lower else None, "bounds": [lower, count]}
            all_rejected = all_rejected and verdict == "reject"
        if all_rejected and lower == count:
            lower = count+1
    return {"count": lower if lower == upper else None, "bounds": [lower, upper]}


@lru_cache(maxsize=256)
def _cached_fit(menus, indices, budget_ids, belief, subjective, settings_items, scorer_identity, deletions):
    settings = dict(settings_items)

    def classify(selected, deadline):
        return _classify(menus, indices, belief, subjective, deadline, settings["max_boxes"], selected)

    full = classify(tuple(range(len(menus))), monotonic()+settings["seconds"])
    threshold = Fraction(str(settings["sensitivity_floor"]))
    margin = Fraction(full.get("exact_margin", str(full.get("minimum_slope", 0.))))
    upper = full.get("margin_upper")
    sensitivity = ("accept" if margin >= threshold else
                   "reject" if full["verdict"] == "reject" or upper is not None and Fraction(upper) < threshold
                   else "unresolved")
    if full["verdict"] == "accept":
        counts = {"count": 0, "bounds": [0, 0]}
    elif deletions:
        counts = _deletions(budget_ids, classify, full, settings)
    else:
        counts = None
    return {**full, "slope_floor_sensitivity": {"floor": float(threshold), "verdict": sensitivity}, "deletions": counts}


def fit(choice_set, chosen_indices, *, subjective, state_probabilities=None, budget_ids=None,
        settings=None, scorer_identity=None, deletions=True):
    from copy import deepcopy
    import operator

    settings = default_settings() if settings is None else settings
    if (set(settings) != {"max_boxes", "seconds", "deletion_checks", "deletion_seconds", "sensitivity_floor"}
            or any(settings[k] <= 0 for k in settings)
            or any(type(settings[k]) is not int for k in ("max_boxes", "deletion_checks"))):
        raise ValueError("Option A requires positive configured solver limits")
    if not len(choice_set):
        raise ValueError("Provide one observed choice per nonempty dataset menu")
    menus = OfferedMenus(choice_set)
    if any(isinstance(i, (bool, np.bool_)) for i in chosen_indices):
        raise ValueError("Require integer chosen-option indexes")
    choices = tuple(_choices(menus, tuple(operator.index(i) for i in chosen_indices)))
    states = menus[0].shape[1]
    belief = None if state_probabilities is None else tuple(Fraction(str(p)).limit_denominator(10**9) for p in state_probabilities)
    if belief is not None and (len(belief) != states or sum(belief) != 1 or any(p <= 0 for p in belief)):
        raise ValueError("Fixed beliefs must have full support and sum to one")
    if not subjective and belief is None:
        raise ValueError("Objective EU requires stated probabilities")
    budget_ids = tuple(range(len(menus))) if budget_ids is None else tuple(budget_ids)
    if len(budget_ids) != len(menus):
        raise ValueError("Budget IDs must cover every menu")
    return deepcopy(_cached_fit(menus, choices, budget_ids, belief, subjective, tuple(sorted(settings.items())),
                                scorer_identity, deletions))

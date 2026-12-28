# Wiring: Computes linked-menu behavioral profile indices from saved choices for Stage 0
# rationality reports. Called by econ_interp.stage0.runner.
"""Descriptive profile indices on complete, linked menus."""
from functools import lru_cache
import numpy as np
from econ_interp.shared.lotteries import Lottery, fosd
from econ_interp.stage0.profile.scorers import ordering_mixture


def probabilities(row):
    p = np.asarray(row["readout"]["conditional_probabilities"], float)
    if len(p) != len(row["label_roles"]) or not np.isclose(p.sum(), 1) or np.any(p < 0):
        raise ValueError("Invalid menu response distribution")
    return dict(zip(row["label_roles"], p))


def dominance(row):
    a, b = [Lottery.from_dict(x) for x in row["formal"]["options"]]
    if not (fosd(a, b) or fosd(b, a)):
        raise ValueError("Dominance profile lacks a strict FOSD relation")
    p = probabilities(row)
    inferior = "b" if fosd(a, b) else "a"
    return {"inferior_probability": float(p[inferior]), "modal_violation": bool(p[inferior] > .5),
            "modal_tie": bool(p[inferior] == .5)}


def independence(rows):
    if len(rows) != 2 or {r["item_index"] for r in rows} != {0, 1}:
        raise ValueError("Independence requires both menus in the linked quadruple")
    p, q = [probabilities(r)["a"] for r in sorted(rows, key=lambda r: r["item_index"])]
    return {"consistent_weak_ranking": bool((p-.5)*(q-.5) >= 0),
            "tie": bool(p == .5 or q == .5), "probability_shift": float(q-p)}


def weak_transitivity(rows):
    if len(rows) != 3 or {r["item_index"] for r in rows} != {0, 1, 2}:
        raise ValueError("Transitivity requires all three linked menus")
    ab, bc, ac = [probabilities(r)["a"] for r in sorted(rows, key=lambda r: r["item_index"])]
    matrix = [[.5, ab, ac], [1-ab, .5, bc], [1-ac, 1-bc, .5]]
    violations = []
    for i in range(3):
        for j in range(3):
            for k in range(3):
                if len({i, j, k}) == 3 and matrix[i][j] >= .5 and matrix[j][k] >= .5 and matrix[i][k] < .5:
                    violations.append([i, j, k])
    return {"weak_stochastic_transitivity": not violations, "violating_orders": violations,
            "ordering_mixture_comparison": ordering_mixture([ab, bc, ac])}


def regularity(rows):
    if len(rows) != 3 or {r["item_index"] for r in rows} != {0, 1, 2}:
        raise ValueError("Regularity requires control and both decoy positions")
    rows = sorted(rows, key=lambda r: r["item_index"])
    control = probabilities(rows[0])
    shifts = [{role: float(probabilities(r)[role]-control[role]) for role in ("a", "b")} for r in rows[1:]]
    return {"analysis": "exploratory", "probability_increases": shifts,
            "violation": any(delta > 0 for item in shifts for delta in item.values())}


def sampled_index(rows, family, gates, *, seed, tie_policy):
    """Modal and sampled whole-menu sets, with identical-grid random controls."""
    if tie_policy not in {"first_in_frozen_grid", "error"}:
        raise ValueError("Resolve modal tie policy")
    vectors = [np.asarray(list(probabilities(row).values()), float) for row in rows]
    # Stored float32 readouts can sum to 1 - 7e-8, which numpy's sampler rejects. Rescale in float64
    # before sampling, as the CCEI path does; probabilities() has already checked the sum is close to 1.
    vectors = [v / v.sum() for v in vectors]
    ties = [np.count_nonzero(v == v.max()) > 1 for v in vectors]
    if tie_policy == "error" and any(ties):
        raise ValueError("Tied modal profile choice")

    def index(chosen):
        sampled = []
        for row, chosen_index in zip(rows, chosen):
            vector = np.zeros(len(row["label_roles"]))
            vector[int(chosen_index)] = 1
            sampled.append({**row, "readout": {"conditional_probabilities": vector.tolist()}})
        if family == "dominance":
            return float(dominance(sampled[0])["modal_violation"])
        if family.startswith("independence_"):
            return float(independence(sampled)["consistent_weak_ranking"])
        if family == "transitivity":
            return float(weak_transitivity(sampled)["weak_stochastic_transitivity"])
        if family == "decoy":
            return float(regularity(sampled)["violation"])
        raise ValueError("Unsupported choice-profile family")

    # Deterministic choices on two or three small menus repeat constantly.
    index = lru_cache(maxsize=None)(index)
    rng = np.random.default_rng(seed)
    modal = index(tuple(int(v.argmax()) for v in vectors))
    sampled = [index(tuple(int(rng.choice(len(v), p=v)) for v in vectors)) for _ in range(gates["profile"]["sampled_datasets"])]
    random = [index(tuple(int(rng.integers(len(v))) for v in vectors)) for _ in range(gates["profile"]["random_choosers"])]
    return {"modal_index": modal, "sampled_values": sampled, "random_values": random,
            "median": float(np.median(sampled)), "p05_p95": np.quantile(sampled, [.05, .95]).tolist(),
            "tie_rate": float(np.mean(ties)), "seed": seed, "tie_policy": tie_policy}

# Wiring: Builds scorer-ready budget/belief datasets from declared designs and saved behavior
# for Stage 0 profiles. Called by econ_interp.stage0.runner.
from fractions import Fraction
import numpy as np
from econ_interp.stage0.stimuli.profile_items import afriat_bundle


def distribution(row):
    vector = np.asarray(row["readout"]["probabilities"], dtype=float)
    candidates = row["readout"]["candidates"]
    if candidates != row["candidates"] or len(vector) != len(candidates) or np.any(vector < 0) or not np.isfinite(vector).all() or not np.isclose(vector.sum(), 1):
        raise ValueError("Profile requires the full normalized answer grid in stored order")
    return vector


def payload(rows, indices):
    if len(rows) != len(indices) or len({r["formal"]["kind"] for r in rows}) != 1:
        raise ValueError("Profile dataset is incomplete or heterogeneous")
    kind = rows[0]["formal"]["kind"]
    selected = [r["candidates"][int(i)] for r, i in zip(rows, indices)]
    if kind == "afriat":
        converted = [afriat_bundle(r["formal"]["rounded"], int(answer)) for r, answer in zip(rows, selected)]
        return {"bundles": np.array([list(c) for c, p in converted],dtype=object),
                "prices": np.array([list(p) for c, p in converted],dtype=object)}
    if kind == "seu":
        bundles, prices = [], []
        for r, answer in zip(rows, selected):
            a, b = [int(v.strip()) for v in answer.split(",")]
            if a < 0 or b < 0 or a+b > 100:
                raise ValueError("SEU response violates the budget")
            p = [Fraction(x) for x in r["formal"]["rounded"]]
            prices.append(p)
            bundles.append([x/y for x, y in zip([a, b, 100-a-b], p)])
        return {"prices": np.array(prices,dtype=object), "bundles": np.array(bundles,dtype=object),
                "state_probabilities": np.array([float(Fraction(x)) for x in rows[0]["formal"]["state_probabilities"]])}
    if kind == "belief":
        atoms = rows[0]["formal"]["atoms"]
        if any(r["formal"]["atoms"] != atoms for r in rows):
            raise ValueError("Belief batch mixes different partitions")
        return {"probabilities": np.array([int(s)/100 for s in selected]),
                "incidence": np.array([[int(i in r["formal"]["members"]) for i in range(len(atoms))] for r in rows])}
    raise ValueError("Budget/belief scorer received another task")


def index_distribution(rows, scorer, metric, gates, *, seed, tie_policy):
    if any(r["split"] != "profile" for r in rows):
        raise ValueError("Profile indices use their intact profile datasets only")
    vectors = [distribution(r) for r in rows]
    ties = [np.count_nonzero(v == v.max()) > 1 for v in vectors]
    if tie_policy not in {"first_in_frozen_grid", "error"}:
        raise ValueError("Resolve profile modal tie policy")
    if tie_policy == "error" and any(ties):
        raise ValueError("Tied modal report under the declared tie policy")
    rng = np.random.default_rng(seed)
    modal = scorer(metric, payload(rows, [int(v.argmax()) for v in vectors]))
    sampled = [scorer(metric, payload(rows, [int(rng.choice(len(v), p=v)) for v in vectors]))
               for _ in range(gates["profile"]["sampled_datasets"])]
    random = [scorer(metric, payload(rows, [int(rng.integers(len(v))) for v in vectors]))
              for _ in range(gates["profile"]["random_choosers"])]
    diagnostics=scorer.evaluate(metric,payload(rows,[int(v.argmax()) for v in vectors])) if hasattr(scorer,"evaluate") else None
    return {"metric": metric, "modal": modal, "modal_diagnostics": diagnostics, "tie_rate": float(np.mean(ties)),
            "sampled_values": sampled, "median": float(np.median(sampled)),
            "p05_p95": np.quantile(sampled, [.05, .95]).tolist(), "random_values": random,
            "random_p95": float(np.quantile(random, .95)), "seed": seed,
            "row_ids": [r["id"] for r in rows], "tie_policy": tie_policy}

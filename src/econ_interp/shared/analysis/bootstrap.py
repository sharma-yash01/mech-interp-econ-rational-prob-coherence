# Wiring: Supplies dependency-cluster resampling to behavioral fits, family comparisons and
# power calculations. Called by econ_interp.stage0.power, econ_interp.stage0.behavior.fit, among other consumers.
"""Cluster resampling preserves variants and connected donor/recipient groups."""
from collections import defaultdict
import numpy as np


def groups(rows):
    clusters = defaultdict(list)
    for i, row in enumerate(rows):
        clusters[row["cluster_id"]].append(i)
    if len(clusters) < 2:
        raise ValueError("At least two independent clusters are required")
    return clusters


def resample_indices(rows, rng, stratify):
    clusters = groups(rows)
    by_stratum = defaultdict(list)
    for name, indices in clusters.items():
        strata = {rows[i]["b_type"] for i in indices} if stratify else {"all"}
        if len(strata) != 1:
            raise ValueError("A connected cluster crosses B-type strata; resolve design before resampling")
        by_stratum[next(iter(strata))].append(name)
    result = []
    for stratum in sorted(by_stratum):
        names = sorted(by_stratum[stratum])
        for j in rng.integers(0, len(names), size=len(names)):
            result.extend(clusters[names[int(j)]])
    return np.asarray(result, dtype=int)


def interval(values, rows, *, repetitions, level, seed, stratify):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise ValueError("Finite paired values matching all rows required")
    if repetitions < 2 or not 0 < level < 1:
        raise ValueError("Invalid bootstrap configuration")
    groups(rows)
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for b in range(repetitions):
        estimates[b] = values[resample_indices(rows, rng, stratify)].mean()
    tail = (1-level)/2
    lo, hi = np.quantile(estimates, [tail, 1-tail])
    return {"mean": float(values.mean()), "ci": [float(lo), float(hi)],
            "level": level, "clusters": len(groups(rows)), "repetitions": repetitions,
            "seed": seed, "stratified_by_b_type": stratify}

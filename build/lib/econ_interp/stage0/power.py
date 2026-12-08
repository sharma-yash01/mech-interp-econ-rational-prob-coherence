# Wiring: Uses pilot-cluster bootstrap results to estimate power before freeze; feeds Stage 0
# evidence. Called by econ_interp.stage0.runner.
"""Empirical pilot-cluster power simulation; never reads test responses."""
import numpy as np
from econ_interp.shared.analysis.bootstrap import groups, interval


def simulate(pilot_pairs, uncertainty_shifts, gates, *, seed, simulations, bootstrap_repetitions, cluster_layout, method):
    if method != "empirical_cluster_resampling_with_joint_parameter_deviations":
        raise ValueError("Resolve and explicitly select the power simulation model")
    if any(r["split"] != "pilot" for r in pilot_pairs):
        raise ValueError("DEF-12 power estimation uses pilot behavioral input swaps only")
    if simulations < 2:
        raise ValueError("Declare at least two power simulations")
    clusters = groups(pilot_pairs)
    shifts = np.asarray(uncertainty_shifts, dtype=float)
    if shifts.ndim != 2 or shifts.shape[0] < 2 or shifts.shape[1] != len(pilot_pairs) or not np.isfinite(shifts).all():
        raise ValueError("Joint pilot-fit uncertainty draws must align with every pilot pair")
    observed = np.asarray([r["input_swap_gap"] for r in pilot_pairs], dtype=float)
    if not np.isfinite(observed).all():
        raise ValueError("Nonfinite pilot input-swap effect")
    centered = observed - observed.mean()
    # Joint draws are deviations around each pair's fitted prediction, not fresh
    # independent per-pair noise. Empirical cluster shapes preserve donor reuse.
    deviations = shifts-shifts.mean(axis=0, keepdims=True)
    names = sorted(clusters)
    strata = {}
    for name in names:
        b_types = {pilot_pairs[i]["b_type"] for i in clusters[name]}
        if len(b_types) != 1:
            raise ValueError("Pilot cluster crosses B-type strata")
        strata.setdefault(next(iter(b_types)), []).append(name)
    if not cluster_layout or any(set(r) != {"cluster_id", "b_type"} for r in cluster_layout):
        raise ValueError("Power requires construction-only primary cluster layout; no test outcomes")
    target_clusters = groups(cluster_layout)
    if len(target_clusters) > gates["power"]["clusters"]:
        raise ValueError("Cluster layout exceeds the declared independent-cluster budget")
    for indices in target_clusters.values():
        types = {cluster_layout[i]["b_type"] for i in indices}
        if len(types) != 1 or not types <= strata.keys():
            raise ValueError("Primary cluster layout lacks matching pilot B-type support")
    rng = np.random.default_rng(seed)
    result = []
    for true_shift in gates["power"]["true_shifts"]:
        passes = 0
        for trial in range(simulations):
            values, rows = [], []
            draw = deviations[int(rng.integers(len(deviations)))]
            for name, slots in sorted(target_clusters.items()):
                b_type = cluster_layout[slots[0]]["b_type"]
                available = strata[b_type]
                source_indices = clusters[available[int(rng.integers(len(available)))]]
                indices = rng.choice(source_indices, size=len(slots), replace=True)
                for i in indices:
                    values.append(float(centered[i]+draw[i]+true_shift))
                    rows.append({"cluster_id": name, "b_type": b_type})
            ci = interval(values, rows, repetitions=bootstrap_repetitions,
                          level=gates["cells"]["cell2"]["tost_ci_level"],
                          seed=int(rng.integers(2**63)), stratify=True)["ci"]
            bound = gates["cells"]["cell2"]["bound"]
            passes += ci[0] > -bound and ci[1] < bound
        probability = passes/simulations
        result.append({"true_shift": true_shift, "power": probability,
                       "monte_carlo_se": float(np.sqrt(probability*(1-probability)/simulations))})
    cluster_means = [observed[indices].mean() for indices in clusters.values()]
    return {"results": result, "seed": seed, "simulations": simulations,
            "bootstrap_repetitions": bootstrap_repetitions,
            "pilot_cluster_sd": float(np.std(cluster_means, ddof=1)),
            "planned_primary_clusters": len(target_clusters), "planned_primary_pairs": len(cluster_layout),
            "decision": "PASS" if result[0]["power"] >= gates["power"]["target"] else "FAIL",
            "method": method}

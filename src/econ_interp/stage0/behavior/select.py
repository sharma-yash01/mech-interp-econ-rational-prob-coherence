# Wiring: Turns held-out fit comparisons into C2 decisions consumed by Stage 0 reports and
# freeze review. Called by econ_interp.stage0.runner.
"""C2 decisions from paired held-out behavior, with unresolved states retained."""
import numpy as np
from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.stage0.behavior.fit import loss_vector


def paired_advantage(rows, candidate, rival, gates, seed):
    delta = loss_vector([r["observed_probability"] for r in rows], rival)-loss_vector([r["observed_probability"] for r in rows], candidate)
    return interval(delta, rows, repetitions=gates["bootstrap"]["gate_B"],
                    level=gates["behavior"]["utility_gate"]["logloss_paired_ci_level"],
                    seed=seed, stratify=True)


def utility_gate(rows, predicted, ev, heuristic, parameter_intervals,
                 dissociation_predictions, best_heuristic_hit_rate, family, gates, seed, *, tie_policy,
                 disagreement_kind="probabilities"):
    if any(r["split"] != "validation" for r in rows):
        raise ValueError("Utility gate evaluates validation behavior only")
    expected = {"alpha"} if family == "crra" else {"alpha", "gamma"}
    if not expected <= set(parameter_intervals):
        raise ValueError("Missing selected-family parameter confidence intervals")
    ev_parameters = gates["behavior"]["utility_gate"]["ev_branch_if_cis_include"]
    includes_ev = all(parameter_intervals[k][0] <= ev_parameters[k] <= parameter_intervals[k][1] for k in expected)
    comparisons = {"ev": paired_advantage(rows, predicted, ev, gates, seed),
                   "priority": paired_advantage(rows, predicted, heuristic, gates, seed)}
    hit = hit_rate(rows, predicted, tie_policy)
    if not dissociation_predictions and disagreement_kind != "values":
        raise ValueError("Dissociation set is required")
    if disagreement_kind == "values":
        different = sum(a*b < 0 for a, b in dissociation_predictions)
    elif disagreement_kind == "probabilities":
        different = sum((a > .5) != (b > .5) for a, b in dissociation_predictions)
    else:
        raise ValueError("Unknown utility disagreement measure")
    disagreement = different/len(dissociation_predictions) if dissociation_predictions else 0.
    threshold = gates["behavior"]["utility_gate"]
    deficit = 100*(best_heuristic_hit_rate-hit)
    failed = [f"paired_logloss_advantage_over_{name}" for name, result in comparisons.items() if result["ci"][0] <= 0]
    if includes_ev:
        failed.append("preference_parameter_intervals_include_one")
    if deficit > threshold["hit_rate_max_deficit_vs_best_heuristic_pts"]:
        failed.append("hit_rate_deficit")
    if disagreement < threshold["min_utility_ev_disagreement_dissociation"]:
        failed.append("dissociation_disagreement")
    passes = not failed
    return {"decision": "PASS" if passes else "FAIL", "branch": "utility" if passes else "ev",
            "comparisons": comparisons, "hit_rate": hit, "disagreement": disagreement,
            "disagreement_items": len(dissociation_predictions), "disagreements": different,
            "disagreement_kind": disagreement_kind, "failed_conditions": failed, "risk_neutral": includes_ev,
            "hit_rate_deficit_pts": deficit,
            "best_heuristic_hit_rate": best_heuristic_hit_rate,
            "parameter_intervals": parameter_intervals,
            "parameter_cis_include_ev": includes_ev}


def hit_rate(rows, predicted, tie_policy):
    observed = np.asarray([r["observed_probability"] for r in rows])
    predicted = np.asarray(predicted)
    ties = (observed == .5) | (predicted == .5)
    if tie_policy not in {"half_credit", "error"}:
        raise ValueError("Resolve the hit-rate tie convention")
    if tie_policy == "error" and ties.any():
        raise ValueError("A hit-rate observation is tied")
    return float(np.where(ties, .5, (observed > .5) == (predicted > .5)).mean())


def calibration(rows, predicted, bin_edges):
    edges = np.asarray(bin_edges, float)
    if edges[0] != 0 or edges[-1] != 1 or np.any(np.diff(edges) <= 0):
        raise ValueError("Declare calibration bins spanning [0,1]")
    bins = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        selected = [j for j, p in enumerate(predicted) if lo <= p and (p < hi or i == len(edges)-2)]
        bins.append({"lower": float(lo), "upper": float(hi), "n": len(selected),
                     "prediction": float(np.mean([predicted[j] for j in selected])) if selected else None,
                     "observed": float(np.mean([rows[j]["observed_probability"] for j in selected])) if selected else None})
    return bins

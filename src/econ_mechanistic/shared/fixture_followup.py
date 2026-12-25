"""Causal, circuit, replication, and transfer checks on declared fixture evidence."""
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr
import torch

from econ_interp.shared.analysis.bootstrap import resample_indices
from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.causal_reporting import summarize


def causal_groups(context, required):
    contrasts = context.config["contrasts"]
    if set(contrasts) != required:
        raise Blocked("Supply every required fixture contrast and control")
    results = {}
    for name, data in sorted(contrasts.items()):
        rows = data["rows"]
        if any(row.get("split") != "fixture" or row.get("model_revision") != context.kernel.revision for row in rows):
            raise Blocked("Causal report refuses nonfixture or cross-model measurements")
        results[name] = summarize(
            rows, permuted_statistics=data["permuted"], random_statistics=data["random"],
            degradation=data["degradation"], repetitions=context.repetitions,
            seed=context.config["seed"], stratify=True)
    return results


def cells(context):
    reports = causal_groups(context, {"cell1", "cell2", "cell3", "cell4", "max_payoff",
                                      "priority_minimum", "priority_probability", "priority_maximum",
                                      "cross_frame_within", "cross_frame_across"})
    cell1, cell2 = (reports[name]["choice_logit_gap_change"] for name in ("cell1", "cell2"))
    ratio = abs(cell2/cell1) if cell1 else None
    return {"contrasts": reports, "cell2_to_cell1_ratio": ratio}


def necessity(context):
    reports = causal_groups(context, {"winner_resample", "matched_random_resample"})
    samples = context.config["degradation"]
    limits = context.gates["degradation"]
    nll = np.asarray(samples["wikitext_mean_nll"], float)
    accuracy = np.asarray(samples["arc_easy_accuracy"], float)
    mass = np.asarray(samples["valid_label_mass"], float)
    if nll.shape != (2,) or accuracy.shape != (2,) or not mass.size:
        raise ValueError("Provide clean and patched degradation readouts and label masses")
    if not np.isfinite(np.concatenate([nll, accuracy, mass])).all():
        raise ValueError("Degradation inputs must be finite")
    relative_increase = float(np.expm1(nll[1]-nll[0]))
    drop = float((accuracy[0]-accuracy[1])*100)
    passed = (mass.min() >= limits["valid_label_mass_min"] and
              relative_increase <= limits["ppl_rel_increase_max"] and drop <= limits["arc_easy_drop_max_pts"])
    return {"contrasts": reports, "degradation": {"fixture_acceptance": bool(passed),
             "perplexity_relative_increase": relative_increase, "arc_accuracy_drop_points": drop,
             "minimum_valid_label_mass": float(mass.min())}}


def attribution(context):
    """Score all attention heads at o_proj input and each decoder MLP output."""
    from contextlib import ExitStack
    from econ_mechanistic.shared.interventions import tensor

    model = context.kernel.model
    components = [(f"model.layers.{i}.{suffix}", capture_input)
                  for i in range(len(model.model.layers))
                  for suffix, capture_input in (("self_attn.o_proj", True), ("mlp", False))]
    pairs = context.pairs()
    element_bytes = next(model.parameters()).element_size()
    max_tokens = max(len(p[role]["input_ids"]) for p in pairs for role in ("recipient", "donor"))
    estimate = len(components)*max_tokens*context.width*element_bytes*3
    print(f"Fixture attribution capture estimate: {estimate} bytes", flush=True)
    totals = defaultdict(list)
    for pair in pairs:
        captured = {}
        role = "donor"

        def capture(module, before):
            def save(_module, args, output=None):
                value = tensor(args[0] if before else output)
                captured[(role, module)] = value.detach() if role == "donor" else value
            return save

        with ExitStack() as cleanup:
            for module, before in components:
                item = model.get_submodule(module)
                handle = (item.register_forward_pre_hook(capture(module, True)) if before else
                          item.register_forward_hook(capture(module, False)))
                cleanup.callback(handle.remove)
            with torch.no_grad():
                model(**context.kernel.inputs(pair["donor"]))
            role = "recipient"
            inputs = context.kernel.inputs(pair["recipient"])
            embeddings = model.get_input_embeddings()(inputs.pop("input_ids")).detach().requires_grad_(True)
            result = model(inputs_embeds=embeddings, **inputs)
            gap = context.kernel.readout(result.logits, pair["recipient"])["gap"]
            types = [captured[("recipient", module)] for module, _ in components]
            gradients = torch.autograd.grad(gap, types)
        for (module, before), gradient in zip(components, gradients):
            recipient = captured[("recipient", module)][0, pair["recipient"]["answer_position"]]
            donor = captured[("donor", module)][0, pair["donor"]["answer_position"]]
            score = (donor-recipient)*gradient[0, pair["recipient"]["answer_position"]]
            if before:
                heads = model.config.num_attention_heads
                for index, value in enumerate(score.reshape(heads, -1).sum(-1).tolist()):
                    totals[f"{module}:head-{index}"].append(value)
            else:
                totals[module].append(float(score.detach().sum()))
    return {"estimated_capture_bytes": estimate,
            "ranking": sorted(({"component": name, "attribution": float(np.mean(values))}
                               for name, values in totals.items()), key=lambda r: -abs(r["attribution"]))}


def path_check(context):
    from econ_mechanistic.shared.path_patching import Endpoint, PathPolicy, path_patch

    policy = context.config["path"]
    sender, receiver = (Endpoint(policy[key]["module"], tuple(policy[key]["positions"]))
                        for key in ("sender", "receiver"))
    apparatus = PathPolicy(sender, receiver, tuple(policy["donor_positions"]), tuple(policy["frozen_modules"]),
                           policy["strength"], policy["max_cache_bytes"])
    results = []
    for pair in context.pairs():
        result = path_patch(context.kernel.model, pair["recipient"], pair["donor"], apparatus,
                            fixture=True, model_revision=context.kernel.revision)
        gaps = [float(context.kernel.readout(result[key], pair["recipient"])["gap"])
                for key in ("baseline_logits", "patched_logits")]
        results.append({"id": pair["id"], "baseline_gap": gaps[0], "path_gap": gaps[1],
                        "cache_estimate_bytes": result["cache_estimate_bytes"]})
    return {"path": policy, "results": results}


def circuit_validation(context):
    reports = causal_groups(context, {"edge_resample", "node_resample", "mean_ablation"})
    values = context.config["circuit_validation"]
    if not values["matched_random_faithfulness"]:
        raise Blocked("Circuit fixture requires a matched random-set comparison")
    limits = context.gates["circuit"]
    random_p95 = float(np.quantile(values["matched_random_faithfulness"], .95))
    return {"contrasts": reports, "faithfulness": values["faithfulness"], "completeness": values["completeness"],
            "minimality_drop": values["minimality_drop"], "matched_random_faithfulness_p95": random_p95,
            "membership": values["membership"], "fixture_acceptance":
            values["faithfulness"] >= limits["faithfulness_min"] and
            values["completeness"] >= limits["completeness_min"] and
            values["minimality_drop"] >= limits["minimality_drop_min"] and
            random_p95 <= limits["random_p95_faithfulness_max"]}


def replicate(context):
    reports = context.config["model_reports"]
    if (len(reports) != 2 or reports[0]["family"] == reports[1]["family"] or
            reports[0]["model_revision"] == reports[1]["model_revision"] or
            any(r["analysis"] != "fixture" for r in reports)):
        raise Blocked("Replication report fixture requires distinct model families and revisions")
    for report in reports:
        if not {"full_site_floor", "rival_grid", "permuted", "matched_random", "confirmation"} <= report["evidence"].keys():
            raise Blocked("Each model needs its own full causal evidence")
    return {"primary": reports[0], "replication": reports[1],
            "same_classification": reports[0]["classification"] == reports[1]["classification"]}


def transfer(context):
    from econ_interp.stage0.profile.ce import compare, summary

    rows = context.config["rows"]
    if any(r["split"] != "fixture" for r in rows):
        raise Blocked("Transfer fixture refuses protected outcomes")
    limits = context.gates["transfer"]
    comparisons = [compare(row["ce_a"], row["ce_b"], row["choice"]) for row in rows]
    sensitivity = summary(comparisons, limits["ce_choice_order_agreement_min"])
    if not sensitivity["mean"]["step15_threshold_met"]:
        return {"branch": "behavioral_preference_reversals", "sensitivity": sensitivity}
    truth = np.asarray([r["ce"][0]["mean"] for r in comparisons])
    fitted = np.asarray([r["value_readout"] for r in rows])
    baseline = np.asarray([r["ev_readout"] for r in rows])

    def coefficients(indices):
        return (float(spearmanr(fitted[indices], truth[indices]).statistic),
                float(spearmanr(baseline[indices], truth[indices]).statistic))

    rho, ev_rho = coefficients(np.arange(len(rows)))
    differences = []
    rng = np.random.default_rng(context.config["seed"])
    for _ in range(context.repetitions):
        a, b = coefficients(resample_indices(rows, rng, stratify=False))
        differences.append(a-b)
    if not np.isfinite([rho, ev_rho, *differences]).all():
        return {"branch": "unresolved_constant_rank", "sensitivity": sensitivity}
    ci = np.quantile(differences, (.025, .975)).tolist()
    return {"sensitivity": sensitivity, "spearman": rho, "ev_spearman": ev_rho, "paired_cluster_ci": ci,
            "branch": "transfer" if rho >= limits["readout_ce_spearman_min"] and ci[0] > 0 else "format_specific"}

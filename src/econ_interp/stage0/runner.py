from econ_interp.shared.paths import package_root
# Wiring: Dispatches saved-behavior fits, profiles, pair construction, benchmarks and freeze
# from per-step CLIs under execution guards. Called by scripts/lock_environment.py,
# scripts/step00_benchmark.py, among other consumers.
"""Explicit Stage 0 commands. No phase transitions happen automatically."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import yaml
from econ_interp.shared.guards import Blocked, frozen, no_go, verify_sources
from econ_interp.shared.config import require_step, stage0_requirements
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.reports.gate_report import GateReport


def exact(config, names):
    expected = set(names.split())
    if set(config) != expected:
        raise ValueError(f"Missing/unknown configuration keys: {set(config)^expected}")


def emit(root, gate_id, model, decision_value, branch, evidence, threshold, *, step, statistic=None, ci=None):
    from econ_interp.shared.reports.review import current_run, write_review
    context = current_run()
    fixture = bool(context and context['fixture'])
    reports_dir = (context['directory'] if fixture else root)/"reports"
    evidence_path = reports_dir/(f"{model}." if model else "")/(gate_id+".evidence.json")
    write_json(evidence_path, evidence)
    report = GateReport(gate_id=gate_id, step=step, model=model, analysis="primary",
                        inputs_sha256=digest(evidence), statistic=statistic, ci95=ci,
                        threshold=threshold, permuted_p95=None, decision=decision_value,
                        branch_taken=branch, timestamp="fixture" if fixture else datetime.now(timezone.utc).isoformat(),
                        git_commit="fixture" if fixture else git_revision(root))
    filename = (f"{model}." if model else "")+gate_id+".json"
    gate_path = reports_dir/"gates"/filename
    write_json(gate_path, report.model_dump())
    run = current_run() or {'directory': root/'reports'/'analytical-runs'/digest(evidence),
                            'run_id': 'legacy-analysis-'+digest(evidence), 'fixture': False}
    review = write_review(root, report.model_dump(), evidence, run=run,
                         references=[str(evidence_path.relative_to(root)), str(gate_path.relative_to(root))])
    # Per-run immutable packet survives later replacement of the legacy index.
    if current_run() is not None:
        current_run().setdefault('gate_reviews', {})[gate_id] = review
    return report.model_dump()


def stop(root, gate, reason):
    """Record a NO-GO without forging a human resolution."""
    from econ_interp.shared.reports.review import current_run, checkpoint, _publish
    from econ_interp.shared.io import canonical
    context = current_run()
    review = (context or {}).get('gate_reviews', {}).get(gate)
    record = {"gate_id": gate, "human_label": checkpoint(gate), "decision": "STOP", "reason": reason,
              "run_id": (context or {}).get('run_id'), "analytical_review": review,
              "signed_by": None, "signed_at": None}
    if context:
        _publish(context['directory']/"decisions"/("NOGO-"+gate+".yaml"), canonical(record)+b'\n')
    target = root/"decisions"/("NOGO-"+gate+".yaml")
    # Never replace historical stop/resolution evidence with a later attempt.
    if not (context and context['fixture']) and not target.exists():
        _publish(target, canonical(record)+b'\n')
    raise Blocked(reason)


def observations(root, config):
    from econ_interp.stage0.behavior.data import join, binary
    split = read_json(root/config["split_manifest"]) if config["split_manifest"] else None
    clusters = read_json(root/config["cluster_manifest"])
    for directory in config["scores"]:
        if read_json(root/directory/"complete.json")["model"]["name"] != config["model"]:
            raise Blocked("Configured analysis model does not match collection provenance")
    joined = [r for directory in config["scores"] for r in join(root/config["stimuli"], root/directory, split)]
    if len({r["id"] for r in joined}) != len(joined):
        raise ValueError("Score directories overlap")
    if len({r["model_revision"] for r in joined}) != 1:
        raise Blocked("Cannot pool behavioral models")
    rows = binary(joined, clusters, {})
    return rows


def valid_mass(root, config, gates):
    import numpy as np
    from econ_interp.stage0.behavior.data import join
    exact(config, "stimuli scores split_manifest output model aggregation")
    split = read_json(root/config["split_manifest"]) if config["split_manifest"] else None
    rows = [r for directory in config["scores"] for r in join(root/config["stimuli"], root/directory, split)]
    if len({r["id"] for r in rows}) != len(rows) or len({r["model_revision"] for r in rows}) != 1:
        raise Blocked("Valid-mass report requires unique prompts from one model")
    function = {"mean": np.mean, "minimum": np.min}.get(config["aggregation"])
    if function is None:
        raise ValueError("Declare valid-label-mass aggregation")
    grouped = defaultdict(list)
    for row in rows:
        if "steps" in row["readout"]:
            for i, step in enumerate(row["readout"]["steps"]):
                stage = "conditional" if i else "first"
                key = f"{row['template']}/{row['formal']['kind']}/{stage}"
                grouped[key].append(step["valid_label_mass"])
        elif row["labels"]:
            grouped[row["template"]].append(row["readout"]["valid_label_mass"])
    if not grouped:
        raise ValueError("No label readouts")
    summary = {name: float(function(values)) for name, values in grouped.items()}
    lowest = min(summary.values())
    status = "PASS" if lowest >= gates["behavior"]["valid_label_mass_min"] else "FAIL"
    result = {"decision": status, "per_template": summary, "aggregation": config["aggregation"], "input_sha256": digest(rows)}
    write_json(root/config["output"], result)
    emit(root, "C2.valid_mass", config["model"], status, "eligible" if status == "PASS" else "exclude_model",
         result, {"minimum": gates["behavior"]["valid_label_mass_min"]}, step=2, statistic=lowest)
    return result


def primary(rows, gates, risky_only=False):
    condition = gates["primary_analysis"]
    result = [r for r in rows if r["frame"] == condition["frame"] and r["template"] == condition["template"]
              and r["a_first_sign"] == 1 and (not risky_only or r["b_type"] == "risky")]
    if not result:
        raise ValueError("No primary-analysis rows")
    return result


def pilot_fit(root, config, gates):
    import numpy as np
    from econ_interp.stage0.behavior.fit import fit, folds, cross_validate, joint_bootstrap
    from econ_interp.shared.io import RecordStore, source_hash
    from econ_interp.stage0.behavior.select import paired_advantage
    exact(config, "stimuli scores split_manifest cluster_manifest specs output model fold_seed bootstrap_seed comparison_seed")
    rows = observations(root, config)
    if any(r["split"] != "pilot" for r in rows):
        raise ValueError("Pilot fit command cannot consume train/validation outcomes")
    specs = read_json(root/config["specs"])
    families = {s["family"] for s in specs}
    needed = {"ev", "crra", "rdu", "cpt", "priority", "max_payoff", "min_payoff", "max_probability", "probability_of_minimum"}
    if not needed <= families:
        raise Blocked(f"Do not omit rival behavioral models: {needed-families}")
    for family in ("crra", "rdu"):
        if {s["noise"]["kind"] for s in specs if s["family"] == family} != {"contextual", "random_parameter"}:
            raise Blocked("DEF-3 requires both prescribed noise specifications")
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Duplicate behavioral specification ID")
    output = root/config["output"]
    identity = {"config": config, "rows_sha256": digest(rows), "specs": specs, "gates": gates, "source_sha256": source_hash()}
    store = RecordStore(output/"fit_records", identity)
    mapping = folds(rows, config["fold_seed"])
    write_json(output/"folds.json", mapping)
    fitted, cv = {}, {}
    for spec in specs:
        cached = store.get(spec["id"])
        if cached is None:
            cached = {"fit": fit(rows, spec, gates, allowed_splits={"pilot"}),
                      "cv": cross_validate(rows, spec, gates, mapping)}
            store.put(spec["id"], cached)
        fitted[spec["id"]] = cached["fit"]
        cv[spec["id"]] = cached["cv"]
        write_json(output/(spec["id"]+".fit.json"), fitted[spec["id"]])
        write_json(output/(spec["id"]+".cv.json"), cv[spec["id"]])
    primary_rows = primary([r for r in rows if r["family"] == "gain"], gates)
    ids = {r["id"] for r in primary_rows}
    best = {}
    for family in ("ev", "crra", "rdu", "priority", "max_payoff", "min_payoff", "max_probability", "probability_of_minimum"):
        candidates = [s for s in specs if s["family"] == family]
        def cv_loss(spec):
            values = [r["loss"] for r in cv[spec["id"]] if r["id"] in ids]
            if len(values) != len(ids):
                raise Blocked("A candidate lacks primary CV predictions; resolve applicability scope explicitly")
            return float(np.mean(values))
        ranked = sorted((cv_loss(s), s['noise']['kind'] != 'contextual', s["id"]) for s in candidates)
        best[family] = ranked[0][2]
    def predictions(key):
        by_id = {r["id"]: r["predicted_probability"] for r in cv[best[key]]}
        return [by_id[r["id"]] for r in primary_rows]
    advantage = paired_advantage(primary_rows, predictions("rdu"), predictions("crra"), gates, config["comparison_seed"])
    selected = best["rdu"] if advantage["ci"][0] > 0 else best["crra"]
    draws = joint_bootstrap(rows, fitted[selected]["spec"], gates, seed=config["bootstrap_seed"],
                           store=RecordStore(output/"bootstrap_records", {**identity, "selected": selected}))
    write_parquet(output/"fits.parquet", list(fitted.values()))
    write_parquet(output/"bootstrap_draws.parquet", draws)
    tail = (1-gates["behavior"]["utility_gate"]["logloss_paired_ci_level"])/2
    intervals = {key: np.quantile([d["params"][key] for d in draws], [tail, 1-tail]).tolist() for key in fitted[selected]["params"]}
    selection = {"selected_id": selected, "best_by_family": best, "parameter_intervals": intervals,
                 "input_sha256": digest(rows), "specs_sha256": file_hash(root/config["specs"]),
                 "comparison": advantage, "mixture_status": "PENDING_SEPARATE_MIXTURE_CHECK"}
    write_json(output/"selection.json", selection)
    emit(root, "C2.family", config["model"], "PASS", fitted[selected]["spec"]["family"], selection,
         gates["behavior"]["family_selection"], step=2, statistic=advantage["mean"], ci=advantage["ci"])
    return {"status": "PILOT_FIT_COMPLETE", "selected_id": selected, "mixture_check": "pending"}


def train_fit(root, config, gates):
    from econ_interp.stage0.behavior.fit import fit
    exact(config, "stimuli scores split_manifest cluster_manifest pilot_output output model")
    rows = [r for r in observations(root, config) if r["split"] in {"pilot", "train"}]
    if {r["split"] for r in rows} != {"pilot", "train"}:
        raise ValueError("Training fits require pilot plus train behavior, never validation/test")
    pilot = root/config["pilot_output"]
    selection = read_json(pilot/"selection.json")
    fits = {r["id"]: r for r in read_parquet(pilot/"fits.parquet")}
    selected_ids = set(selection["best_by_family"].values())
    refits = [fit(rows, fits[name]["spec"], gates, allowed_splits={"pilot", "train"}) for name in sorted(selected_ids)]
    write_parquet(root/config["output"]/"fits.parquet", refits)
    write_json(root/config["output"]/"selection.json", selection)
    return {"status": "TRAIN_FIT_COMPLETE", "fitted_models": len(refits)}


def evaluate(root, config, gates):
    import numpy as np
    from econ_interp.stage0.behavior.noise import probability
    from econ_interp.stage0.behavior.select import utility_gate, calibration, hit_rate
    from econ_interp.stage0.behavior.fit import loss_vector
    exact(config, "stimuli scores split_manifest cluster_manifest trained_output output model dissociation_rows certainty_report seed calibration_bins hit_tie_policy")
    rows = [r for r in observations(root, config) if r["split"] == "validation"]
    if not rows:
        raise ValueError("Held-out utility evaluation requires validation outcomes")
    certainty = read_json(root/config["certainty_report"])
    if certainty["decision"] != "PASS" or "risky_only" not in certainty:
        raise Blocked("Resolve the certainty-effect branch before primary evaluation")
    rows = primary(rows, gates, risky_only=certainty["risky_only"])
    directory = root/config["trained_output"]
    fits = {r["id"]: r for r in read_parquet(directory/"fits.parquet")}
    selection = read_json(directory/"selection.json")
    if any(set(r["fit_splits"]) != {"pilot", "train"} for r in fits.values()):
        raise Blocked("Utility gate must use pilot+train fits")
    predicted = {}
    for name, fitted in fits.items():
        if any(r["id"] in fitted["spec"]["excluded_prompt_ids"] for r in rows):
            raise Blocked("Resolve primary evaluation scope for prespecified heuristic exclusions")
        predicted[name] = [probability(r, fitted["spec"], fitted["params"], gates) for r in rows]
    selected = selection["selected_id"]
    best = selection["best_by_family"]
    heuristic_names = [best[k] for k in ("priority", "max_payoff", "min_payoff", "max_probability", "probability_of_minimum")]
    best_hit = max(hit_rate(rows, predicted[name], config["hit_tie_policy"]) for name in heuristic_names)
    dissociation = read_json(root/config["dissociation_rows"])
    if any(r["split"] not in {"pilot", "train", "validation"} for r in dissociation):
        raise Blocked("Utility gate cannot use test dissociation outcomes or predictions")
    dp = [(probability(r, fits[selected]["spec"], fits[selected]["params"], gates),
           probability(r, fits[best["ev"]]["spec"], fits[best["ev"]]["params"], gates)) for r in dissociation]
    result = utility_gate(rows, predicted[selected], predicted[best["ev"]], predicted[best["priority"]],
                          selection["parameter_intervals"], dp, best_hit,
                          fits[selected]["spec"]["family"], gates, config["seed"], tie_policy=config["hit_tie_policy"])
    write_json(root/config["output"]/"utility_gate.json", result)
    metrics = []
    for name, p in predicted.items():
        metrics.append({"id": name, "log_loss": float(loss_vector([r["observed_probability"] for r in rows], p).mean()),
                        "hit_rate": hit_rate(rows, p, config["hit_tie_policy"]),
                        "calibration": calibration(rows, p, config["calibration_bins"])})
    write_parquet(root/config["output"]/"behavior_metrics.parquet", metrics)
    from econ_interp.shared.io import atomic_bytes
    lines = ["# Stage 0 behavioral evaluation", "", f"Primary decision: {result['decision']}; branch: {result['branch']}.", ""]
    lines += [f"- {m['id']}: log loss {m['log_loss']:.6g}; hit rate {m['hit_rate']:.6g}." for m in metrics]
    atomic_bytes(root/config["output"]/"behavior_report.md", ("\n".join(lines)+"\n").encode())
    emit(root, "C2.utility_gate", config["model"], result["decision"], result["branch"], result,
         gates["behavior"]["utility_gate"], step=2, statistic=result["hit_rate"])
    return result


def certainty(root, config, gates):
    from econ_interp.shared.analysis.bootstrap import interval
    exact(config, "pairs output model seed")
    rows = read_json(root/config["pairs"])
    if any(r["split"] not in {"pilot", "train", "validation"} for r in rows):
        raise Blocked("Certainty gate cannot read test behavior")
    result = interval([r["risky_gap"]-r["sure_gap"] for r in rows], rows,
                      repetitions=gates["bootstrap"]["gate_B"], level=gates["behavior"]["certainty_effect"]["ci_level"],
                      seed=config["seed"], stratify=False)
    result.update(decision="PASS", risky_only=result["ci"][0] > 0 or result["ci"][1] < 0)
    write_json(root/config["output"], result)
    emit(root, "C2.certainty", config["model"], "PASS", "risky_only" if result["risky_only"] else "both_B_types", result,
         gates["behavior"]["certainty_effect"], step=2, statistic=result["mean"], ci=result["ci"])
    return result


def profiles(root, config, gates):
    from econ_interp.stage0.behavior.data import join
    from econ_interp.stage0.profile.adapter import Scorer
    from econ_interp.stage0.profile.datasets import index_distribution, option_a_distribution
    from econ_interp.stage0.profile.choice_indices import dominance, independence, weak_transitivity, regularity, sampled_index
    from econ_interp.stage0.profile.power import check
    from econ_interp.stage0.profile.vendor import verify
    exact(config, "stimuli scores bindings power_results equality_tolerance output model seed tie_policy seu_forms coherence_dataset")
    vendor = verify(root)
    power_input = read_json(root/config["power_results"])
    if power_input["scorer_sha256"] != vendor["sha256"] or power_input["design_sha256"] != file_hash(root/config["stimuli"]/"design_manifest.json"):
        raise Blocked("Synthetic power evidence does not match the scorer/design")
    power = check(power_input, gates, equality_tolerance=config["equality_tolerance"])
    write_json(root/config["output"]/"profile_power.json", power)

    split_power = power_input.get("schema_version") == 3
    if split_power:
        from econ_interp.shared.response_protocol import GRID_PROTOCOL
        from econ_interp.stage0.profile.datasets import profile_groups, grouped_design_hashes
        from econ_interp.stage0.profile.power import family_admission
        if power_input.get("fixture") is not False:
            raise Blocked("Fixture acceptance cannot authorize model profile scoring")
        policy = yaml.safe_load((root/"config/scientific-spec.yaml").read_text())
        if power_input["policy_sha256"] != digest(policy) or config["seu_forms"] != policy["profile"]["seu_forms"]:
            raise Blocked("Synthetic policy or SEU form binding changed")
        admission = family_admission(power)
        if not admission["afriat"]:
            raise Blocked("Afriat acceptance is required before scoring coherence")
    else:
        admission = {"afriat": True, "seu": True, "belief": True}
        if power["decision"] != "PASS":
            raise Blocked("Historical synthetic evidence did not pass")
    rows = [r for directory in config["scores"] for r in join(root/config["stimuli"], root/directory)]
    if split_power:
        grouped = profile_groups(rows, config["seu_forms"])
        expected = {tuple(item["dataset"]): item["rows_sha256"] for item in power_input["datasets"]}
        if grouped_design_hashes(grouped) != expected or any(
                r.get("response_protocol") != GRID_PROTOCOL for items in grouped.values() for r in items):
            raise Blocked("Synthetic acceptance does not bind the exact scored grid designs")
    elif any(r.get("response_protocol") == "empty_assistant_grid_letters_v2" for r in rows):
        raise Blocked("Grid scoring requires split instrument acceptance")
    if power_input.get('schema_version') == 2:
        from econ_interp.stage0.profile.synthetic import groups, design_rows
        actual = {key: digest(design_rows(items)) for key, items in groups(rows).items()}
        evidence = {tuple(item['dataset']): item['rows_sha256'] for item in power_input['datasets']}
        if actual != evidence:
            raise Blocked('Synthetic acceptance does not cover the exact scored profile designs')
        policy = yaml.safe_load((root/'config/scientific-spec.yaml').read_text())
        if power_input['policy_sha256'] != digest(policy):
            raise Blocked('Synthetic acceptance policy changed')
    if any(r["split"] != "profile" for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise Blocked("Profiles require nonoverlapping, complete profile datasets")
    if len({r["model_revision"] for r in rows}) != 1:
        raise Blocked("Do not combine profile results from different models")
    if set(config["seu_forms"].values()) != {"stated", "omitted"}:
        raise Blocked("SEU requires both explicitly mapped probability forms")
    scorer = Scorer(root, read_json(root/config["bindings"]))
    groups = defaultdict(list)
    choices = defaultdict(list)
    for row in rows:
        formal = row["formal"]
        kind = formal["kind"]
        if not split_power and kind in {"afriat", "seu", "belief"}:
            dataset = formal.get("dataset_id", formal.get("batch_id"))
            form = config["seu_forms"][str(row["wording_id"])] if kind == "seu" else "combined"
            groups[(kind, dataset, form)].append(row)
        elif kind == "choice":
            choices[(row["family"], row["matched_set_id"], row["template"], row["frame"], row["order"])].append(row)
    if split_power:
        for (kind, dataset, role, arm, form), items in grouped.items():
            if kind in {"afriat", "seu"}:
                form = arm + ":" + form
            group = (kind, dataset, form)
            if group in groups:
                raise Blocked("Profile identifiers require distinct fixed-role datasets")
            groups[group] = items
    results = []
    for group, items in sorted(groups.items()):
        kind, dataset, form = group
        if not admission[kind]:
            continue
        metrics = {"afriat": ["ccei", "garp", "mpi"], "seu": ["seu"], "belief": ["dutch_book"]}[kind]
        if split_power and kind == "afriat":
            metrics += ["continuous_garp"]
        if kind == "seu" and form in {"stated", "N:stated"}: metrics = metrics + ["objective_eu"]
        if split_power and kind == "seu":
            metrics += ["menu_seu", "objective_dominance", "menu_objective_eu"] if form == "N:stated" else ["menu_seu", "seu_dominance"]
        if split_power and kind == "belief":
            metrics += ["dutch_book_interval"]
        for metric in metrics:
            identifier = ":".join([kind, dataset, form, metric])
            seed = int(digest([config["seed"], identifier])[:16], 16)
            try:
                measure = option_a_distribution if split_power else index_distribution
                value = measure(items, scorer, metric, gates, seed=seed, tie_policy=config["tie_policy"])
            except RuntimeError as exc:
                mpi_exhausted = metric == 'mpi' and str(exc).startswith('MPI ')
                if not mpi_exhausted and not (split_power and kind in {"seu", "belief"}):
                    raise
                results.append({'id': identifier, 'metric': metric,
                                'analysis': 'exploratory' if mpi_exhausted or kind == "belief" else "primary",
                                'status': 'INCOMPLETE', 'reason': str(exc), 'seed': seed,
                                'row_ids': [r['id'] for r in items]})
                continue
            results.append({"id": identifier, "analysis": "exploratory" if kind == "belief" or metric == "mpi" else "primary", **value})
    if split_power:
        arm_p = {r["id"].replace(":P:", ":N:"): r for r in results if r.get("metric") == "ccei" and ":P:" in r["id"]}
        arithmetic = [{"id": r["id"], "arm_N": r["modal"], "arm_P": arm_p[r["id"]]["modal"],
                       "p_minus_n": arm_p[r["id"]]["modal"]-r["modal"]}
                      for r in results if r["id"] in arm_p]
        if arithmetic:
            results.append({"id": "afriat_payout_display", "analysis": "primary", "comparisons": arithmetic})
        from econ_interp.stage0.profile.budget_fits import fit_budget_utilities
        by_instrument = defaultdict(list)
        for (kind, dataset, role, arm, form), items in grouped.items():
            if kind in {"afriat", "seu"} and admission[kind]:
                by_instrument[(kind, role, arm, form)].extend(items)
        for instrument, items in sorted(by_instrument.items()):
            fits = fit_budget_utilities(items, policy["profile"]["budget_utility_fits"],
                                        seed=int(digest([config["seed"], instrument])[:16], 16),
                                        stated=instrument[-1] != "omitted")
            results.append({"id": "budget-fit-exploratory-" + digest(instrument),
                            "analysis": "exploratory", "instrument": list(instrument), "fits": fits})
    ce_reports = []
    if split_power:
        from econ_interp.stage0.profile.ce import compare as compare_ce, summary as ce_summary
        from econ_interp.stage0.profile.choice_indices import probabilities as role_probabilities
        valued = {row["problem_id"]: {} for row in rows if row["family"] == "preference_reversal"}
        for row in rows:
            if row["family"] == "preference_reversal" and row["formal"]["kind"] == "ce":
                valued[row["problem_id"]][row["item_index"]] = row["readout"]
        for group, items in sorted(choices.items()):
            if group[0] == "preference_reversal":
                choice, = items
                a, b = valued[choice["problem_id"]][1], valued[choice["problem_id"]][2]
                p = role_probabilities(choice)
                report = compare_ce(a, b, "a" if p["a"] > p["b"] else "b" if p["b"] > p["a"] else None)
                ce_reports.append({"id": ":".join(group), "analysis": "primary", **report})
        if ce_reports:
            results.extend(ce_reports)
            results.append({"id": "ce_rule_sensitivity", "analysis": "primary",
                            "summary": ce_summary(ce_reports, gates["transfer"]["ce_choice_order_agreement_min"])})
    for group, items in sorted(choices.items()):
        family = group[0]
        if family == "dominance": value = dominance(items[0])
        elif family.startswith("independence_"): value = independence(items)
        elif family == "transitivity": value = weak_transitivity(items)
        elif family == "decoy": value = regularity(items)
        else: continue
        summary = sampled_index(items, family, gates, seed=int(digest([config["seed"], group])[:16], 16), tie_policy=config["tie_policy"])
        results.append({"id": ":".join(group), "analysis": "exploratory" if family == "decoy" else "primary", **value, **summary})
    for analysis, name in [("primary", "profile.parquet"), ("exploratory", "profile_exploratory.parquet")]:
        subset = [r for r in results if r["analysis"] == analysis]
        if subset: write_parquet(root/config["output"]/name, subset)
    selected = [r for r in results if r["id"] == config["coherence_dataset"] and r.get("metric") == "ccei"]
    if len(selected) != 1:
        raise Blocked("Resolve the prespecified coherence dataset; do not choose it from scores")
    coherent = selected[0]
    passed = coherent["modal"] >= gates["profile"]["coherence_precondition"]["ccei_min"] and coherent["modal"] > coherent["random_p95"]
    emit(root, "C2.coherence", config["model"], "PASS" if passed else "FAIL", "coherent" if passed else "descriptive_fit", coherent,
         gates["profile"]["coherence_precondition"], step=2, statistic=float(coherent["modal"]))
    return {"status": "PROFILE_WRITTEN", "coherent": passed, "accepted_instruments": admission, "transitivity_mixture_comparison": "per_triple_convex_hull", "unseen_lottery_mixture": "separate_DEF-17_resolution_required"}


def mixture(root, config, gates):
    import numpy as np
    from econ_interp.stage0.behavior.mixture import fit, predict
    from econ_interp.stage0.behavior.noise import probability
    from econ_interp.stage0.behavior.select import paired_advantage
    feature_mode = 'feature_spec' in config
    fields = "stimuli scores split_manifest cluster_manifest evaluation_scores utility_fit output model seed "
    exact(config, fields + ("feature_spec" if feature_mode else "max_iterations tolerance initial_score_sd optimizer_options"))
    if feature_mode:
        from econ_interp.stage0.behavior.feature_mixture import fit, predict, dominant_scope
        from econ_interp.shared.config_data import parse_data
        specification = parse_data((root/config['feature_spec']).read_bytes())['mixture']
    pilot = [r for r in observations(root, config) if r["family"] == "gain"]
    if any(r["split"] != "pilot" for r in pilot):
        raise Blocked("Mixture item scores are fit on pilot data only")
    eval_config = {**config, "scores": config["evaluation_scores"]}
    validation = primary([r for r in observations(root, eval_config) if r["split"] == "validation"], gates)
    if any(r["split"] != "validation" for r in validation):
        raise Blocked("Held-out mixture comparison requires validation observations")
    utility = read_json(root/config["utility_fit"])
    if set(utility["fit_splits"]) != {"pilot", "train"}:
        raise Blocked("Mixture comparator must be the selected pilot+train utility fit")
    utility_predictions = [probability(r, utility["spec"], utility["params"], gates) for r in validation]
    results = []
    try:
        for k in gates["behavior"]["mixture_of_orderings"]["K"]:
            if feature_mode:
                fitted = fit(pilot, components=k, seed=config['seed'], specification=specification)
            else:
                fitted = fit(pilot, components=k, seed=config["seed"], max_iterations=config["max_iterations"],
                             tolerance=config["tolerance"], initial_score_sd=config["initial_score_sd"],
                             optimizer_options=config["optimizer_options"])
            predictions = [predict(r, fitted) for r in validation]
            advantage = paired_advantage(validation, predictions, utility_predictions, gates, config["seed"])
            results.append({"id": f"mixture-{k}", "fit": fitted, "advantage": advantage})
    except Blocked as exc:
        result = {"decision": "UNRESOLVED", "reason": str(exc), "completed": results,
                  "failure_evidence": getattr(exc, 'evidence', None)}
        write_json(root/config["output"]/"mixture.json", result)
        emit(root, "C2.mixture", config["model"], "UNRESOLVED", "resolve_DEF-17", result,
             gates["behavior"]["mixture_of_orderings"], step=2)
        return result
    winners = [r for r in results if r["advantage"]["ci"][0] > 0]
    # Scope information is retained for each qualifying mixture rather than
    # choosing K by an unprescribed validation tie-breaker.
    scopes = {}
    from econ_interp.stage0.behavior.mixture import item_ids
    for candidate in winners:
        fit_result = candidate["fit"]
        if feature_mode:
            try:
                scopes[candidate['id']] = dominant_scope(validation, fit_result)
            except Blocked as exc:
                result = {'decision': 'UNRESOLVED', 'reason': str(exc), 'results': results, 'scopes': scopes}
                write_json(root/config['output']/'mixture.json', result)
                emit(root, 'C2.mixture', config['model'], 'UNRESOLVED', 'dominant_component_tie', result,
                     gates['behavior']['mixture_of_orderings'], step=2)
                return result
            continue
        weights = np.asarray(fit_result["weights"])
        dominant = np.flatnonzero(weights == weights.max())
        if len(dominant) != 1:
            raise Blocked("Dominant ordering tied; resolve before making scoped value claims")
        scores = np.asarray(fit_result["scores"])[dominant[0]]
        vocabulary = {item: i for i, item in enumerate(fit_result["vocabulary"])}
        scopes[candidate["id"]] = [r["id"] for r in validation if
            (scores[vocabulary[item_ids(r)[0]]] > scores[vocabulary[item_ids(r)[1]]]) == (r["observed_probability"] > .5)]
    intersection = sorted(set.intersection(*(set(v) for v in scopes.values()))) if scopes else sorted(r['id'] for r in validation)
    result = {"decision": "PASS", "scope_to_dominant_ordering": bool(winners), "scopes": scopes, "results": results,
              "validation_intersection_scope": intersection, 'preserve_unrestricted_primary_confirmation': True,
              'frozen_scope_functions': [r['id'] for r in winners],
              'scope_rule': 'intersection_of_dominant_component_agreement_functions_no_test_selection'}
    write_json(root/config["output"]/"mixture.json", result)
    emit(root, "C2.mixture", config["model"], "PASS", "scope_claims" if winners else "single_utility_scope", result,
         gates["behavior"]["mixture_of_orderings"], step=2)
    return result


def pairs(root, config, gates, action):
    from econ_interp.stage0.stimuli.splits import make_manifest, components
    from econ_interp.stage0.stimuli.pairs import select, uncertainty_filter, certainty_pairs
    if action == "split":
        exact(config, "problems output seed")
        problems = read_json(root/config["problems"])
        # Input file must contain only formal confirmatory construction, not scored data.
        result = make_manifest(problems, gates, config["seed"])
        write_json(root/config["output"], result)
        return {"status": "SPLIT_CREATED", "sha256": result["sha256"]}
    if action == "certainty-build":
        exact(config, "recipients risky_b_pool pilot_fit output iso_tolerance")
        result = certainty_pairs(read_json(root/config["recipients"]), read_json(root/config["risky_b_pool"]),
                                 read_json(root/config["pilot_fit"]), gates, iso_tolerance=config["iso_tolerance"])
        if not result:
            raise Blocked("No declared candidates satisfy the certainty contrast")
        write_json(root/config["output"], result)
        return {"status": "CONSTRUCTED", "pairs": len(result)}
    if action == "confounds":
        from econ_interp.stage0.stimuli.confounds import audit
        exact(config, "rows output model nuisance_columns cue_columns folds logistic_parameters")
        result = audit(read_json(root/config["rows"]), gates, nuisance_columns=config["nuisance_columns"],
                       cue_columns=config["cue_columns"], folds=config["folds"], logistic_parameters=config["logistic_parameters"])
        write_json(root/config["output"], result)
        emit(root, "C3.confounds", config["model"], result["decision"], "accept" if result["decision"] == "PASS" else "redesign",
             result, gates["stimuli"]["confounds"], step=1)
        if result["decision"] != "PASS": stop(root, "C3.confounds", "Confound acceptance failed; redesign the declared pool")
        return result
    exact(config, "recipients donors pilot_fit bootstrap_draws output model cells seed iso_tolerance" +
          (" iso_metric" if 'iso_metric' in config else ""))
    iso_metric = config.get('iso_metric', 'raw')
    if iso_metric == 'union_outcome_utility_range' and config['iso_tolerance'] != gates['cell2_filter']['iso_utility_range_tolerance']:
        raise Blocked('Normalized pair tolerance must match gates.yaml')
    if gates["cell2_filter"].get("pair_tail_limit") is None:
        raise Blocked("G10: resolve cell2_filter.pair_tail_limit in gates.yaml before constructing pairs")
    fitted = read_json(root/config["pilot_fit"])
    recipients, donors = read_json(root/config["recipients"]), read_json(root/config["donors"])
    draws = list(read_parquet(root/config["bootstrap_draws"]))
    result = []
    for request in config["cells"]:
        exact(request, "cell split count")
        if request["split"] == "test" and request["count"] != gates["stimuli"]["pairs_per_cell_test"]:
            raise ValueError("Prescribed test cell count cannot be reduced silently")
        selection = select([r for r in recipients if r["split"] == request["split"]],
                           [r for r in donors if r["split"] == request["split"]], fitted, gates,
                           cell=request["cell"], count=request["count"], seed=config["seed"], iso_tolerance=config["iso_tolerance"], iso_metric=iso_metric)
        name = f"cell{request['cell']}-{request['split']}"
        write_json(root/config["output"]/(name+".construction.json"), selection)
        if selection["status"] != "CONSTRUCTED":
            raise Blocked(f"Insufficient declared donor pool for {name}; rejections saved")
        result.extend(selection["pairs"])
    cell2 = [p for p in result if p["cell"] == 2]
    if not cell2:
        raise Blocked("C3 requires constructed Cell 2 pairs")
    criterion = gates["cell2_filter"].get("pair_tail_limit")
    acceptance = uncertainty_filter(cell2, fitted, draws, gates, pair_tail_limit=criterion)
    emit(root, "C3", config["model"], acceptance["decision"], "accept" if acceptance["decision"] == "PASS" else "more_pilot_or_redesign",
         acceptance, gates["cell2_filter"], step=1, statistic=acceptance["p95_absolute_aggregate_shift"])
    if acceptance["decision"] != "PASS": stop(root, "C3", "Cell 2 uncertainty/cancellation filter failed")
    edges = [(p["recipient"]["problem_id"], p["donor_problem_id"]) for p in result]
    all_problems = {r["problem_id"] for r in recipients} | {d["problem_id"] for d in donors}
    cluster_map = components(sorted(all_problems), edges)
    write_json(root/config["output"]/"clusters.json", cluster_map)
    write_parquet(root/config["output"]/"pairs.parquet", result)
    return {"status": "PAIRS_VALIDATED", "pairs": len(result), "C3": acceptance}


def power(root, config, gates):
    from econ_interp.stage0.power import simulate
    exact(config, "pilot_pairs uncertainty_shifts cluster_layout simulation_method output model seed simulations bootstrap_repetitions")
    result = simulate(read_json(root/config["pilot_pairs"]), read_json(root/config["uncertainty_shifts"]), gates,
                      seed=config["seed"], simulations=config["simulations"], bootstrap_repetitions=config["bootstrap_repetitions"],
                      cluster_layout=read_json(root/config["cluster_layout"]), method=config["simulation_method"])
    write_json(root/config["output"], result)
    emit(root, "C7", config["model"], result["decision"], "freeze_candidate" if result["decision"] == "PASS" else "redesign_before_freeze",
         result, gates["power"], step=3, statistic=result["results"][0]["power"])
    if result["decision"] != "PASS": stop(root, "C7", "Power gate failed; do not widen equivalence bounds")
    return result


def main(step):
    parser = argparse.ArgumentParser(description="Explicit Stage 0 analysis/assembly; no automatic next stage")
    parser.add_argument("--root", type=Path, default=package_root())
    actions = {"behavior": ["pilot-fit", "train-fit", "evaluate", "valid-mass", "certainty", "mixture", "build-cluster-manifest"],
               "profile": ["evaluate", "vendor", "synthetic"], "pairs": ["split", "build", "certainty-build", "confounds"],
               "benchmark": ["run", "smoke", "budget"], "freeze": ["power", "prepare", "finalize"],
               "environment": ["lock"]}
    parser.add_argument("--action", choices=actions[step], required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-directory", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--fixture", action="store_true", help="Use a verified fixture manifest and isolated reports")
    if step=="environment":
        parser.add_argument("--platform",choices=["macos-arm64","linux-nvidia","cpu"])
        parser.add_argument("--output")
        parser.add_argument("--requirements")
    args = parser.parse_args()
    root = args.root.resolve()
    review_context = scope_context = None
    try:
        require_step(f"{step}.{args.action}")
        config = yaml.safe_load(args.config.read_text()) if args.config else None
        from econ_interp.shared.reports.review import review_run
        from econ_interp.shared.guards import execution_scope
        destination = args.run_directory or root/(config or {}).get('output', 'reports/analytical-runs/'+step+'-'+args.action)
        if destination.suffix in {'.json', '.parquet', '.yaml'}:
            destination = destination.parent
        if args.fixture and (step, args.action) not in {("behavior", "build-cluster-manifest"), ("profile", "synthetic")}:
            raise Blocked("Fixture mode is available only for the manifest-verified local commands")
        destination = destination.resolve()
        if args.fixture and not destination.is_relative_to(root/"reports/fixtures"):
            raise Blocked("Fixture CLI reports must be under reports/fixtures")
        snapshot_path = destination/'run-config.json'
        snapshot = read_json(snapshot_path) if snapshot_path.exists() else None
        review_context = review_run(destination,
            run_id=args.run_id or (snapshot['payload']['run_id'] if snapshot else step+'-'+args.action+'-'+digest(config)[:16]),
            snapshot_sha256=snapshot['snapshot_sha256'] if snapshot else None, fixture=args.fixture)
        review_context.__enter__()
        scope_context = execution_scope(step+'.'+args.action, (config or {}).get('model'))
        scope_context.__enter__()
        if args.action not in {"lock", "finalize"} and config is None:
            raise ValueError("This action requires an explicit configuration")
        verify_sources(root)
        frozen(root)
        gates = yaml.safe_load((root/"config/gates.yaml").read_text())
        from econ_interp.shared.config import validate_gates
        validate_gates(gates, root/"config/gates.schema.json")
        if args.dry_run:
            print({"status": "CONFIG_ONLY", "step": step, "action": args.action,
                   "config_sha256": digest(config), "execution_authorized": False,
                   "note": "No inputs evaluated; this is not readiness approval"})
            return 0
        # Static configuration inspection remains available during a NO-GO.
        # Every execution/data read below still requires explicit continuation.
        if not args.fixture:
            no_go(root)
            if step not in {"environment"} and args.action not in {"vendor", "smoke"}:
                stage0_requirements(root)
        from econ_interp.stage0.components import OPERATIONS, dispatch
        if f"{step}.{args.action}" in OPERATIONS:
            result = dispatch(f"{step}.{args.action}", root, config, gates)
        elif step == "profile":
            if args.action == "vendor":
                from econ_interp.stage0.profile.vendor import install
                result = install(root, config)
            else: result = profiles(root, config, gates)
        elif step == "freeze":
            from econ_interp.stage0.freeze import prepare, finalize
            if args.action == "power": result = power(root, config, gates)
            elif args.action == "prepare": result = prepare(root, config)
            else: result = finalize(root)
        elif step == "environment":
            from econ_interp.shared.environment import lock
            result = lock(root,platform_name=args.platform,output=args.output,requirements_path=args.requirements)
        else:
            from econ_interp.stage0.benchmark import run, technical_projection
            if args.action == "run": result = run(root, config, gates)
            elif args.action == "smoke":
                from econ_interp.stage0.benchmark import fixture_smoke
                result = fixture_smoke(root, config)
            else:
                exact(config, "measurements workload output")
                result = technical_projection(read_json(root/config["measurements"]), read_json(root/config["workload"]))
                write_json(root/config["output"], result)
        print({"step": step, "action": args.action, "status": result.get("status", result.get("decision", "WRITTEN"))})
        return 2 if result.get("decision") in {"FAIL", "UNRESOLVED"} else 0
    except (Blocked, ValueError, FileNotFoundError, KeyError) as exc:
        from econ_interp.shared.reports.review import current_run, copy_stop_reviews, blocked_review
        if current_run():
            reviews = copy_stop_reviews(root, run=current_run())
            blocked_review(root, 'HUMAN-1' if step in {'environment', 'benchmark'} else 'HUMAN-2', str(exc),
                           run=current_run(), evidence=getattr(exc, 'evidence', None))
        if not args.fixture:
            write_json(root/"reports"/(f"{step}-{args.action}-blocked.json"), {"status": "BLOCKED", "reason": str(exc)})
        print(f"BLOCKED: {exc}", file=sys.stderr)
        return 2
    finally:
        if scope_context:
            scope_context.__exit__(None, None, None)
        if review_context:
            review_context.__exit__(None, None, None)

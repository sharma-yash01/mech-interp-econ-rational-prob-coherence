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
from econ_interp.shared.guards import Blocked, C7_UNRESOLVED, c7_continuation
from econ_interp.shared.config import require_step
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.reports.gate_report import GateReport


def exact(config, names):
    expected = set(names.split())
    if set(config) != expected:
        raise ValueError(f"Missing/unknown configuration keys: {set(config)^expected}")


def emit(root, gate_id, model, decision_value, branch, evidence, threshold, *, step, statistic=None, ci=None):
    from econ_interp.stage0.gate_scope import LEGACY_ROSTER_GATES, analysis_scope
    from econ_interp.shared.reports.review import current_run, write_review
    context = current_run()
    fixture = bool(context and context['fixture'])
    reports_dir = (context['directory'] if fixture else root)/"reports"
    evidence_path = reports_dir/(f"{model}." if model else "")/(gate_id+".evidence.json")
    analysis = analysis_scope(root, model)
    filename = (f"{model}." if model else "")+gate_id+".json"
    gate_path = reports_dir/"gates"/filename
    if (gate_id in LEGACY_ROSTER_GATES and analysis == "primary" and gate_path.is_file()
            and read_json(gate_path)["analysis"] == "exploratory"):
        raise Blocked("Re-emit the saved screening report through the roster amendment")
    write_json(evidence_path, evidence)
    report = GateReport(gate_id=gate_id, step=step, model=model, analysis=analysis,
                        inputs_sha256=digest(evidence), statistic=statistic, ci95=ci,
                        threshold=threshold, permuted_p95=None, decision=decision_value,
                        branch_taken=branch, timestamp="fixture" if fixture else datetime.now(timezone.utc).isoformat(),
                        git_commit="fixture" if fixture else git_revision(root))
    write_json(gate_path, report.model_dump())
    run = current_run() or {'directory': root/'reports'/'analytical-runs'/digest(evidence),
                            'run_id': 'legacy-analysis-'+digest(evidence), 'fixture': False}
    review = write_review(root, report.model_dump(), evidence, run=run,
                         references=[str(evidence_path.relative_to(root)), str(gate_path.relative_to(root))])
    # Per-run immutable packet survives later replacement of the legacy index.
    if current_run() is not None:
        current_run().setdefault('gate_reviews', {})[gate_id] = review
    return report.model_dump()


def stop(root, gate, reason, *, model=None):
    """Record a NO-GO without forging a human resolution."""
    from econ_interp.shared.reports.review import current_run, checkpoint, _publish
    from econ_interp.shared.io import canonical
    context = current_run()
    review = (context or {}).get('gate_reviews', {}).get(gate)
    record = {"gate_id": gate, "human_label": checkpoint(gate), "decision": "STOP", "reason": reason,
              "run_id": (context or {}).get('run_id'), "analytical_review": review,
              "signed_by": None, "signed_at": None}
    if model:
        record["model"] = model
    name = "NOGO-"+gate+(f".{model}" if model else "")+".yaml"
    if context:
        _publish(context['directory']/"decisions"/name, canonical(record)+b'\n')
    target = root/"decisions"/name
    # Never replace historical stop/resolution evidence with a later attempt.
    if not (context and context['fixture']) and not target.exists():
        _publish(target, canonical(record)+b'\n')
    raise Blocked(reason)


def observations(root, config, *, allowed_splits=None):
    from econ_interp.stage0.behavior.data import join, binary, require_crossed
    from econ_interp.stage0.stimuli.label_swap import verify_supplement
    split = read_json(root/config["split_manifest"]) if config["split_manifest"] else None
    clusters = (read_json(root/config["cluster_manifest"]) if config["cluster_manifest"]
                else {key: key for key in (split or {}).get("assignments", {})})
    verify_supplement(root/config["stimuli"], root/config["swapped_stimuli"])
    halves = [(config["stimuli"], d) for d in config["scores"]] + [(config["swapped_stimuli"], d) for d in config["swapped_scores"]]
    configurations = [read_json(root/directory/"complete.json")["model"] for _, directory in halves]
    if any(model["name"] != config["model"] for model in configurations):
        raise Blocked("Configured analysis model does not match collection provenance")
    if len({(model.get("revision"), model.get("tokenizer_revision")) for model in configurations}) != 1:
        raise Blocked("Crossed behavior requires matching model and tokenizer revisions")
    joined = [r for stimuli, directory in halves for r in
              join(root/stimuli, root/directory, split, allowed_splits=allowed_splits)]
    if len({r["id"] for r in joined}) != len(joined):
        raise ValueError("Score directories overlap")
    if len({r["model_revision"] for r in joined}) != 1:
        raise Blocked("Cannot pool behavioral models")
    return require_crossed(binary(joined, clusters, {}))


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
    if read_json(root/config["stimuli"]/"design_manifest.json").get("label_assignment"):
        # The recorded gate stays with the original prompts; report this half beside it.
        result["gate_report"] = "not_written_label_swapped_supplement"
        write_json(root/config["output"], result)
        return result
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
    exact({key: value for key, value in config.items() if key != "bootstrap_workers"}, "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest specs output model fold_seed bootstrap_seed comparison_seed")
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
                           store=RecordStore(output/"bootstrap_records", {**identity, "selected": selected}),
                           workers=config.get("bootstrap_workers", 1))
    write_parquet(output/"fits.parquet", list(fitted.values()))
    write_parquet(output/"bootstrap_draws.parquet", draws)
    tail = (1-gates["behavior"]["utility_gate"]["logloss_paired_ci_level"])/2
    intervals = {key: np.quantile([d["params"][key] for d in draws], [tail, 1-tail]).tolist() for key in fitted[selected]["params"]}
    selection = {"selected_id": selected, "best_by_family": best, "parameter_intervals": intervals,
                 "input_sha256": digest(rows), "specs_sha256": file_hash(root/config["specs"]),
                 "comparison": advantage, "mixture_status": "PENDING_SEPARATE_MIXTURE_CHECK"}
    write_json(output/"selection.json", selection)
    write_json(output/"selected.fit.json", fitted[selected])
    emit(root, "C2.family", config["model"], "PASS", fitted[selected]["spec"]["family"], selection,
         gates["behavior"]["family_selection"], step=2, statistic=advantage["mean"], ci=advantage["ci"])
    return {"status": "PILOT_FIT_COMPLETE", "selected_id": selected, "mixture_check": "pending"}


def train_fit(root, config, gates):
    from econ_interp.stage0.behavior.fit import fit
    from econ_interp.stage0.behavior.gate_eval import fit_development

    optional = {"certainty_report", "certainty_evidence", "bootstrap_workers", "bootstrap_seed"}
    exact({k: v for k, v in config.items() if k not in optional},
          "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest pilot_output output model")
    observed = observations(root, config, allowed_splits={"pilot", "train", "validation"})
    rows = [r for r in observed if r["split"] in {"pilot", "train"}]
    if {r["split"] for r in rows} != {"pilot", "train"}:
        raise ValueError("Training fits require pilot plus train behavior, never validation/test")
    pilot = root/config["pilot_output"]
    selection = read_json(pilot/"selection.json")
    fits = {r["id"]: r for r in read_parquet(pilot/"fits.parquet")}
    if (root/"config/scientific-spec.yaml").is_file():
        return fit_development(root, config, rows, selection, {name: fitted["spec"] for name, fitted in fits.items()}, gates)
    selected_ids = set(selection["best_by_family"].values())
    refits = [fit(rows, fits[name]["spec"], gates, allowed_splits={"pilot", "train"}) for name in sorted(selected_ids)]
    write_parquet(root/config["output"]/"fits.parquet", refits)
    write_json(root/config["output"]/"selection.json", selection)
    write_json(root/config["output"]/"selected.fit.json", next(r for r in refits if r["id"] == selection["selected_id"]))
    return {"status": "TRAIN_FIT_COMPLETE", "fitted_models": len(refits)}


def evaluate(root, config, gates):
    from econ_interp.stage0.behavior.gate_eval import evaluate as corrected_evaluation

    optional = {"certainty_report", "certainty_evidence", "study_pairs"}
    exact({k: v for k, v in config.items() if k not in optional},
          "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest trained_output output model dissociation_rows certainty_pairs certainty_seed seed calibration_bins hit_tie_policy")
    return corrected_evaluation(root, config, gates)


def measure_certainty(rows, gates, *, seed):
    from econ_interp.shared.analysis.bootstrap import interval
    if any(r["split"] not in {"pilot", "train", "validation"} for r in rows):
        raise Blocked("Certainty gate cannot read test behavior")
    result = interval([r["risky_gap"]-r["sure_gap"] for r in rows], rows,
                      repetitions=gates["bootstrap"]["gate_B"], level=gates["behavior"]["certainty_effect"]["ci_level"],
                      seed=seed, stratify=False)
    return {**result, "decision": "PASS", "risky_only": result["ci"][0] > 0 or result["ci"][1] < 0}


def certainty(root, config, gates):
    exact(config, "pairs output model seed")
    result = measure_certainty(read_json(root/config["pairs"]), gates, seed=config["seed"])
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
    from econ_interp.shared.response_protocol import GRID_PROTOCOL
    from econ_interp.stage0.profile.datasets import profile_groups
    from econ_interp.stage0.profile.power import family_admission
    from econ_interp.stage0.profile.synthetic import generate, option_a_evidence, parallel, reuse_evidence
    from econ_interp.stage0.profile.datasets import attempt

    exact({k: v for k, v in config.items() if k not in {"power_results", "workers", "control_cache", "budget_fits"}},
          "stimuli scores bindings equality_tolerance output model seed tie_policy seu_forms coherence_dataset")
    budget_fits = config.get("budget_fits", "inline")
    if budget_fits not in ("inline", "defer", "only"):
        raise ValueError("budget_fits must be inline, defer, or only")
    if any(read_json(root/path/"complete.json")["model"]["name"] != config["model"] for path in config["scores"]):
        raise Blocked("Profile scores do not belong to the configured model")
    rows = [r for directory in config["scores"] for r in join(root/config["stimuli"], root/directory)]
    instruments = [r for r in rows if r["formal"]["kind"] in {"afriat", "seu", "belief"}]
    if not instruments:
        raise Blocked("Profile scoring requires measured budget or belief inputs")
    scorer = Scorer(root, read_json(root/config["bindings"]))
    policy = yaml.safe_load((root/"config/scientific-spec.yaml").read_text())
    protocol = {r.get("response_protocol") for r in instruments}
    if len(protocol) != 1:
        raise Blocked("Do not mix response protocols in a profile")
    split_power = protocol == {GRID_PROTOCOL}
    if budget_fits == "only" and not split_power:
        raise Blocked("Standalone budget fits require the grid profile protocol")
    workers = config.get("workers", 1)
    if split_power and config["seu_forms"] != policy["profile"]["seu_forms"]:
        raise Blocked("SEU forms changed from the configured synthetic policy")
    binding = {"design_sha256": file_hash(root/config["stimuli"]/"design_manifest.json"),
               "scorer_sha256": verify(root)["sha256"]}
    if split_power:
        if config.get("power_results"):
            power_input = reuse_evidence(read_json(root/config["power_results"]), instruments, policy, gates, **binding)
        else:
            power_input = option_a_evidence(instruments, policy, gates, scorer, fixture=False, workers=workers, **binding)
        grouped = profile_groups(rows, config["seu_forms"])
    else:
        power_input = generate(instruments, policy, gates, scorer, **binding)
    power = check(power_input, gates, equality_tolerance=config["equality_tolerance"])
    output = root/config["output"]
    if budget_fits != "only":
        write_json(output/"profile_power.json", power)
    if split_power:
        admission = family_admission(power)
    else:
        outcomes = defaultdict(list)
        for dataset in power_input["datasets"]:
            outcomes[dataset["dataset"][0]].append(dataset["decision"] == "PASS")
        admission = {kind: bool(outcomes[kind]) and all(outcomes[kind]) for kind in ("afriat", "seu", "belief")}
    if any(r["split"] != "profile" for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise Blocked("Profiles require nonoverlapping, complete profile datasets")
    if len({r["model_revision"] for r in rows}) != 1:
        raise Blocked("Do not combine profile results from different models")
    if set(config["seu_forms"].values()) != {"stated", "omitted"}:
        raise Blocked("SEU requires both explicitly mapped probability forms")
    if budget_fits == "only":
        from econ_interp.shared.io import RecordStore, source_hash
        from econ_interp.stage0.profile.budget_fits import fit_budget_instruments

        directory = output/"exploratory-budget-fits"
        store = RecordStore(directory/"records", {
            "config": config, "rows_sha256": digest(instruments), "acceptance_sha256": digest(power_input),
            "scorer_and_design": binding, "gates": gates, "policy": policy, "source_sha256": source_hash(),
        })
        results = fit_budget_instruments(grouped, admission, policy["profile"]["budget_utility_fits"],
                                         seed=config["seed"], workers=workers, store=store)
        incomplete = sum(row.get("status") == "INCOMPLETE" for row in results)
        if results:
            write_parquet(directory/"profile_budget_fits_exploratory.parquet", results)
            status = "EXPLORATORY_BUDGET_FITS_INCOMPLETE" if incomplete else "EXPLORATORY_BUDGET_FITS_WRITTEN"
        else:
            status = "EXPLORATORY_BUDGET_FITS_NO_ACCEPTED_INSTRUMENTS"
        report = {"status": status, "analysis": "exploratory", "instruments": len(results), "incomplete": incomplete}
        write_json(directory/"budget_fits_exploratory.json", report)
        return report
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
    measure = option_a_distribution if split_power else index_distribution
    primary_id = config["coherence_dataset"]
    primary_groups = [items for group, items in groups.items()
                      if group[0] == "afriat" and ":".join((*group, "ccei")) == primary_id]
    if len(primary_groups) != 1:
        raise Blocked("Resolve the prespecified coherence dataset; do not choose it from scores")
    seed = int(digest([config["seed"], primary_id])[:16], 16)
    coherent = {"id": primary_id, "analysis": "primary",
                **measure(primary_groups[0], scorer, "ccei", gates, seed=seed, tie_policy=config["tie_policy"])}
    threshold = gates["profile"]["coherence_precondition"]
    passed = (admission["afriat"] and coherent["modal"] >= threshold["ccei_min"]
              and coherent["modal"] > coherent["random_p95"])
    decision = "PASS" if passed else "FAIL" if admission["afriat"] else "UNRESOLVED"
    branch = "coherent" if passed else "descriptive_fit" if admission["afriat"] else "instrument_unresolved"
    coherent.update(coherence_decision=decision, afriat_instrument_accepted=admission["afriat"], advisory=False)
    write_parquet(output/"profile.parquet", [coherent])
    emit(root, "C2.coherence", config["model"], decision, branch, coherent, threshold,
         step=2, statistic=float(coherent["modal"]))

    def advisory_error(identifier, reason):
        results.append({"id": "exploratory-" + identifier, "analysis": "exploratory",
                        "status": "INCOMPLETE", "reason": str(reason)})

    results = [coherent]
    options = {"control_cache": root/config["control_cache"]} if split_power and config.get("control_cache") else {}
    planned = []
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
            if identifier != primary_id:
                seed = int(digest([config["seed"], identifier])[:16], 16)
                planned.append((identifier, "exploratory" if kind == "belief" or metric == "mpi" else "primary",
                                (items, scorer, metric, gates), {"seed": seed, "tie_policy": config["tie_policy"], **options}))
    measured = parallel(attempt, [(measure, arguments, keywords) for _, _, arguments, keywords in planned], workers)
    for (identifier, analysis, _, _), outcome in zip(planned, measured):
        if "error" in outcome:
            advisory_error(identifier, outcome["error"])
        else:
            results.append({"id": identifier, "analysis": analysis, **outcome["value"]})
    if split_power:
        arm_p = {r["id"].replace(":P:", ":N:"): r for r in results if r.get("metric") == "ccei" and ":P:" in r["id"]}
        arithmetic = [{"id": r["id"], "arm_N": r["modal"], "arm_P": arm_p[r["id"]]["modal"],
                       "p_minus_n": arm_p[r["id"]]["modal"]-r["modal"]}
                      for r in results if r["id"] in arm_p]
        if arithmetic:
            results.append({"id": "afriat_payout_display", "analysis": "primary", "comparisons": arithmetic})
        if budget_fits == "inline":
            from econ_interp.stage0.profile.budget_fits import fit_budget_instruments

            results.extend(fit_budget_instruments(grouped, admission, policy["profile"]["budget_utility_fits"],
                                                  seed=config["seed"], workers=workers))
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
                try:
                    choice, = items
                    a, b = valued[choice["problem_id"]][1], valued[choice["problem_id"]][2]
                    p = role_probabilities(choice)
                    report = compare_ce(a, b, "a" if p["a"] > p["b"] else "b" if p["b"] > p["a"] else None)
                except (RuntimeError, ValueError, ArithmeticError, KeyError) as exc:
                    advisory_error(":".join(group), exc)
                    continue
                ce_reports.append({"id": ":".join(group), "analysis": "primary", **report})
        if ce_reports:
            results.extend(ce_reports)
            results.append({"id": "ce_rule_sensitivity", "analysis": "primary",
                            "summary": ce_summary(ce_reports, gates["transfer"]["ce_choice_order_agreement_min"])})
    for group, items in sorted(choices.items()):
        family = group[0]
        try:
            if family == "dominance": value = dominance(items[0])
            elif family.startswith("independence_"): value = independence(items)
            elif family == "transitivity": value = weak_transitivity(items)
            elif family == "decoy": value = regularity(items)
            else: continue
            summary = sampled_index(items, family, gates, seed=int(digest([config["seed"], group])[:16], 16), tie_policy=config["tie_policy"])
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            advisory_error(":".join(group), exc)
            continue
        results.append({"id": ":".join(group), "analysis": "exploratory" if family == "decoy" else "primary", **value, **summary})
    for result in results[1:]:
        result["advisory"] = True
    for analysis, name in [("primary", "profile.parquet"), ("exploratory", "profile_exploratory.parquet")]:
        subset = [r for r in results if r["analysis"] == analysis]
        if subset: write_parquet(root/config["output"]/name, subset)
    report = {"status": "PROFILE_WRITTEN", "coherent": passed, "coherence_decision": decision, "accepted_instruments": admission, "transitivity_mixture_comparison": "per_triple_convex_hull", "unseen_lottery_mixture": "separate_DEF-17_resolution_required"}
    if split_power and budget_fits == "defer":
        report["budget_fits"] = "DEFERRED"
    return report


def mixture(root, config, gates):
    import numpy as np
    from econ_interp.stage0.behavior.mixture import fit, predict
    from econ_interp.stage0.behavior.noise import probability
    from econ_interp.stage0.behavior.select import paired_advantage
    feature_mode = 'feature_spec' in config
    fields = "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest evaluation_scores swapped_evaluation_scores utility_fit output model seed "
    exact(config, fields + ("feature_spec" if feature_mode else "max_iterations tolerance initial_score_sd optimizer_options"))
    if feature_mode:
        from econ_interp.stage0.behavior.feature_mixture import fit, predict, dominant_scope
        from econ_interp.shared.config_data import parse_data
        specification = parse_data((root/config['feature_spec']).read_bytes())['mixture']
    pilot = [r for r in observations(root, config) if r["family"] == "gain"]
    if any(r["split"] != "pilot" for r in pilot):
        raise Blocked("Mixture item scores are fit on pilot data only")
    eval_config = {**config, "scores": config["evaluation_scores"], "swapped_scores": config["swapped_evaluation_scores"]}
    fit_path = root/config["utility_fit"]
    scope_path = fit_path.with_name("fit-scope.json")
    risky_only = False
    if scope_path.is_file():
        scope = read_json(scope_path)
        if scope["model"] != config["model"] or scope["files"]["selected.fit.json"] != file_hash(fit_path):
            raise Blocked("Mixture requires the bound utility fit")
        risky_only = scope["risky_only"]
        if risky_only:
            pilot = [row for row in pilot if row["b_type"] == "risky"]
    validation = primary([r for r in observations(root, eval_config) if r["split"] == "validation"], gates, risky_only=risky_only)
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


def repair_status(root, config, gate, evidence):
    """Bind a signed prescribed repair to the failed measurement and its distinct retest."""
    filename = config.get("repair_record")
    if filename is None:
        return False
    from econ_interp.stage0.freeze import safe_path
    record = yaml.safe_load(safe_path(root, filename).read_bytes())
    allowed = {"C3": {"more_pilot", "redesign_pairs"}, "C7": {"more_independent_test_problems", "redesign_pairs"}}
    if (record.get("gate_id") != gate or record.get("model") != config["model"] or
            record.get("decision") != "RESUME" or not record.get("signed_by") or not record.get("signed_at") or
            record.get("repair") not in allowed[gate]):
        raise Blocked("Missing signed model-specific prescribed repair")
    prior = safe_path(root, record["previous_gate_report"])
    if file_hash(prior) != record["previous_gate_report_sha256"]:
        raise Blocked("Prior failed gate report differs from the repair's binding")
    previous = GateReport.model_validate(read_json(prior))
    if ((previous.model, previous.gate_id, previous.decision) != (config["model"], gate, "FAIL") or
            previous.inputs_sha256 == digest(evidence)):
        raise Blocked("The repair must bind a distinct retest of a prior failure on this model")
    evidence["repair_record_sha256"] = file_hash(safe_path(root, filename))
    evidence["previous_gate_report_sha256"] = file_hash(prior)
    return True


def pairs(root, config, gates, action):
    if action == "close-call-repair":
        from econ_interp.stage0.stimuli.close_call import run
        return run(root, config, gates)
    if action in {"inputs", "evaluation-inputs", "power-inputs", "certainty-design", "swap-design"}:
        from econ_interp.stage0.stimuli import pair_inputs
        operation = {"inputs": pair_inputs.build, "evaluation-inputs": pair_inputs.evaluate_inputs,
                     "power-inputs": pair_inputs.build_power_inputs, "certainty-design": pair_inputs.certainty_design,
                     "swap-design": pair_inputs.swap_design}[action]
        return operation(root, config, gates)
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
        from econ_interp.stage0.gate_scope import analysis_scope, bound_gate
        from econ_interp.stage0.stimuli.confounds import audit, UndefinedAudit
        from econ_interp.stage0.stimuli.pair_inputs import pair_policy

        common = "rows output model nuisance_columns cue_columns folds logistic_parameters"
        branch_fields = "ev_rows inputs_manifest utility_report utility_evidence"
        model = config["model"]
        by_branch = any(key in config for key in branch_fields.split()) or analysis_scope(root, model) == "primary"
        exact(config, common + (" " + branch_fields if by_branch else ""))
        policy = pair_policy(root)["confounds"]
        if by_branch and any(config[key] != policy[policy_key] for key, policy_key in
                             (("cue_columns", "single_cues"), ("folds", "folds"), ("logistic_parameters", "logistic_parameters"))):
            raise Blocked("Confound recipe disagrees with the scientific specification")
        inputs = {"utility": config["rows"]}
        manifest = None
        branch = "utility"
        if by_branch:
            report, _ = bound_gate(root, model, "C2.utility_gate", report_name=config["utility_report"],
                                   evidence_name=config["utility_evidence"])
            branch = {"PASS": "utility", "FAIL": "ev"}.get(report.decision)
            if branch is None or report.branch_taken != branch:
                raise Blocked("Resolve the utility-gate branch before emitting C3.confounds")
            manifest = read_json(root/config["inputs_manifest"])
            if manifest["model"] != model:
                raise Blocked("Confound inputs belong to a different model")
            features = ["position", "label", "digit_count", "token_length", *manifest["template_features"]]
            if config["nuisance_columns"] != features:
                raise Blocked("Confound nuisance columns differ from the constructed inputs")
            inputs["ev"] = config["ev_rows"]
            expected = {"utility": "dissociation.json", "ev": "dissociation-ev.json"}
            if any(file_hash(root/name) != manifest["files"][expected[target]] for target, name in inputs.items()):
                raise Blocked("Confound rows changed after pair-input construction")
        versions = {}
        for target, name in inputs.items():
            rows = read_json(root/name)
            try:
                measured = audit(rows, gates, nuisance_columns=config["nuisance_columns"],
                                 cue_columns=config["cue_columns"], folds=config["folds"],
                                 logistic_parameters=config["logistic_parameters"], branch=target,
                                 reporting_tiers=policy["reporting_tiers"])
            except UndefinedAudit as error:
                measured = {"decision": "FAIL", "target": target, "limits_failed": [str(error)]}
            if manifest is not None:
                measured["construction"] = manifest["dissociation_ev" if target == "ev" else "dissociation"]
                if measured["construction"]["status"] != "BALANCED":
                    measured["decision"] = "FAIL"
                    measured["limits_failed"].append("no_balanced_set")
            versions[target] = measured
        result = {**versions[branch], "versions": versions}
        write_json(root/config["output"], result)
        emit(root, "C3.confounds", model, result["decision"], "accept" if result["decision"] == "PASS" else "redesign",
             result, gates["stimuli"]["confounds"], step=1)
        if result["decision"] != "PASS":
            stop(root, "C3.confounds", "Confound acceptance failed for this model", model=model)
        return result
    from econ_interp.stage0.stimuli.pair_inputs import exact_span_rule, pair_policy
    from econ_interp.stage0.stimuli.pairs import DAS_POOL, other_presentations
    optional = {"repair_record", "iso_metric", "constructed_donors", "pair_input_manifest"}
    exact({k: v for k, v in config.items() if k not in optional},
          "recipients donors pilot_fit bootstrap_draws output model cells seed iso_tolerance")
    iso_metric = config.get('iso_metric', 'raw')
    if iso_metric == 'union_outcome_utility_range' and config['iso_tolerance'] != gates['cell2_filter']['iso_utility_range_tolerance']:
        raise Blocked('Normalized pair tolerance must match gates.yaml')
    if gates["cell2_filter"].get("pair_tail_limit") is None:
        raise Blocked("G10: resolve cell2_filter.pair_tail_limit in gates.yaml before constructing pairs")
    constructed = read_json(root/config["constructed_donors"]) if "constructed_donors" in config else None
    policy = pair_policy(root)
    preferred = policy["donor_construction"]["preferred_per_recipient"] if constructed is not None else None
    rebuild = exact_span_rule(policy, config["model"])
    exact_splits = rebuild["splits"] if rebuild else ()
    if rebuild and (constructed is None or "pair_input_manifest" not in config):
        raise Blocked("D40 requires the bound equal-length pair inputs")
    fitted = read_json(root/config["pilot_fit"])
    recipients, donors = read_json(root/config["recipients"]), read_json(root/config["donors"])
    risky_only, extra_edges = False, []
    if "pair_input_manifest" in config:
        record = read_json(root/config["pair_input_manifest"])
        if record["model"] != config["model"] or record["inputs_sha256"]["fit"] != digest(fitted):
            raise Blocked("Pair inputs differ from their model or pilot-fit binding")
        if rebuild and record.get("exact_option_a_span_rebuild") != {
                "policy": rebuild, "authority_sha256": file_hash(root/rebuild["authority"])}:
            raise Blocked("Run pair inputs again under the D40 equal-length policy")
        expected = {"recipients": "recipients.json", "donors": "donors.json", "constructed_donors": "constructed-donors.json"}
        if any(file_hash(root/config[key]) != record["files"][name] for key, name in expected.items()):
            raise Blocked("Pair inputs changed after construction")
        binding = record["close_call_repair"]
        if not binding or file_hash(root/binding["path"]) != binding["sha256"]:
            raise Blocked("Pairs require the bound close-call repair")
        risky_only, extra_edges = binding["risky_only"], [*binding["test_cluster_edges"], *binding["validation_cluster_edges"]]
    draws = list(read_parquet(root/config["bootstrap_draws"]))
    condition = gates["primary_analysis"]
    primary_key = (condition["template"], condition["frame"], 1 if condition["position"] == "first_listed" else -1)
    result, repeated, supply = [], [], {}
    for request in config["cells"]:
        exact(request, "cell split count")
        cell, split = request["cell"], request["split"]
        if split == "test" and request["count"] != gates["stimuli"]["pairs_per_cell_test"]:
            raise ValueError("Prescribed test cell count cannot be reduced silently")
        if cell == DAS_POOL and split != "train":
            raise Blocked("The DAS training pool uses train problems only")
        # Cells are selected in the primary condition, then repeated elsewhere. The DAS pool keeps DEF-13's pooled templates.
        pool = [r for r in recipients if r["split"] == split and
                (cell == DAS_POOL or ((r["template"], r["frame"], r["a_first_sign"]) == primary_key
                 and (not risky_only or r["b_type"] == "risky")))]
        selection = select(pool, [r for r in donors if r["split"] == split], fitted, gates, cell=cell, count=request["count"],
                           seed=config["seed"], iso_tolerance=config["iso_tolerance"], iso_metric=iso_metric,
                           constructed=None if cell == DAS_POOL else constructed, preferred_per_recipient=preferred,
                           exact_splits=exact_splits)
        name = f"cell{cell}-{split}"
        write_json(root/config["output"]/(name+".construction.json"), selection)
        supply[name] = {k: selection[k] for k in ("status", "available", "available_by_label", "available_recipient_problems",
                                             "pairs_from_extra_donors") if k in selection}
        result.extend(selection["pairs"])
        if cell != DAS_POOL:
            repeated.extend(other_presentations(selection["pairs"], [r for r in donors if r["split"] == split], fitted, gates,
                                                 exact_splits=exact_splits))
    write_json(root/config["output"]/"supply.json", supply)
    short = sorted(name for name, value in supply.items() if value["status"] != "CONSTRUCTED")
    if short:
        raise Blocked(f"Insufficient declared donor pool for {', '.join(short)}; counts saved in supply.json")
    cell2 = [p for p in result if p["cell"] == 2]
    if not cell2:
        raise Blocked("C3 requires constructed Cell 2 pairs")
    criterion = gates["cell2_filter"].get("pair_tail_limit")
    acceptance = uncertainty_filter(cell2, fitted, draws, gates, pair_tail_limit=criterion)
    repaired = repair_status(root, config, "C3", acceptance)
    branch = "accept" if acceptance["decision"] == "PASS" else "repairs_exhausted" if repaired else "more_pilot_or_redesign"
    emit(root, "C3", config["model"], acceptance["decision"], branch,
         acceptance, gates["cell2_filter"], step=1, statistic=acceptance["p95_absolute_aggregate_shift"])
    if acceptance["decision"] != "PASS" and not repaired:
        stop(root, "C3", "Cell 2 uncertainty/cancellation filter failed", model=config["model"])
    # DAS training pairs never enter an interval, so they do not tie problems into one resampling cluster.
    links = [(p["recipient"]["split"], p["recipient"]["problem_id"], p["donor_problem_id"]) for p in result if p["cell"] != DAS_POOL]
    all_problems = {r["problem_id"] for r in recipients} | {d["problem_id"] for d in donors}
    cluster_map = components(sorted(all_problems), [*extra_edges, *(edge[1:] for edge in links)])
    write_json(root/config["output"]/"clusters.json", cluster_map)
    write_json(root/config["output"]/"dependency-links.json",
               sorted({edge[1:] for edge in links if edge[0] != "test" and edge[1] != edge[2]}))
    pair_path = root/config["output"]/"pairs.parquet"
    pair_rows = [{**p, "cluster_id": cluster_map[p["recipient"]["problem_id"]]} for p in result+repeated]
    write_parquet(pair_path, pair_rows)
    from econ_interp.stage0.stimuli.development_pairs import eligible, publish_view
    if any(eligible(pair) for pair in pair_rows):
        publish_view(pair_path, config["model"], rows=pair_rows)
    if rebuild:
        output = root/config["output"]
        write_json(output/"manifest.json", {
            "model": config["model"], "exact_option_a_span_rebuild": record["exact_option_a_span_rebuild"],
            "pair_input_manifest_sha256": file_hash(root/config["pair_input_manifest"]),
            "files": {name: file_hash(output/name) for name in ("pairs.parquet", "clusters.json", "supply.json")},
        })
    return {"status": "PAIRS_VALIDATED" if acceptance["decision"] == "PASS" else "CAUSAL_INELIGIBLE",
            "pairs": len(result), "secondary_pairs": len(repeated), "C3": acceptance}


def power(root, config, gates):
    from econ_interp.stage0.power import simulate
    exact({k: v for k, v in config.items() if k != "repair_record"},
          "pilot_pairs uncertainty_shifts cluster_layout simulation_method output model seed simulations bootstrap_repetitions")
    result = simulate(read_json(root/config["pilot_pairs"]), read_json(root/config["uncertainty_shifts"]), gates,
                      seed=config["seed"], simulations=config["simulations"], bootstrap_repetitions=config["bootstrap_repetitions"],
                      cluster_layout=read_json(root/config["cluster_layout"]), method=config["simulation_method"])
    repaired = repair_status(root, config, "C7", result)
    write_json(root/config["output"], result)
    # D73: the failure stands, and the model continues with its causal headline unresolved.
    continues = config["model"] in c7_continuation(root)
    branch = ("freeze_candidate" if result["decision"] == "PASS" else C7_UNRESOLVED if continues
              else "repairs_exhausted" if repaired else "redesign_before_freeze")
    emit(root, "C7", config["model"], result["decision"], branch,
         result, gates["power"], step=3, statistic=result["results"][0]["power"])
    if result["decision"] != "PASS" and not repaired and not continues:
        stop(root, "C7", "Power gate failed; do not widen equivalence bounds", model=config["model"])
    return result


def main(step):
    parser = argparse.ArgumentParser(description="Explicit Stage 0 analysis/assembly; no automatic next stage")
    parser.add_argument("--root", type=Path, default=package_root())
    actions = {"behavior": ["pilot-fit", "train-fit", "evaluate", "valid-mass", "certainty", "mixture", "build-cluster-manifest", "recovery", "re-emit-roster-gates", "cue-table", "gate-table"],
               "profile": ["evaluate", "vendor", "synthetic"], "pairs": ["split", "inputs", "build", "certainty-build", "confounds", "evaluation-inputs", "power-inputs", "certainty-design", "swap-design", "close-call-repair"],
               "benchmark": ["prepare", "run", "estimate", "smoke", "budget", "certify"], "freeze": ["power", "selections", "prepare", "finalize", "expansion-freeze"],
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
        gates = yaml.safe_load((root/"config/gates.yaml").read_text())
        from econ_interp.shared.config import validate_gates
        validate_gates(gates, root/"config/gates.schema.json")
        if args.dry_run:
            print({"status": "CONFIG_ONLY", "step": step, "action": args.action,
                   "config_sha256": digest(config), "execution_authorized": False,
                   "note": "No inputs evaluated; this is not readiness approval"})
            return 0
        from econ_interp.stage0.components import OPERATIONS, dispatch
        if f"{step}.{args.action}" in OPERATIONS:
            result = dispatch(f"{step}.{args.action}", root, config, gates)
        elif step == "behavior" and args.action == "re-emit-roster-gates":
            from econ_interp.stage0.gate_scope import reemit
            exact(config, "model")
            result = reemit(root, config["model"])
        elif step == "behavior" and args.action in {"cue-table", "gate-table"}:
            from econ_interp.stage0.behavior.study_reports import gate_table, write_cue_report
            if args.action == "gate-table":
                exact(config, "output build_cue_reports" if "build_cue_reports" in config else "output")
                result = gate_table(root, config)
            else:
                result = write_cue_report(root, config, gates)
        elif step == "behavior" and args.action == "recovery":
            from econ_interp.stage0.behavior.recovery import run
            result = run(root, config, gates)
        elif step == "profile":
            if args.action == "vendor":
                from econ_interp.stage0.profile.vendor import install
                result = install(root, config)
            else: result = profiles(root, config, gates)
        elif step == "freeze":
            from econ_interp.stage0.freeze import prepare, finalize
            if args.action == "power":
                result = power(root, config, gates)
            elif args.action == "selections":
                from econ_interp.stage0.cohort_freeze import build_selections
                result = build_selections(root, config)
            elif args.action == "expansion-freeze":
                from econ_interp.stage0.expansion_freeze import freeze
                result = freeze(root, config)
            elif args.action == "prepare":
                if config.get("schema_version") == 2:
                    from econ_interp.stage0.cohort_freeze import prepare_cli
                    result = prepare_cli(root, config)
                else:
                    result = prepare(root, config)
            elif read_json(root/"prereg/frozen_candidate.json").get("schema_version") == 2:
                from econ_interp.stage0.cohort_freeze import finalize as finalize_cohort
                result = finalize_cohort(root, run_directory=destination, run_id=args.run_id)
            else:
                result = finalize(root)
        elif step == "environment":
            from econ_interp.shared.environment import lock
            result = lock(root,platform_name=args.platform,output=args.output,requirements_path=args.requirements)
        else:
            from econ_interp.stage0.benchmark import run, technical_projection
            if args.action == "prepare":
                from econ_interp.stage0.benchmark import prepare_pairs
                result = prepare_pairs(root, config, gates)
            elif args.action == "certify":
                from econ_interp.stage0.benchmark import certify
                result = certify(root, config, gates, run_directory=destination,
                                 run_id=args.run_id or 'technical-benchmark-'+digest(config)[:16])
            elif args.action in {"run", "estimate"}:
                result = run(root, config, gates, estimate=args.action == "estimate")
            elif args.action == "smoke":
                from econ_interp.stage0.benchmark import fixture_smoke
                result = fixture_smoke(root, config)
            else:
                exact(config, "measurements workload output")
                result = technical_projection(read_json(root/config["measurements"]), read_json(root/config["workload"]))
                write_json(root/config["output"], result)
        summary = {"step": step, "action": args.action, "status": result.get("status", result.get("decision", "WRITTEN"))}
        if step == "profile" and "budget_fits" in result:
            summary["budget_fits"] = result["budget_fits"]
        print(summary)
        return 2 if (result.get("decision") in {"FAIL", "UNRESOLVED"}
                     or result.get("status") == "EXPLORATORY_BUDGET_FITS_INCOMPLETE") else 0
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

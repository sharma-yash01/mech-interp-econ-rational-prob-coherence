"""D64 fit scopes, the deciding utility evaluation and its historical comparison."""
import numpy as np

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, atomic_bytes, digest, file_hash, read_json, read_parquet, write_json, write_parquet
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.gate_scope import bound_gate
from econ_interp.stage0.stimuli.confounds import unique_items


HEURISTICS = ("priority", "max_payoff", "min_payoff", "max_probability", "probability_of_minimum")


def _certainty(root, config):
    report, evidence = bound_gate(root, config["model"], "C2.certainty", report_name=config.get("certainty_report"),
                                  evidence_name=config.get("certainty_evidence"))
    if report.decision != "PASS" or type(evidence.get("risky_only")) is not bool:
        raise Blocked("The corrected utility gate requires resolved certainty evidence")
    return report.inputs_sha256, evidence["risky_only"]


def fit_development(root, config, rows, selection, specs, gates):
    from econ_interp.stage0.behavior.fit import fit, joint_bootstrap

    policy = parse_data((root/"config/scientific-spec.yaml").read_bytes())
    declaring = policy["behavior"]["corrected_utility_evaluation"]
    certainty_hash, risky_only = _certainty(root, config)
    output = root/config["output"]
    best = selection["best_by_family"]
    minimum = specs[best["probability_of_minimum"]]
    ev = specs[best["ev"]]
    legacy = {**minimum, "family": "probability_of_minimum_legacy"}
    chance = {**minimum, "id": "chance_of_winning-contextual", "family": "chance_of_winning"}
    sure = {**ev, "id": "ev-plus-sure-b", "family": "ev_plus_sure_b",
            "bounds": {**ev["bounds"], "sure_b_logit": declaring["sure_B_logit_bounds"]},
            "initial_points": [{**point, "sure_b_logit": point["position"]} for point in ev["initial_points"]]}
    training_splits = set(declaring["risky_B_fit_splits"])

    def fit_scope(items):
        if {row["split"] for row in items} != training_splits:
            raise Blocked("Final fits need eligible rows in both pilot and train")
        return {name: fit(items, specs[name], gates, allowed_splits=training_splits) for name in sorted(set(best.values()))}

    full = fit_scope(rows)
    historical = {**full, legacy["id"]: fit(rows, legacy, gates, allowed_splits=training_splits)}
    active_rows = [row for row in rows if row["b_type"] == "risky"] if risky_only else rows
    deciding = fit_scope(active_rows) if risky_only else dict(full)
    descriptive = [fit(active_rows, chance, gates, allowed_splits=training_splits)]
    if not risky_only:
        descriptive.append(fit(active_rows, sure, gates, allowed_splits=training_splits))
    pilot_rows = [row for row in rows if row["split"] == "pilot"]
    cue_pilot = fit(pilot_rows, minimum, gates, allowed_splits={"pilot"})
    selected = selection["selected_id"]
    intervals = selection["parameter_intervals"]
    if risky_only:
        risky_pilot = [row for row in active_rows if row["split"] == "pilot"]
        seed = config.get("bootstrap_seed", policy["seeds"]["joint_bootstrap"])
        identity = {"rows_sha256": digest(risky_pilot), "spec": specs[selected], "gates": gates,
                    "seed": seed, "certainty_sha256": certainty_hash}
        draws = joint_bootstrap(risky_pilot, specs[selected], gates, seed=seed,
                                store=RecordStore(output/"risky-pilot-bootstrap-records", identity),
                                workers=config.get("bootstrap_workers", 1))
        write_parquet(output/"risky-pilot-bootstrap.parquet", draws)
        tail = (1-gates["behavior"]["utility_gate"]["logloss_paired_ci_level"])/2
        names = ("alpha", "gamma") if specs[selected]["family"] == "rdu" else ("alpha",)
        intervals = {name: np.quantile([r["params"][name] for r in draws], [tail, 1-tail]).tolist() for name in names}
    write_parquet(output/"fits-all-problems.parquet", list(full.values()))
    write_parquet(output/"fits-legacy-rule.parquet", list(historical.values()))
    write_parquet(output/"fits.parquet", list(deciding.values()))
    write_parquet(output/"descriptive-fits.parquet", descriptive)
    write_json(output/"selection.json", selection)
    write_json(output/"selected.fit.json", deciding[selected])
    write_json(output/"probability-of-minimum-pilot-refit.json", cue_pilot)
    files = ("fits-all-problems.parquet", "fits-legacy-rule.parquet", "fits.parquet", "descriptive-fits.parquet",
             "selected.fit.json", "selection.json",
             "probability-of-minimum-pilot-refit.json")
    if risky_only:
        files += ("risky-pilot-bootstrap.parquet",)
    scope = {"model": config["model"], "risky_only": risky_only, "certainty_sha256": certainty_hash,
             "parameter_intervals": intervals, "parameter_interval_scope": "risky_B_pilot" if risky_only else "all_pilot",
             "files": {name: file_hash(output/name) for name in files}}
    write_json(output/"fit-scope.json", scope)
    return {"status": "TRAIN_FIT_COMPLETE", "fitted_models": len(deciding), "risky_only": risky_only}


def option_value_disagreements(rows, fitted):
    family, parameters = fitted["spec"]["family"], fitted["params"]
    return [(value(r["a"], family, parameters)-value(r["b"], family, parameters),
             value(r["a"], "ev", {})-value(r["b"], "ev", {})) for r in unique_items(rows).values()]


def _cell2_drift(path, fitted, gates):
    from econ_interp.stage0.stimuli.pairs import normalized_difference, predicted_gap

    normalized, logits = [], []
    for pair in read_parquet(path):
        if pair["cell"] != 2 or pair["analysis"] != "primary" or pair["recipient"]["split"] not in {"train", "validation"}:
            continue
        base = pair["recipient"]
        changed = {**base, "a": pair["donor_a"]}
        normalized.append(normalized_difference(base["a"], changed["a"], fitted["spec"]["family"], fitted["params"]))
        logits.append(abs(predicted_gap(changed, fitted, gates)-predicted_gap(base, fitted, gates)))
    def summary(values):
        return dict(zip(("median", "p95", "max"), np.quantile(values, [.5, .95, 1.]).tolist())) if values else None
    return {"n": len(normalized), "normalized_utility_difference": summary(normalized),
            "absolute_predicted_logit_shift": summary(logits), "scope": "train_and_validation"}


def evaluate(root, config, gates):
    from econ_interp.stage0.behavior.fit import loss_vector
    from econ_interp.stage0.behavior.select import calibration, hit_rate, paired_advantage, utility_gate
    from econ_interp.stage0.runner import emit, observations, primary

    certainty_hash, risky_only = _certainty(root, config)
    observed = observations(root, config, allowed_splits={"train", "validation"})
    validation = primary([r for r in observed if r["split"] == "validation"], gates, risky_only=risky_only)
    directory = root/config["trained_output"]
    scope = read_json(directory/"fit-scope.json")
    if ((scope["model"], scope["risky_only"], scope["certainty_sha256"]) != (config["model"], risky_only, certainty_hash)
            or any(file_hash(directory/name) != expected for name, expected in scope["files"].items())):
        raise Blocked("Utility evaluation and the deciding train fit must bind the same certainty scope")
    selection = read_json(directory/"selection.json")
    selected, best = selection["selected_id"], selection["best_by_family"]
    active = {r["id"]: r for name in ("fits.parquet", "descriptive-fits.parquet") for r in read_parquet(directory/name)}
    historical = {r["id"]: r for r in read_parquet(directory/"fits-legacy-rule.parquet")}
    if read_json(directory/"selected.fit.json") != active[selected]:
        raise Blocked("The deciding fits differ from the selected fit intended for freeze")

    def predict(fit, rows):
        return [probability(row, fit["spec"], fit["params"], gates) for row in rows]

    def predictions(fits):
        table = {}
        for name, fitted in fits.items():
            if (set(fitted["fit_splits"]) != {"pilot", "train"}
                    or any(row["id"] in fitted["spec"]["excluded_prompt_ids"] for row in validation)):
                raise Blocked("Utility gate needs applicable pilot+train fits on the same validation rows")
            table[name] = predict(fitted, validation)
        return table

    active_predictions, old_predictions = predictions(active), predictions(historical)
    source = root/config["dissociation_rows"]
    inputs = read_json(source.parent/"inputs.json")
    if inputs["model"] != config["model"]:
        raise Blocked("Utility gate dissociation set belongs to a different model")
    def menus(name, *, b_scope):
        path = source.parent/name
        if inputs["files"][name] != file_hash(path):
            raise Blocked("Utility gate dissociation stimuli changed after construction")
        rows = read_json(path)
        if any(row["split"] not in {"pilot", "train", "validation"} for row in rows):
            raise Blocked("Utility gate refuses protected rows even for descriptive comparisons")
        return [row for row in rows if not b_scope or row["b_type"] == "risky"]

    deciding_menus = menus(source.name, b_scope=risky_only)
    raw_menus = menus("dissociation-candidates.json", b_scope=risky_only)
    old_menus = menus("dissociation-legacy.json", b_scope=False)
    values = option_value_disagreements(deciding_menus, active[selected])
    untrimmed = option_value_disagreements(raw_menus, active[selected])
    old_values = list(zip(predict(historical[selected], old_menus), predict(historical[best["ev"]], old_menus)))
    tie = config["hit_tie_policy"]
    seed = config["seed"]
    def perform(predicted, intervals, comparisons, kind):
        best_hit = max(hit_rate(validation, predicted[best[key]], tie) for key in HEURISTICS)
        return utility_gate(validation, predicted[selected], predicted[best["ev"]], predicted[best["priority"]],
                            intervals, comparisons, best_hit, active[selected]["spec"]["family"], gates, seed,
                            tie_policy=tie, disagreement_kind=kind)

    result = perform(active_predictions, scope["parameter_intervals"], values, "values")
    old = perform(old_predictions, selection["parameter_intervals"], old_values, "probabilities") if old_values else {
        "decision": "UNRESOLVED", "reason": "no_legacy_dissociation_items"}
    result.update(risky_only=risky_only, fit_scope_sha256=file_hash(directory/"fit-scope.json"),
                  selected_fit_sha256=file_hash(directory/"selected.fit.json"),
                  parameter_interval_scope=scope["parameter_interval_scope"],
                  untrimmed_disagreement={"items": len(untrimmed), "disagreements": sum(a*b < 0 for a, b in untrimmed)},
                  old_rule=old)
    rivals = {"chance_of_winning": active_predictions["chance_of_winning-contextual"],
              "ev_plus_sure_b": active_predictions[best["ev"]] if risky_only else active_predictions["ev-plus-sure-b"]}
    result["descriptive_comparisons"] = {
        name: paired_advantage(validation, active_predictions[selected], rival, gates, seed) for name, rival in rivals.items()}
    result["descriptive_comparisons"]["sure_term_constant_in_risky_scope"] = risky_only
    if risky_only and config.get("study_pairs"):
        result["risky_fit_cell2_drift"] = _cell2_drift(root/config["study_pairs"], active[selected], gates)
    output = root/config["output"]
    write_json(output/"utility_gate_legacy.json", old)
    write_json(output/"utility_gate.json", result)
    metrics = [{"id": name, "log_loss": float(loss_vector([r["observed_probability"] for r in validation], p).mean()),
                "hit_rate": hit_rate(validation, p, tie), "calibration": calibration(validation, p, config["calibration_bins"])}
               for name, p in active_predictions.items()]
    write_parquet(output/"behavior_metrics.parquet", metrics)
    lines = ["# Stage 0 behavioral evaluation", "",
             f"The corrected utility gate returns {result['decision']} on the {result['branch']} branch.",
             f"The historical rule returns {old['decision']}.", "",
             f"Failed conditions are {', '.join(result['failed_conditions']) or 'none'}.", ""]
    lines += [f"- {m['id']} has log loss {m['log_loss']:.6g} and hit rate {m['hit_rate']:.6g}." for m in metrics]
    atomic_bytes(output/"behavior_report.md", ("\n".join(lines)+"\n").encode())
    from econ_interp.stage0.behavior.study_reports import write_cue_report
    write_cue_report(root, config, gates, observed)
    emit(root, "C2.utility_gate", config["model"], result["decision"], result["branch"], result,
         gates["behavior"]["utility_gate"], step=2, statistic=result["hit_rate"])
    return result

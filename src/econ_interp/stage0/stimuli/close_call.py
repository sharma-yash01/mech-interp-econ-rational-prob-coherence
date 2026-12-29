"""D54 calibration and the model-specific D68 stimulus supplement, on test and (D72) validation menus."""
from collections import Counter
from fractions import Fraction
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logit

from econ_interp.shared.config import StimuliConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.reports.review import _publish
from econ_interp.shared.splits import validate_manifest
from econ_interp.stage0.behavior.likelihood import GroupedLikelihood
from econ_interp.stage0.gate_scope import bound_gate
from econ_interp.stage0.stimuli.audit import audit_repair
from econ_interp.stage0.stimuli.design import reference
from econ_interp.stage0.stimuli.label_swap import build as build_swap, verify_supplement
from econ_interp.stage0.stimuli.pair_inputs import pilot_fit, substitute
from econ_interp.stage0.stimuli.pairs import predicted_gap


def primary_condition(row, gates):
    condition = gates["primary_analysis"]
    order = 1 if condition["position"] == "first_listed" else -1
    return (row["template"], row["frame"], row["a_first_sign"]) == (condition["template"], condition["frame"], order)


def _terms(prediction, label, sure):
    return [1., prediction, label, sure, sure*prediction]


def corrected_gap(row, raw, coefficients):
    if coefficients is None:
        return raw
    return float(np.dot(coefficients, _terms(raw, row["a_label_sign"], row["b_type"] == "sure")))


def calibrate(rows, fitted, gates, settings, *, risky_only):
    if any(row["split"] not in {"train", "validation"} for row in rows):
        raise Blocked("Close-call calibration refuses outcomes outside train and validation")
    data = {"train": {}, "validation": {}}
    for row in rows:
        if row["family"] != "gain" or not primary_condition(row, gates):
            continue
        key = row["problem_id"], row["a_label_sign"]
        table = data[row["split"]]
        if key in table:
            raise Blocked("Duplicate primary-condition readout in close-call calibration")
        prediction = predicted_gap(row, fitted, gates)
        table[key] = (prediction, row["observed_gap"], row["b_type"] == "sure")
    if any(not table or any((pid, -sign) not in table for pid, sign in table) for table in data.values()):
        raise Blocked("Close-call calibration needs both letters in train and validation")

    def arrays(table):
        keys = sorted(table)
        raw, observed, sure = np.asarray([table[key] for key in keys], float).T
        design = np.asarray([_terms(pred, label, b) for pred, (_, label), b in zip(raw, keys, sure)])
        if not np.isfinite(design).all() or not np.isfinite(observed).all():
            raise Blocked("Close-call calibration needs finite logit gaps")
        return keys, raw, observed, design

    _, _, train, train_x = arrays(data["train"])
    coefficients, _, rank, _ = np.linalg.lstsq(train_x, train, rcond=None)
    keys, raw, observed, design = arrays(data["validation"])
    corrected = design@coefficients
    cut = gates["behavior"]["near_indifference_abs_gap_max"]
    is_close = np.abs(observed) <= cut

    def metrics(gaps):
        predicted_close = np.abs(gaps) <= cut
        precision = float(is_close[predicted_close].mean()) if predicted_close.any() else None
        return {"precision": precision, "rmse": float(np.sqrt(np.mean((observed-gaps)**2)))}

    before, after = metrics(raw), metrics(corrected)
    base = float(is_close.mean())
    passes = (rank == train_x.shape[1] and after["precision"] is not None
              and after["precision"] >= base+settings["precision_gain_over_base_rate_min"]
              and after["rmse"] < before["rmse"])
    differences = dict(zip(keys, observed-(corrected if passes else raw)))
    residuals = [[float(differences[problem, s]) for s in (1, -1)]
                 for problem in sorted({pid for pid, _ in keys
                                        if not risky_only or not data["validation"][pid, 1][2]})]
    if not residuals:
        raise Blocked("No paired validation residuals for the selected primary B scope")
    return {"repair": "R1" if passes else settings["fallback"], "coefficients": coefficients.tolist() if passes else None,
            "estimated_coefficients": coefficients.tolist(), "rank": int(rank), "train_rows": len(train),
            "validation_rows": len(keys), "validation_base_rate": base, "raw": before, "corrected": after,
            "validation_residual_pairs": residuals, "risky_only": risky_only}


def _gamble_references(sure, used, *, probabilities, seed):
    """Balance the recorded probabilities subject to the same-mean, unique-menu constraint."""
    if not sure:
        return {}
    if len(sure) % len(probabilities):
        raise Blocked("D68 needs equal probability counts")
    slots = [Fraction(str(p)) for p in probabilities for _ in range(len(sure)//len(probabilities))]
    costs = np.random.default_rng(seed).random((len(sure), len(slots)))
    choices = {}
    for i, (problem, a, b) in enumerate(sure):
        for p in sorted(set(slots)):
            try:
                _, high, low = reference(b.ev, True, p)
            except ValueError:
                continue
            # A narrower same-mean lottery can avoid a duplicate on the same design grid.
            for width in range(int((high-low)/p.denominator), 0, -1):
                candidate = Lottery.two(p, b.ev+(p.denominator-p.numerator)*width, b.ev-p.numerator*width)
                if (a, candidate) not in used:
                    choices[i, p] = candidate
                    break
    for i in range(len(sure)):
        for j, p in enumerate(slots):
            if (i, p) not in choices:
                costs[i, j] = np.inf
    try:
        rows, cols = linear_sum_assignment(costs)
    except ValueError as error:
        raise Blocked("Cannot assign balanced nonduplicating D68 reference gambles on the approved grid") from error
    return {sure[i][0]: choices[i, slots[j]] for i, j in zip(rows, cols)}


def _predictions(a, options, fitted, gates, coeff):
    order = 1 if gates["primary_analysis"]["position"] == "first_listed" else -1
    rows = [{"a": a.as_dict(), "b": b.as_dict(), "b_type": "sure" if len(b.outcomes) == 1 else "risky",
             "a_first_sign": order, "a_label_sign": sign, "observed_probability": .5}
            for b in options for sign in (1, -1)]
    likelihood = GroupedLikelihood(rows, fitted["spec"], gates)
    raw = logit(likelihood.predictions(fitted["params"])[likelihood.indices])
    if not np.isfinite(raw).all():
        raise Blocked("A titration candidate has a nonfinite predicted logit gap")
    corrected = np.asarray([corrected_gap(row, gap, coeff) for row, gap in zip(rows, raw)])
    return raw.reshape(-1, 2), corrected.reshape(-1, 2)


def plan_split(problems, assignments, fitted, gates, settings, calibration, maximum, *, split="test", occupied=()):
    """Titrate one split's formal menus. `occupied` holds menus another repaired split already uses."""
    if any(any(k.startswith(("observed", "readout", "label_logits")) for k in p) for p in problems):
        raise Blocked("Titration accepts formal stimulus designs only")
    menus = {p["id"]: tuple(Lottery.from_dict(option) for option in p["items"][0]["options"])
             for p in problems if p["family"] == "gain"}
    chosen_split = sorted(pid for pid in menus if assignments.get(pid) == split)
    if len(chosen_split) != gates["stimuli"]["splits"][split]:
        raise Blocked(f"Close-call repair needs every declared {split} problem")
    used = {*menus.values(), *occupied}
    risky_only = calibration["risky_only"]
    additions = {}
    if risky_only:
        cfg = settings["two_gamble_supply"]
        sure = [(pid, *menus[pid]) for pid in chosen_split if len(menus[pid][1].outcomes) == 1]
        if len(sure)*2 != len(chosen_split):
            raise Blocked(f"D68 starts from the half-sure base {split} design")
        additions = _gamble_references(sure, used, probabilities=cfg["probability_high"], seed=cfg["seed"])
        used.update((menus[pid][0], b) for pid, b in additions.items())
    revised, expectations = {}, []
    raw_now, raw_after, corrected_after = 0, 0, 0
    cutoff = gates["behavior"]["near_indifference_abs_gap_max"]
    residuals = np.asarray(calibration["validation_residual_pairs"])
    for pid in chosen_split:
        a, original = menus[pid]
        start = additions.get(pid, original)
        choices = [start]
        if calibration["repair"] == "R1":
            probability, _ = start.outcomes[0]
            grid = ([Lottery.sure(x) for x in range(maximum+1)] if len(start.outcomes) == 1 else
                    [Lottery.two(probability, x, start.outcomes[1][1])
                     for x in range(int(start.outcomes[1][1])+1, maximum+1)])
            choices.extend(b for b in grid if (a, b) not in used and b != a)
        raw, fixed = _predictions(a, choices, fitted, gates, calibration["coefficients"])
        objective = np.abs(fixed).mean(axis=1)
        best = int(np.flatnonzero(np.isclose(objective, objective.min(), rtol=0, atol=1e-12))[0])
        chosen = choices[best]
        used.add((a, chosen))
        raw_now += bool(np.any(np.abs(raw[0]) <= cutoff))
        raw_after += bool(np.any(np.abs(raw[best]) <= cutoff))
        corrected_after += bool(np.any(np.abs(fixed[best]) <= cutoff))
        expectations.append(float(np.any(np.abs(residuals+fixed[best]) <= cutoff, axis=1).mean()))
        revised[pid] = {"original": original.as_dict(), "reference": start.as_dict(), "primary": chosen.as_dict(),
                        "secondary_sure": pid in additions, "expected_close": expectations[-1]}
    counts = {"raw_predicted_before_titration": raw_now, "raw_predicted": raw_after,
              "corrected_predicted": corrected_after, "expected_close": sum(expectations),
              "primary_problems": len(chosen_split), "added_two_gamble_problems": len(additions)}
    by_a, edges = {}, []
    if risky_only:
        for pid in chosen_split:
            a = menus[pid][0]
            first = by_a.setdefault(a, pid)
            if first != pid:
                edges.append([first, pid])
    return revised, counts, edges


def _patched_problem(problem, value):
    if value["original"] == value["primary"]:
        return problem
    if value.get("pair_only"):
        first = problem["items"][0]
        added = {**first, "options": [first["options"][0], value["primary"]], "pair_only": True}
        return {**problem, "items": [*problem["items"], added]}
    a, b = problem["items"][0]["options"]
    replacement = {**problem["items"][0], "options": [a, value["primary"]]}
    outcomes = Lottery.from_dict(value["primary"]).outcomes
    params = {**problem["params"], "b_p": str(outcomes[0][0]), "b_hi": int(outcomes[0][1]),
              "b_lo": int(outcomes[1][1]) if len(outcomes) == 2 else 0}
    relations = {**problem["relations"], "b_type": "risky" if len(outcomes) == 2 else "sure",
                 "ev_gap": str(Lottery.from_dict(a).ev-Lottery.from_dict(value["primary"]).ev)}
    secondary = [{**problem["items"][0], "analysis": "secondary"}] if value["secondary_sure"] else []
    return {**problem, "params": params, "relations": relations,
            "items": [replacement, *problem["items"][1:], *secondary], "split": "test"}


def _stimulus_files(source, output, design, revised, problems, templates, report, acceptance):
    changed = {pid: value for pid, value in revised.items() if value["original"] != value["primary"]}
    updates = {"problems.json": [_patched_problem(p, changed[p["id"]]) if p["id"] in changed else p for p in problems]}
    for filename in design["prompt_files"]:
        old_rows = read_json(source/filename)
        last_item = {}
        for row in old_rows:
            last_item[row["problem_id"]] = max(row["item_index"], last_item.get(row["problem_id"], 0))
        rendered = []
        for row in old_rows:
            value = changed.get(row["problem_id"])
            if value is None or row["formal"]["kind"] != "choice":
                rendered.append(row)
                continue
            if value.get("pair_only"):
                # The scored original keeps its identity; the repaired menu is an extra row for pairs.
                rendered += [row, substitute(row, "b", value["primary"], templates[row["template"]],
                                             {"split": "validation", "pair_only": True, "close_call_source_prompt": row["id"],
                                              "item_index": last_item[row["problem_id"]]+1})]
                continue
            rendered.append(substitute(row, "b", value["primary"], templates[row["template"]],
                                       {"split": "test", "close_call_source_prompt": row["id"]}))
            if value["secondary_sure"]:
                index = 1+last_item[row["problem_id"]]
                secondary = {k: v for k, v in row.items() if k != "id"}
                secondary.update(analysis="secondary", split="test", item_index=index, d68_original_sure=True)
                rendered.append({"id": digest(secondary), **secondary})
        if rendered != old_rows:
            updates[filename] = rendered
    output.mkdir()
    files = {}
    for name in design["files"]:
        json_name = name.removesuffix(".parquet")+".json"
        if name in updates:
            write_json(output/name, updates[name])
        elif name.endswith(".parquet") and json_name in updates:
            write_parquet(output/name, updates[json_name])
        else:
            shutil.copyfile(source/name, output/name)
        files[name] = file_hash(output/name)
    write_json(output/"close-call-construction.json", acceptance)
    files["close-call-construction.json"] = file_hash(output/"close-call-construction.json")
    write_json(output/"design_manifest.json", {**design, "files": files, "supplement_kind": "close_call_repair",
               "source_design_sha256": file_hash(source/"design_manifest.json"), "repair_binding": digest(report),
               "prompts": sum(len(read_json(output/name)) for name in design["prompt_files"])})


def run(root, config, gates):
    from econ_interp.stage0.runner import exact, observations

    root = Path(root).resolve()
    exact(config, "stimuli swapped_stimuli scores swapped_scores split_manifest cluster_manifest model stimuli_config "
                  "pilot_output certainty_report certainty_evidence output")
    policy = parse_data((root/"config/scientific-spec.yaml").read_bytes())
    model = config["model"]
    if model not in policy["coverage"]["models"] or (root/"prereg/frozen.json").exists():
        raise Blocked("Close-call repair requires an unfrozen Job 2 roster model")
    rule = policy["analysis"]["job2"]["close_call_repair_rule"]
    certificate, certainty = bound_gate(root, model, "C2.certainty", report_name=config["certainty_report"],
                                       evidence_name=config["certainty_evidence"])
    if certificate.decision != "PASS" or type(certainty.get("risky_only")) is not bool:
        raise Blocked("Close-call repair requires the resolved C2.certainty result")
    source = root/config["stimuli"]
    supplement = root/config["swapped_stimuli"]
    verify_supplement(source, supplement)
    split = read_json(root/config["split_manifest"])
    design = read_json(source/"design_manifest.json")
    if "problems.json" not in design["files"] or design.get("supplement_kind"):
        raise Blocked("Repair requires the registered original formal problems")
    problems = read_json(source/"problems.json")
    validate_manifest(split, {p["id"] for p in problems if p["family"] == "gain" and p["split"] == "unassigned"},
                      gates["stimuli"]["splits"])
    fit = pilot_fit(root, config["pilot_output"])
    rows = observations(root, config, allowed_splits={"train", "validation"})
    calibration = calibrate(rows, fit, gates, rule, risky_only=certainty["risky_only"])
    maximum = max(policy["pairs"]["donor_construction"]["maximum_payoff"].values())
    revised, counts, edges = plan_split(problems, split["assignments"], fit, gates, rule, calibration, maximum)
    options = {p["id"]: Lottery.from_dict(p["items"][0]["options"][0]) for p in problems if p["family"] == "gain"}
    occupied = {(options[pid], Lottery.from_dict(entry["primary"])) for pid, entry in revised.items()}
    validation, validation_counts, validation_edges = plan_split(
        problems, split["assignments"], fit, gates, rule, calibration, maximum, split="validation", occupied=occupied)
    validation = {pid: {**entry, "pair_only": True} for pid, entry in validation.items()}
    templates = {t.id: t for t in load(root/config["stimuli_config"], StimuliConfig).templates}
    acceptance = audit_repair(problems, revised, split["assignments"], risky_only=certainty["risky_only"])
    acceptance = {**acceptance, "validation": audit_repair(problems, validation, split["assignments"], split="validation",
                                                           occupied=occupied, risky_only=certainty["risky_only"])}
    output = (root/config["output"]).resolve()
    if not output.is_relative_to(root) or any(output.is_relative_to(p.resolve()) for p in (source, supplement)):
        raise Blocked("Repair output must be a separate package-local directory")
    report = {"model": model, "calibration": calibration, "counts": counts, "test_cluster_edges": edges,
              "validation_counts": validation_counts, "validation_cluster_edges": validation_edges,
              "authority": {name: file_hash(root/name) for name in (rule["authority"], rule["two_gamble_supply"]["authority"],
                                                                    rule["validation_pairs"]["authority"])},
              "inputs": {"pilot_fit_sha256": digest(fit), "development_rows_sha256": digest(rows),
                         "certainty_sha256": certificate.inputs_sha256, "split_sha256": split["sha256"],
                         "rule_sha256": digest(rule)},
              "status": "REPAIRED" if calibration["repair"] == "R1" else "R3_FALLBACK"}
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".design-") as folder:
        staged = Path(folder)
        _stimulus_files(source, staged/"stimuli", design, {**revised, **validation}, problems, templates, report, acceptance)
        build_swap(staged/"stimuli", staged/"stimuli-label-swap")
        verify_supplement(staged/"stimuli", staged/"stimuli-label-swap")
        for name in ("stimuli", "stimuli-label-swap"):
            target = output/name
            if target.exists():
                fresh = {path.name: file_hash(path) for path in (staged/name).iterdir()}
                if {path.name: file_hash(path) for path in target.iterdir()} != fresh:
                    raise Blocked(f"Refusing to replace a different repaired stimulus design: {target}")
            else:
                (staged/name).rename(target)
    bound = {**report, "stimuli": str((output/"stimuli").relative_to(root)),
             "swapped_stimuli": str((output/"stimuli-label-swap").relative_to(root)),
             "manifests": {name: file_hash(output/name/"design_manifest.json") for name in ("stimuli", "stimuli-label-swap")}}
    _publish(output/"repair.json", canonical(bound)+b"\n")
    _publish(root/"reports/validation"/f"{model}.close-call-repair.json", canonical(bound)+b"\n")
    return bound

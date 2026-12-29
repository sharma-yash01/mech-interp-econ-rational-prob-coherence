"""Descriptive cue agreement and the Job 1 gate table."""
from collections import defaultdict

import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, C7_UNRESOLVED
from econ_interp.shared.io import atomic_bytes, digest, file_hash, read_json, write_json
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.expansion_freeze import ROSTER


CUES = ("chance_of_winning", "max_payoff", "min_payoff", "max_probability")
JOB1_GATES = ("C2.valid_mass", "C2.family", "C2.coherence", "C2.certainty", "C2.utility_gate",
              "C2.mixture", "C3", "C3.confounds", "C7")
JOB2_GATES = ("C2.localization", "C2.routing")


def cue_agreement(rows, gates, *, seed, consistency_min):
    if any(row["split"] not in {"train", "validation"} for row in rows):
        raise Blocked("Cue agreement accepts only scored train and validation items")
    primary = gates["primary_analysis"]
    groups = defaultdict(list)
    for row in rows:
        if (row["family"], row["template"], row["frame"]) == ("gain", primary["template"], primary["frame"]):
            groups[row["split"], row["problem_id"], row["item_index"]].append(row)
    items = []
    wanted = {(-1, -1), (-1, 1), (1, -1), (1, 1)}
    for versions in groups.values():
        if len(versions) != 4 or {(r["a_first_sign"], r["a_label_sign"]) for r in versions} != wanted:
            raise Blocked("Cue agreement requires each of the four presentations exactly once")
        first = versions[0]
        if any(any(row[key] != first[key] for key in ("a", "b", "cluster_id", "b_type")) for row in versions):
            raise Blocked("Cue agreement presentations differ in their formal options or clusters")
        gaps = np.asarray([row["observed_gap"] for row in versions])
        if not np.isfinite(gaps).all():
            raise Blocked("Cue agreement requires finite observed logits")
        differences = {name: value(first["a"], name, {})-value(first["b"], name, {}) for name in ("ev", *CUES)}
        items.append({**first, **differences, "gap": float(gaps.mean()),
                      "consistent": bool((gaps > 0).all() or (gaps < 0).all())})
    consistency = float(np.mean([row["consistent"] for row in items])) if items else None
    result = {"interpretation": "choices agree with", "problems": len(items), "all_four_consistency": consistency,
              "presentation_sensitive": consistency < consistency_min if consistency is not None else None, "by_B_type": {}}
    for b_type in ("sure", "risky"):
        group = [row for row in items if row["b_type"] == b_type]
        agreement = {}
        for cue in CUES:
            contrasts = [row for row in group if row[cue]*row["ev"] < 0]
            following = [float(row["gap"]*row[cue] > 0) for row in contrasts]
            clusters = len({row["cluster_id"] for row in contrasts})
            ci = interval(following, contrasts, repetitions=gates["bootstrap"]["descriptive_B"],
                          level=gates["behavior"]["utility_gate"]["logloss_paired_ci_level"],
                          seed=seed, stratify=False)["ci"] if clusters >= 2 else None
            agreement[cue] = {"count": len(contrasts), "clusters": clusters,
                              "share": float(np.mean(following)) if following else None, "ci95": ci}
        train, validation = ([row for row in group if row["split"] == split] for split in ("train", "validation"))
        y, held = (np.asarray([row["gap"] for row in partition]) for partition in (train, validation))
        denominator = float(((held-held.mean())**2).sum()) if len(held) else 0.
        r2 = {}
        specs = {name: [name] for name in ("ev", *CUES)}
        specs["ev_plus_chance_of_winning"] = ["ev", "chance_of_winning"]
        for name, cols in specs.items():
            score = None
            if len(train) > len(cols) and denominator:
                design = lambda part: np.asarray([[1., *(r[col] for col in cols)] for r in part])
                coef, _, _, _ = np.linalg.lstsq(design(train), y, rcond=None)
                score = float(1-np.square(held-design(validation)@coef).sum()/denominator)
            r2[name] = score
        result["by_B_type"][b_type] = {"problems": len(group), "agree_with_cue_over_ev": agreement,
                                      "train_problems": len(train), "validation_problems": len(validation),
                                      "validation_r2": r2}
    return result


def write_cue_report(root, config, gates, rows=None):
    from econ_interp.stage0.runner import observations

    settings = parse_data((root/"config/scientific-spec.yaml").read_bytes())
    if rows is None:
        rows = observations(root, config, allowed_splits={"train", "validation"})
    result = cue_agreement(rows, gates, seed=config.get("seed", settings["seeds"]["comparisons"]),
                           consistency_min=settings["behavior"]["cue_agreement"]["presentation_consistency_flag_below"])
    value = {"model": config["model"], "status": "WRITTEN", "inputs_sha256": digest(rows),
             "resampling_unit": "dependency_component" if config.get("cluster_manifest") else "problem",
             **result}
    write_json(root/config["output"]/"cue-agreement.json", value)
    return value


def _cue_from_collections(root, model, gates):
    original = f"artifacts/job1-train-validation/{model}/independent"
    swapped = f"artifacts/label-swap/{model}/train-validation-independent"
    split = f"artifacts/full-sweep-grid-v2/{model}/pairs/splits.json"
    cluster = f"artifacts/job1/{model}/analysis-clusters/clusters.json"
    required = [f"{path}/complete.json" for path in (original, swapped)] + [split]
    missing = [path for path in required if not (root/path).is_file()]
    if missing:
        return {"status": "not run", "missing_development_inputs": missing}
    return write_cue_report(root, {
        "model": model, "stimuli": "artifacts/stimuli", "swapped_stimuli": "artifacts/stimuli-label-swap",
        "scores": [original], "swapped_scores": [swapped], "split_manifest": split,
        "cluster_manifest": cluster if (root/cluster).is_file() else None,
        "output": f"artifacts/job1/{model}/evaluation"}, gates)


def gate_table(root, config):
    old_roster = parse_data((root/ROSTER).read_bytes())['instructions']
    policy = parse_data((root/"config/scientific-spec.yaml").read_bytes())['coverage']
    models = [*policy["models"], *old_roster["core_six"],
              *("exploratory-"+m for field in ("expansion_causal_if_gates_pass", "expansion_behavior_only")
                for m in old_roster[field])]
    build_cues = config.get("build_cue_reports", False)
    if type(build_cues) is not bool:
        raise ValueError("build_cue_reports must be true or false")
    gates = parse_data((root/"config/gates.yaml").read_bytes()) if build_cues else None
    reports = []
    for model in dict.fromkeys(models):
        states = {}
        for gate in (*JOB1_GATES, *JOB2_GATES):
            path = root/f"reports/gates/{model}.{gate}.json"
            if not path.is_file():
                status = "not applicable" if gate in JOB2_GATES and model not in policy["models"] else "not run"
                states[gate] = {"status": status, "failed_conditions": []}
                continue
            report = read_json(path)
            evidence_path = root/f"reports/{model}./{gate}.evidence.json"
            evidence = read_json(evidence_path) if evidence_path.is_file() else {}
            verdict = report.get("decision")
            bound = (report.get("model") == model and report.get("gate_id") == gate and evidence_path.is_file()
                     and digest(evidence) == report.get("inputs_sha256"))
            status = {"PASS": "pass", "FAIL": "fail", "BETWEEN": "unresolved", "UNRESOLVED": "unresolved",
                      "NOT_APPLICABLE": "not applicable"}.get(verdict, "unresolved") if bound else "unresolved"
            failed = evidence.get("failed_conditions", evidence.get("limits_failed", [])) if bound else []
            states[gate] = {"status": status,
                            "failed_conditions": failed or ([report["branch_taken"]] if status == "fail" else []),
                            "branch": report.get("branch_taken") if bound else None,
                            "report_sha256": file_hash(path)}
        considered = [state["status"] for state in states.values() if state["status"] != "not applicable"]
        partial = "pass" in considered and any(state != "pass" for state in considered)
        support = "behavioral results"
        if model in policy["models"] and states["C2.valid_mass"]["status"] == states["C2.coherence"]["status"] == "pass":
            unpowered = states["C7"]["status"] == "fail" and states["C7"]["branch"] == C7_UNRESOLVED
            if (any(states[gate]["status"] != "pass" for gate in ("C3", "C3.confounds"))
                    or states["C7"]["status"] != "pass" and not unpowered):
                support = "behavioral results, mechanistic eligibility pending or blocked"
            elif states["C2.utility_gate"]["branch"] == "ev":
                support = "behavioral results and EV branch subject to its remaining prerequisites"
            elif states["C2.utility_gate"]["branch"] == "utility":
                support = "behavioral fit and utility branch subject to its remaining prerequisites"
            if unpowered:
                support += ". The causal headline is unresolved because C7 failed"
        cue_path = root/f"artifacts/job1/{model}/evaluation/cue-agreement.json"
        if cue_path.is_file():
            cue = read_json(cue_path)
        elif build_cues:
            cue = _cue_from_collections(root, model, gates)
        else:
            cue = {"status": "not run"}
        if cue.get("model", model) != model:
            raise Blocked("Cue table references evidence from another model")
        reports.append({"model": model, "gates": states, "partial": partial, "support": support, "cue_agreement": cue})
    output = root/config["output"]
    result = {"status": "WRITTEN", "models": reports}
    write_json(output/"job1-gate-and-cue-table.json", result)
    lines = ["# Job 1 gate results", "",
             "| Model | Gate | Status | Failed conditions |", "| --- | --- | --- | --- |"]
    for model in reports:
        for gate, item in model["gates"].items():
            lines.append(f"| {model['model']} | {gate} | {item['status']} | {', '.join(item['failed_conditions'])} |")
    lines += ["", "## Evidence available by model", ""]
    for model in reports:
        partial = "Meets only some gates. " if model["partial"] else ""
        lines.append(f"- {model['model']}. {partial}Evidence covers {model['support']}.")
    lines += ["", "## Which cues choices agree with", "",
              "| Model | Option B | Cue | Agree over EV | 95% interval | Disagreements | Validation R² |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for model in reports:
        cue = model["cue_agreement"]
        if not cue.get("by_B_type"):
            lines.append(f"| {model['model']} | | | {cue['status']} | | | |")
            continue
        for b_type, values in cue["by_B_type"].items():
            label = "sure amount" if b_type == "sure" else "gamble"
            fmt = lambda value: f"{value:.3f}" if value is not None else ""
            for name, summary in values["agree_with_cue_over_ev"].items():
                ci = " to ".join(fmt(x) for x in summary["ci95"] or [])
                lines.append(f"| {model['model']} | {label} | {name.replace('_', ' ')} | {fmt(summary['share'])} | "
                             f"{ci} | {summary['count']} | {fmt(values['validation_r2'][name])} |")
            for baseline in ("ev", "ev_plus_chance_of_winning"):
                lines.append(f"| {model['model']} | {label} | {baseline.replace('_', ' ')} | | | | "
                             f"{fmt(values['validation_r2'][baseline])} |")
    flagged = [m["model"] for m in reports if m["cue_agreement"].get("presentation_sensitive")]
    if flagged:
        lines += ["", "Models with the same choice across all four versions on fewer than 10% of items", ""] + [f"- {m}" for m in flagged]
    atomic_bytes(output/"job1-gate-and-cue-table.md", ("\n".join(lines)+"\n").encode())
    return result

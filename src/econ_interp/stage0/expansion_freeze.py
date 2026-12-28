"""Manifest-bound secondary eligibility records for the allowed expansion models."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.branches import cohort
from econ_mechanistic.shared.policy import REQUIRED


ROSTER = "decisions/USER-2026-12-24-model-roster.yaml"


def freeze(root, config):
    root = Path(root).resolve()
    if set(config) != {"model", "model_config", "inputs", "gate_reports", "output"}:
        raise ValueError("Expansion freeze requires explicit model and evidence bindings")
    roster = parse_data(safe_path(root, ROSTER).read_bytes())["instructions"]
    model = config["model"]
    roster_name = model.removeprefix("exploratory-")
    causal = roster["expansion_causal_if_gates_pass"]
    behavior = roster["expansion_behavior_only"]
    if model == roster_name or roster_name not in {*causal, *behavior}:
        raise Blocked("Model is outside the separate approved expansion roster")
    model_path = safe_path(root, config["model_config"])
    if parse_data(model_path.read_bytes())["name"] != model:
        raise Blocked("Expansion configuration binds a different model")
    reports = [GateReport.model_validate(read_json(safe_path(root, name))) for name in config["gate_reports"]]
    report_map = {r.gate_id: r for r in reports}
    if len(report_map) != len(reports) or any(
            r.model != model or r.analysis != "exploratory" or r.timestamp == "fixture" or r.git_commit == "fixture"
            for r in reports):
        raise Blocked("Expansion freeze requires distinct exploratory reports from this model")
    if "C2.valid_mass" not in report_map or report_map["C2.valid_mass"].decision not in {"PASS", "FAIL"}:
        raise Blocked("Expansion model requires a measured label-mass outcome")
    files = {name: file_hash(safe_path(root, name)) for name in
             [ROSTER, "config/scientific-spec.yaml", "config/gates.yaml", config["model_config"],
              *config["inputs"], *config["gate_reports"]]}
    evidence_hashes = set(files.values())
    evidence_hashes |= {digest(read_json(safe_path(root, name))) for name in config["inputs"] if name.endswith(".json")}
    if any(r.inputs_sha256 not in evidence_hashes for r in reports):
        raise Blocked("Expansion gate payload missing from bound inputs")
    if roster_name in behavior:
        outcome = {"status": "BEHAVIOR_ONLY", "reason": "approved_roster"}
    elif report_map["C2.valid_mass"].decision == "FAIL":
        outcome = {"status": "INELIGIBLE", "reason": "valid_mass"}
    else:
        if not REQUIRED["HUMAN-2"] <= report_map.keys():
            raise Blocked("Missing Stage 0 expansion evidence")
        coverage = {"models": [model], "main_primary_candidate": model,
                    "cross_family_replication_candidates": [], "replication_exact_tie_order": []}
        normalized = [r.model_copy(update={"analysis": "primary"}).model_dump() for r in reports]
        outcome = cohort(normalized, {"coverage": coverage}, {})["models"][model]
        confounds = report_map.get("C3.confounds")
        if outcome["status"] == "ELIGIBLE" and (confounds is None or confounds.decision != "PASS"):
            raise Blocked("Eligible expansion model requires confound acceptance")
        methods = parse_data(safe_path(root, "config/scientific-spec.yaml").read_bytes()).get('analysis', {}).get('job2')
        if methods and outcome['status'] == 'ELIGIBLE':
            from econ_interp.shared.guards import decision
            from econ_interp.stage0.cohort_freeze import probe_design_bindings, require_fit_recovery
            decision(root, 'HUMAN-1')
            required_inputs = [methods['authority'], 'decisions/HUMAN-1.json', f'artifacts/job1/{model}/fit-recovery.json']
            if not set(required_inputs) <= files.keys() or methods['pending_study_rules']:
                raise Blocked('Expansion freeze requires recorded Job 2 rules and fit recovery')
            recovery = require_fit_recovery(root, required_inputs[-1], model)
            if recovery['boundary_review']:
                review = recovery['boundary_review']
                files[review['path']] = review['sha256']
            if methods.get('probe_design') == 'frozen_development_targets_v1':
                for path in probe_design_bindings(root, model):
                    files[path] = file_hash(safe_path(root, path))
    value = {"status": "EXPANSION_FROZEN", "analysis": "exploratory", "model": model,
             "eligibility": outcome, "files": files}
    target = (root/config["output"]).resolve()
    if not target.is_relative_to(root/"prereg/expansion"):
        raise Blocked("Expansion handoffs belong under prereg/expansion")
    if target.exists() and read_json(target) != value:
        raise Blocked("Expansion eligibility snapshot changed")
    write_json(target, value)
    return value

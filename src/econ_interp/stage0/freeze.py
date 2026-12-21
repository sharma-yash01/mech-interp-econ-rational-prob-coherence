# Wiring: Assembles Stage 0 artifacts and source/config hashes for HUMAN-2; finalizes only the
# signed preregistration candidate. Called by econ_interp.stage0.runner.
"""Prepare a reviewable preregistration bundle; finalize only a signed hash."""
from pathlib import Path
import subprocess
from econ_interp.shared.config import load, ModelConfig, StimuliConfig, require_step, stage0_requirements
from econ_interp.shared.guards import Blocked, decision, verify_sources, frozen
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, write_json, atomic_bytes
from econ_interp.shared.reports.gate_report import GateReport, unresolved


def safe_path(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise Blocked(f"Missing or out-of-repository freeze input: {name}")
    return path


def committed_source(root):
    paths = ["src", "scripts", "config", "requirements.in", "requirements.lock", "PLAN.md", "AGENTS.md"]
    commit = git_revision(root)
    if commit is None:
        raise Blocked("A real committed source revision is required")
    dirty = subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], cwd=root, capture_output=True)
    untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "--", *paths], cwd=root, text=True)
    if dirty.returncode or untracked.strip():
        raise Blocked("Commit the finalized source/configuration before preparing the freeze")
    return commit


def prepare(root, config):
    require_step("freeze.prepare")
    if config.get('schema_version') == 2:
        from econ_interp.stage0.cohort_freeze import prepare as prepare_cohort
        return prepare_cohort(root, config)
    root = Path(root).resolve()
    verify_sources(root)
    stage0_requirements(root)
    if (root/"prereg/frozen.json").exists():
        raise Blocked("A finalized freeze already exists; it cannot be regenerated")
    required_keys = {"models", "selected_family", "selected_noise", "branch", "def_resolutions",
                     "required_gate_reports", "artifacts", "capture_config", "prereg_text", "model_selections"}
    if set(config) != required_keys:
        raise ValueError("Freeze config must resolve every declared field")
    if set(config["def_resolutions"]) != {f"DEF-{i}" for i in range(1, 25)} or not all(config["def_resolutions"].values()):
        raise Blocked("Resolve every DEF-1 through DEF-24 before HUMAN-2")
    if config["branch"] not in {"utility", "ev", "descriptive_fit"}:
        raise ValueError("Explicit study branch required")
    if config["selected_family"] not in {"crra", "rdu", "ev"} or not config["selected_noise"]:
        raise ValueError("Resolve the scalar family and noise specification")
    if len(config["models"]) != 2:
        raise Blocked("Freeze requires selected primary and replication models")
    models = [load(safe_path(root, p), ModelConfig) for p in config["models"]]
    if models[0].architecture == models[1].architecture:
        raise Blocked("Replication must come from a different model family")
    load(root/"config/stimuli.yaml", StimuliConfig)
    lock = read_json(safe_path(root, "reports/environment_lock.json"))
    if lock["status"] != "RESOLVED" or lock["requirements_sha256"] != file_hash(root/"requirements.lock"):
        raise Blocked("Dependency resolution evidence does not match the lock")
    prereg_text = safe_path(root, config["prereg_text"]).read_text()
    if not prereg_text.strip():
        raise Blocked("Preregistration text is empty")
    reports = {}
    expected_gates = {"C2.valid_mass", "C2.family", "C2.utility_gate", "C2.mixture", "C2.certainty", "C2.coherence", "C3", "C7"}
    for name in config["required_gate_reports"]:
        report = GateReport.model_validate(read_json(safe_path(root, name)))
        key = (report.model, report.gate_id)
        if key in reports:
            raise Blocked("Duplicate model/gate report in review bundle")
        reports[key] = report
        if report.decision in {"BETWEEN", "UNRESOLVED"}:
            raise Blocked(f"Unresolved gate in freeze bundle: {report.gate_id}")
        if report.analysis != "primary":
            raise Blocked("Secondary reports cannot replace primary gates")
        if report.decision == "FAIL" and report.gate_id not in {"C2.utility_gate", "C2.coherence"}:
            raise Blocked(f"Failed prerequisite: {report.gate_id}")
    expected = {(models[0].name, gate) for gate in expected_gates}
    expected |= {(models[1].name, gate) for gate in expected_gates-{"C7"}}
    if not expected <= reports.keys():
        raise Blocked(f"Missing model-specific gate evidence: {expected-reports.keys()}")
    if reports[(models[0].name, "C2.utility_gate")].decision == "FAIL" and config["branch"] == "utility":
        raise Blocked("Failed utility gate cannot freeze a utility branch")
    if reports[(models[0].name, "C2.coherence")].decision == "FAIL" and config["branch"] != "descriptive_fit":
        raise Blocked("Failed coherence requires the descriptive-fit qualification")
    names = set(config["artifacts"]+config["models"]+config["required_gate_reports"])
    names.update([config["capture_config"], "config/gates.yaml", "config/stimuli.yaml", "requirements.lock",
                  "reports/environment_lock.json", "src/econ_interp/shared/config.py", "PLAN.md", "config/source_manifest.json"])
    for pattern in ("config/**/*.yaml", "config/**/*.json", "src/**/*.py", "scripts/*.py"):
        names.update(str(p.relative_to(root)) for p in root.glob(pattern))
    for base in ["artifacts/stimuli"]:
        manifest_path = root/base/"design_manifest.json"
        manifest = read_json(manifest_path)
        names.add(str(manifest_path.relative_to(root)))
        for name, expected in manifest["files"].items():
            local = f"{base}/{name}"
            if file_hash(safe_path(root, local)) != expected:
                raise Blocked("Stimuli changed since construction acceptance")
            names.add(local)
    required_artifact_names = {"fits.parquet", "bootstrap_draws.parquet", "profile.parquet", "power_sim.json", "behavior_report.md", "split_manifest.json", "benchmark.json"}
    if not required_artifact_names <= {Path(n).name for n in names}:
        raise Blocked(f"Missing Stage 0 artifacts: {required_artifact_names-{Path(n).name for n in names}}")
    budget_paths = [name for name in names if Path(name).name == "benchmark.json"]
    if len(budget_paths) != 1:
        raise Blocked("Declare exactly one benchmark/budget summary")
    budget = read_json(safe_path(root, budget_paths[0]))
    execution_amendment = root/'decisions/USER-2026-12-09-modular-recovery.yaml'
    if execution_amendment.exists():
        from econ_interp.shared.config_data import parse_data
        amendment = parse_data(execution_amendment.read_bytes())
        if amendment.get('instructions', {}).get('HUMAN_1') != 'timing_and_technical_feasibility_only_no_financial_gate_or_automatic_budget_cuts':
            raise Blocked('Unrecognized technical benchmark authority')
        if budget.get('status') != 'TIMING_RECORDED' or budget.get('scope_reduced') is not False:
            raise Blocked('Current freeze requires native technical projection without scope cuts')
        names.add(str(execution_amendment.relative_to(root)))
    elif budget.get("status") != "PASS":
        approval = decision(root, "HUMAN-1")
        if approval.get("budget_sha256") != file_hash(root/budget_paths[0]):
            raise Blocked("HUMAN-1 must resolve the exact timing/budget report")
        names.add("decisions/HUMAN-1.yaml")
    commit = committed_source(root)
    atomic_bytes(root/"prereg/PREREG.md", prereg_text.encode())
    names.add("prereg/PREREG.md")
    manifest = {"schema_version": 1, "git_commit": commit,
                "files": {n: file_hash(safe_path(root, n)) for n in sorted(names)},
                "selections": {k: config[k] for k in ("models", "selected_family", "selected_noise", "branch", "def_resolutions", "model_selections")}}
    write_json(root/"prereg/frozen_candidate.json", manifest)
    fingerprint = file_hash(root/"prereg/frozen_candidate.json")
    unresolved(root, "HUMAN-2", "Review prereg/PREREG.md and sign frozen_sha256 for this candidate; no study capture is authorized", fingerprint)
    return {"status": "AWAITING_HUMAN-2", "frozen_sha256": fingerprint, "files": len(names)}


def finalize(root):
    require_step("freeze.finalize")
    root = Path(root).resolve()
    candidate_path = root/'prereg/frozen_candidate.json'
    if candidate_path.exists() and read_json(candidate_path).get('schema_version') == 2:
        from econ_interp.stage0.cohort_freeze import finalize as finalize_cohort
        from econ_interp.shared.reports.review import current_run
        context = current_run()
        if context is None:
            raise Blocked('Cohort finalization requires a run-local HUMAN-2 review context')
        return finalize_cohort(root, run_directory=context['directory'], run_id=context['run_id'])
    approval = decision(root, "HUMAN-2")
    candidate = root/"prereg/frozen_candidate.json"
    if approval.get("frozen_sha256") != file_hash(candidate):
        raise Blocked("HUMAN-2 must sign the exact final candidate hash")
    # Recheck the external proposal against the source-manifest hash reviewed
    # with this candidate; it is no longer a package-local freeze artifact.
    verify_sources(root)
    manifest = read_json(candidate)
    if committed_source(root) != manifest["git_commit"]:
        raise Blocked("Source revision changed after review")
    for name, expected in manifest["files"].items():
        if file_hash(safe_path(root, name)) != expected:
            raise Blocked(f"Review input changed: {name}")
    target = root/"prereg/frozen.json"
    if target.exists() and file_hash(target) != file_hash(candidate):
        raise Blocked("Refusing to replace an existing freeze")
    atomic_bytes(target, candidate.read_bytes())
    frozen(root)
    tag = subprocess.run(["git", "rev-parse", "--verify", "refs/tags/prereg-frozen"], cwd=root, capture_output=True, text=True)
    if tag.returncode == 0 and tag.stdout.strip() != manifest["git_commit"]:
        raise Blocked("Existing prereg-frozen tag points to another source revision")
    if tag.returncode != 0:
        subprocess.run(["git", "tag", "prereg-frozen", manifest["git_commit"]], cwd=root, check=True)
    return {"status": "FROZEN", "sha256": file_hash(target), "git_commit": manifest["git_commit"]}

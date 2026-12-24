"""Publish a reproducible snapshot of the configured Stage 0 outputs."""
from pathlib import Path

from econ_interp.shared.config import ModelConfig, load, require_step
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes, file_hash, git_revision, read_json, source_hash, write_json


def safe_path(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise Blocked(f"Missing or out-of-repository freeze input: {name}")
    return path


def tracking_files(root, names):
    """Include available tracking files without requiring their existence or verdicts."""
    results = set()
    for name in names:
        if name is None:
            continue
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise Blocked(f"Tracking file escapes the package: {name}")
        if path.is_file():
            results.add(str(path.relative_to(root)))
    return results


def write_candidate(root, *, version, names, selections, prereg_text=None, **metadata):
    source_paths = {str(p.relative_to(root)) for pattern in
                    ("config/**/*.yaml", "config/**/*.json", "src/**/*.py", "scripts/*.py")
                    for p in root.glob(pattern)}
    files = {name: file_hash(safe_path(root, name)) for name in sorted(names | source_paths)}
    if prereg_text in files:
        document = safe_path(root, prereg_text).read_bytes()
        target = root/"prereg/PREREG.md"
        if target.is_file() and target.read_bytes() != document:
            raise Blocked("Archive the previous preregistration before writing a different snapshot")
        atomic_bytes(target, document)
        files["prereg/PREREG.md"] = file_hash(target)
    value = {"schema_version": version, "git_commit": git_revision(root), "source_sha256": source_hash(),
             "files": files, "selections": selections, **metadata}
    candidate = root/"prereg/frozen_candidate.json"
    write_json(candidate, value)
    return {"status": "CANDIDATE", "human_label": "HUMAN-2",
            "sha256": file_hash(candidate), **selections}


def prepare(root, config):
    require_step("freeze.prepare")
    if config.get("schema_version") == 2:
        from econ_interp.stage0.cohort_freeze import prepare as prepare_cohort
        return prepare_cohort(root, config)
    root = Path(root).resolve()
    required = {"models", "selected_family", "selected_noise", "branch", "def_resolutions",
                "artifacts", "capture_config", "model_selections"}
    optional = {"required_gate_reports", "prereg_text"}
    if not required <= config.keys() or set(config) - required - optional:
        raise ValueError("Freeze needs resolved models, settings, and artifacts")
    if config["branch"] not in {"utility", "ev", "descriptive_fit"}:
        raise ValueError("Explicit study branch required")
    if config["selected_family"] not in {"crra", "rdu", "ev"} or not config["selected_noise"]:
        raise ValueError("Resolve the scalar family and noise specification")
    models = [load(safe_path(root, p), ModelConfig) for p in config["models"]]
    if len(models) != 2 or models[0].architecture == models[1].architecture:
        raise Blocked("Freeze needs a primary and cross-family replication model")
    names = set(config["artifacts"] + config["models"] + [config["capture_config"]])
    names |= tracking_files(root, [config.get("prereg_text"), *config.get("required_gate_reports", ())])
    selections = {k: config[k] for k in ("models", "selected_family", "selected_noise", "branch",
                                         "def_resolutions", "model_selections")}
    return write_candidate(root, version=1, names=names, selections=selections,
                           prereg_text=config.get("prereg_text"))


def finalize(root):
    require_step("freeze.finalize")
    root = Path(root).resolve()
    candidate = safe_path(root, "prereg/frozen_candidate.json")
    manifest = read_json(candidate)
    if manifest.get("schema_version") not in {1, 2} or not manifest.get("files") or not manifest.get("selections"):
        raise Blocked("Invalid freeze candidate")
    if manifest.get("source_sha256", source_hash()) != source_hash():
        raise Blocked("Candidate source changed")
    for name, expected in manifest["files"].items():
        if file_hash(safe_path(root, name)) != expected:
            raise Blocked(f"Candidate input changed: {name}")
    target = root/"prereg/frozen.json"
    if target.exists() and target.read_bytes() != candidate.read_bytes():
        raise Blocked("Archive the existing snapshot before finalizing another")
    atomic_bytes(target, candidate.read_bytes())
    return {"status": "FROZEN", "sha256": file_hash(target)}

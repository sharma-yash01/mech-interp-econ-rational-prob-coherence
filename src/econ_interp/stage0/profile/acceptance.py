"""Shared manifest-verified Stage 0 synthetic acceptance entry point."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, no_go
from econ_interp.shared.io import file_hash, read_json, write_json
from econ_interp.shared.reports.review import current_run
from econ_interp.shared.response_protocol import GRID_PROTOCOL, authorize_grid, prompt_variants
from econ_interp.stage0.profile.adapter import Scorer
from econ_interp.stage0.profile.synthetic import option_a_evidence
from econ_interp.stage0.profile.vendor import verify


def contained(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root):
        raise Blocked("Manifest path escapes its root")
    return path


def load_design(root, name, *, fixture):
    manifest_path = contained(root, name)
    design = read_json(manifest_path)
    if design.get("purpose") != ("fixture" if fixture else "study"):
        raise Blocked("This action requires a manifest matching its fixture or study scope")
    entries = design["files"]
    if not design["prompt_files"] or not set(design["prompt_files"]) <= entries.keys():
        raise Blocked("Manifest is missing hashed prompt files")
    verified = {}
    for name, sha in entries.items():
        path = contained(manifest_path.parent, name)
        if not path.is_file() or file_hash(path) != sha:
            raise Blocked("Design integrity check failed for "+name)
        verified[name] = path
    return manifest_path, design, verified


def run(root, config, gates):
    from econ_interp.stage0.runner import emit, exact, stop

    root = Path(root).resolve()
    exact(config, "rows policy bindings design_manifest output")
    context = current_run()
    fixture = bool(context and context["fixture"])
    output = contained(root, config["output"])
    if fixture:
        if not output.is_relative_to(root/"reports/fixtures") or not output.is_relative_to(context["directory"]):
            raise Blocked("Fixture acceptance requires a separate report directory")
    else:
        no_go(root)
        if output.is_relative_to(root/"reports/fixtures") or (context and not output.is_relative_to(context["directory"])):
            raise Blocked("Formal acceptance output must belong to the declared study run")
    manifest, design, verified = load_design(root, config["design_manifest"], fixture=fixture)
    design_hash = file_hash(manifest)
    if not fixture:
        authorize_grid(root, design_hash)
        accepted = verified.get("construction_acceptance.json")
        if accepted is None or read_json(accepted).get("status") != "PASS":
            raise Blocked("Formal profile acceptance needs an accepted study design")
        if config["policy"] != "config/scientific-spec.yaml" or config["bindings"] != "config/analysis/profile-bindings.json":
            raise Blocked("Formal profile acceptance must use the adopted policy and bindings")
    paths = config["rows"] if isinstance(config["rows"], list) else [config["rows"]]
    paths = [contained(root, name) for name in paths]
    if len(paths) != len(set(paths)) or set(paths) != {verified[name] for name in design["prompt_files"]}:
        raise Blocked("Synthetic rows must cover the exact hash-verified prompt files")
    rows = []
    for path in paths:
        for source in read_json(path):
            if fixture and source["split"] != "fixture":
                raise Blocked("Fixture acceptance requires fixture-only rows")
            if source["formal"]["kind"] not in {"afriat", "seu", "belief"}:
                continue
            if not fixture and source["split"] != "profile":
                raise Blocked("Synthetic profile inputs include an ineligible split")
            variants = prompt_variants({**source, "split": "profile"}, GRID_PROTOCOL)
            rows.extend({**row, "split": "fixture"} if fixture else row for row in variants)
    if not rows:
        raise Blocked("No eligible synthetic profile instruments")
    policy = parse_data(contained(root, config["policy"]).read_bytes())
    scorer = Scorer(root, read_json(contained(root, config["bindings"])))
    result = option_a_evidence(rows, policy, gates, scorer, design_sha256=design_hash,
                               scorer_sha256=verify(root)["sha256"], fixture=fixture)
    result["status"] = "FIXTURE_COMPLETE" if fixture else "INSTRUMENTS_EVALUATED"
    result["scientific_gate_evidence"] = not fixture
    write_json(output, result)
    for family, evidence in result["families"].items():
        passed = evidence["decision"] == "PASS"
        branch = "fixture_validation" if fixture else "synthetic_acceptance" if passed else "instrument_blocked"
        emit(root, f"profile.power.{family}", None, evidence["decision"], branch, evidence,
             gates["profile"]["option_a"], step=2)
    if not fixture and result["families"]["afriat"]["decision"] != "PASS":
        stop(root, "profile.power.afriat", "Afriat synthetic acceptance failed before coherence")
    return result

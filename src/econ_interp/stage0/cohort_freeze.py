"""Snapshot a six-model cohort and any measured eligibility supplied by its evaluator."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.stage0.freeze import safe_path, tracking_files, write_candidate
from econ_mechanistic.shared.branches import cohort


PRIMARY_FAILURE_AUTHORITY = "decisions/USER-2026-12-24-primary-model-failure.yaml"
ARTIFACTS = {'fits', 'bootstrap_draws', 'pairs', 'split_manifest', 'clusters',
             'profile', 'power', 'behavior_report', 'capture_inventory', 'model_selection'}


def prepare(root, config, *, outcomes=None):
    root = Path(root).resolve()
    required = {'schema_version', 'models', 'inputs', 'def_resolutions'}
    optional = {'run_snapshot', 'gate_reports', 'validation_losses', 'human1',
                'environment_lock', 'prereg_text'}
    if config.get('schema_version') != 2 or not required <= config.keys() or set(config) - required - optional:
        raise ValueError('Cohort snapshot needs the configured models and their input artifacts')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    if set(config['models']) != set(policy['coverage']['models']):
        raise Blocked('Freeze must account for all roster models')
    snapshot_sha = None
    names = set(config['inputs'])
    tracking = [config.get(key) for key in ('human1', 'environment_lock', 'prereg_text')]
    names |= tracking_files(root, [*tracking, *config.get('gate_reports', ())])
    if config.get('run_snapshot'):
        snapshot = read_json(safe_path(root, config['run_snapshot']))
        snapshot_sha = snapshot['snapshot_sha256']
        if digest(snapshot['payload']) != snapshot_sha:
            raise Blocked('Run snapshot hash mismatch')
        names.add(config['run_snapshot'])

    if outcomes is None:
        selection = {'decision': 'UNRESOLVED', 'reason': 'No measured eligibility supplied to snapshot'}
    else:
        loss_path = config.get('validation_losses')
        if not loss_path:
            raise Blocked('Measured eligibility selection needs model validation losses')
        names.add(loss_path)
        selection = cohort(outcomes, policy, read_json(safe_path(root, loss_path)))
    transition = None
    if outcomes is not None:
        authority = parse_data(safe_path(root, PRIMARY_FAILURE_AUTHORITY).read_bytes())
        if authority.get("instructions", {}).get("primary_failure") != "Y1_fails_and_no_other_model_replaces_it":
            raise Blocked("Missing recorded primary-model failure authority")
        names.add(PRIMARY_FAILURE_AUTHORITY)
        names |= tracking_files(root, [
            "decisions/USER-2026-12-24-label-counterbalancing.yaml",
            "decisions/USER-2026-12-24-model-roster.yaml",
            "decisions/USER-2026-12-24-v2.6-implementation.yaml",
        ])
        if config.get("human1"):
            transition = {
                "inputs": sorted(set(config["inputs"]) | {config["validation_losses"], PRIMARY_FAILURE_AUTHORITY}),
                "gate_reports": sorted(config.get("gate_reports", [])),
                "predecessor": config["human1"], "validation_losses": config["validation_losses"],
            }
        if transition:
            names |= set(transition["inputs"]) | set(transition["gate_reports"]) | {transition["predecessor"]}
    model_selections = {}
    for model, entry in config['models'].items():
        if set(entry) != {'model_config', 'artifacts'}:
            raise ValueError('Per-model snapshot entry requires model config and artifacts')
        model_config = parse_data(safe_path(root, entry['model_config']).read_bytes())
        if model_config['name'] != model:
            raise Blocked('Model configuration identity mismatch')
        names.add(entry['model_config'])
        artifacts = entry['artifacts']
        for kind, name in artifacts.items():
            if kind in {'behavior_report', 'power'}:
                names |= tracking_files(root, [name])
            else:
                names.add(name)
        if 'model_selection' in artifacts:
            selected = read_json(safe_path(root, artifacts['model_selection']))
            if selected['model'] != model or (snapshot_sha and selected.get('snapshot_sha256') != snapshot_sha):
                raise Blocked('Model selection identity mismatch')
            model_selections[model] = selected

    selections = {'eligibility': selection, 'models': model_selections,
                  'def_resolutions': config['def_resolutions']}
    return write_candidate(root, version=2, names=names, selections=selections,
                           prereg_text=config.get('prereg_text'), snapshot_sha256=snapshot_sha,
                           **({"transition": transition} if transition else {}))


def prepare_cli(root, config):
    reports = config.get("gate_reports")
    losses = config.get("validation_losses")
    if not reports and not losses:
        return prepare(root, config)
    if not reports or not losses or not config.get("human1"):
        raise Blocked("Measured cohort freeze requires gate reports, validation losses and HUMAN-1")
    outcomes = [read_json(safe_path(root, name)) for name in reports]
    return prepare(root, config, outcomes=[report for report in outcomes if report["model"] is not None])


def finalize(root, *, run_directory=None, run_id=None):
    from econ_interp.stage0.freeze import finalize as publish_snapshot
    from econ_interp.shared.reports.gate_report import GateReport
    from econ_mechanistic.shared.policy import _validate_branches, produce_transition, validate_transition

    root = Path(root).resolve()
    manifest = read_json(safe_path(root, "prereg/frozen_candidate.json"))
    binding = manifest.get("transition")
    if binding is None:
        return publish_snapshot(root)
    policy = parse_data(safe_path(root, "config/scientific-spec.yaml").read_bytes())
    reports = [GateReport.model_validate(read_json(safe_path(root, name))) for name in binding["gate_reports"]]
    evaluation = manifest["selections"]["eligibility"]
    predecessor = read_json(safe_path(root, binding["predecessor"]))
    validate_transition(root, predecessor, gate="HUMAN-1", model=None)
    record = {
        "inputs": {name: file_hash(safe_path(root, name)) for name in binding["inputs"]},
        "validation_losses": binding["validation_losses"], "evaluation": evaluation,
        "decision": evaluation["decision"],
    }
    _validate_branches(root, record, reports, policy, "HUMAN-2", None, freeze_manifest=manifest)
    result = publish_snapshot(root)
    return {**result, **produce_transition(
        root, gate="HUMAN-2", model=None, inputs=binding["inputs"], outputs=["prereg/frozen.json"],
        gate_reports=binding["gate_reports"], evaluation=evaluation,
        run_directory=run_directory or root/"reports/analytical-runs/cohort-freeze",
        run_id=run_id or "cohort-freeze-"+result["sha256"][:16],
        predecessor=binding["predecessor"], validation_losses=binding["validation_losses"],
        snapshot_sha256=manifest.get("snapshot_sha256"),
    )}

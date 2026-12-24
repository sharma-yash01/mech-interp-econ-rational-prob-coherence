"""Snapshot a six-model cohort and any measured eligibility supplied by its evaluator."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json
from econ_interp.stage0.freeze import safe_path, tracking_files, write_candidate
from econ_mechanistic.shared.branches import cohort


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
                           prereg_text=config.get('prereg_text'), snapshot_sha256=snapshot_sha)


def finalize(root, *, run_directory=None, run_id=None):
    from econ_interp.stage0.freeze import finalize as publish_snapshot

    return publish_snapshot(root)

"""Immutable component input binding and real Stage 0 CPU task handlers."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json
from econ_interp.shared.reports.review import _publish, review_run
from econ_interp.stage0.components import OPERATIONS, execute, dispatch


INPUT_FIELDS = {
    'behavior.build-cluster-manifest': ['stimuli', 'split_manifest', 'dependency_links'],
    'behavior.pilot-fit': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores', 'split_manifest', 'cluster_manifest', 'specs'],
    'behavior.train-fit': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores', 'split_manifest', 'cluster_manifest',
                           'pilot_output', 'certainty_report', 'certainty_evidence'],
    'behavior.evaluate': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores', 'split_manifest', 'cluster_manifest',
                          'trained_output', 'dissociation_rows', 'certainty_pairs', 'certainty_report', 'certainty_evidence',
                          'study_pairs'],
    'behavior.valid-mass': ['stimuli', 'scores', 'split_manifest'],
    'behavior.certainty': ['pairs'],
    'behavior.mixture': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores', 'split_manifest', 'cluster_manifest', 'evaluation_scores', 'swapped_evaluation_scores', 'utility_fit', 'feature_spec'],
    'profile.evaluate': ['stimuli', 'scores', 'bindings', 'power_results'],
    'freeze.power': ['pilot_pairs', 'uncertainty_shifts', 'cluster_layout', 'repair_record'],
    'pairs.split': ['problems'],
    'pairs.certainty-design': ['stimuli', 'stimuli_config', 'pilot_output'],
    'pairs.swap-design': ['stimuli', 'stimuli_config', 'pilot_output'],
    'pairs.inputs': ['stimuli', 'swapped_stimuli', 'stimuli_config', 'split_manifest', 'model_config', 'pilot_output', 'close_call_repair'],
    'pairs.close-call-repair': ['stimuli', 'swapped_stimuli', 'scores', 'swapped_scores', 'split_manifest',
                                'cluster_manifest', 'stimuli_config', 'pilot_output', 'certainty_report', 'certainty_evidence'],
    'pairs.evaluation-inputs': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores',
                                'split_manifest', 'cluster_manifest', 'pairs', 'certainty_stimuli', 'certainty_scores'],
    'pairs.power-inputs': ['stimuli', 'scores', 'swapped_stimuli', 'swapped_scores',
                           'split_manifest', 'cluster_manifest', 'pilot_output', 'pilot_swap_stimuli', 'pilot_swap_scores',
                           'study_pairs', 'certainty_summary', 'study_clusters'],
    'pairs.build': ['recipients', 'donors', 'pilot_fit', 'bootstrap_draws', 'repair_record', 'constructed_donors', 'pair_input_manifest'],
    'pairs.certainty-build': ['recipients', 'risky_b_pool', 'pilot_fit'],
    'pairs.confounds': ['rows', 'ev_rows', 'inputs_manifest', 'utility_report', 'utility_evidence'],
    'profile.synthetic': ['rows', 'policy', 'bindings', 'design_manifest'],
}


OPTIONAL_INPUTS = {'split_manifest', 'repair_record', 'constructed_donors', 'power_results',
                   'certainty_stimuli', 'certainty_scores', 'ev_rows', 'inputs_manifest', 'utility_report', 'utility_evidence',
                   'close_call_repair', 'pair_input_manifest', 'study_clusters', 'certainty_report', 'certainty_evidence', 'study_pairs'}


def _path(root, name):
    if not isinstance(name, str):
        raise ValueError('Task path must be a string')
    path = (root/name).resolve()
    if not path.is_relative_to(root) or Path(name).is_absolute():
        raise Blocked('Task input/output escapes package')
    return path


def _snapshot(path):
    value = read_json(path)
    if digest(value['payload']) != value['snapshot_sha256']:
        raise Blocked('Task snapshot hash mismatch')
    return value


def bind(root, snapshot_path, operation, config, *, run_directory, fixture=False):
    root = Path(root).resolve(); directory = Path(run_directory).resolve()
    if operation not in OPERATIONS or not directory.is_relative_to(root):
        raise ValueError('Registered operation and package-local run directory required')
    snapshot_path = Path(snapshot_path).resolve()
    if not snapshot_path.is_relative_to(root):
        raise Blocked('Snapshot must deploy with the run')
    snapshot = _snapshot(snapshot_path)
    if fixture and snapshot['payload'].get('fixture') is not True:
        raise Blocked('Fixture dispatch requires an explicitly synthetic snapshot')
    if not fixture and snapshot['payload'].get('fixture'):
        raise Blocked('A fixture snapshot cannot execute study components')
    if not fixture and snapshot['payload'].get('unresolved'):
        raise Blocked('Unresolved configuration cannot bind a production task')
    configuration = snapshot['payload']['configuration']
    policy = configuration['common']['scientific_policy']
    gates = configuration['common']['gates']
    if not fixture:
        if operation == 'behavior.mixture' and config.get('feature_spec') != 'config/scientific-spec.yaml':
            raise Blocked('New study tasks require the recorded feature mixture')
        if operation == 'pairs.build' and (config.get('iso_metric') != 'union_outcome_utility_range' or config.get('iso_tolerance') != gates['cell2_filter']['iso_utility_range_tolerance']):
            raise Blocked('New study pairs require recorded normalized matching')
        if operation == 'behavior.pilot-fit' and read_json(_path(root, config['specs'])) != configuration['inference']['fit_specs']:
            raise Blocked('Fit specification differs from sealed settings')
        if operation == 'behavior.evaluate' and (config.get('calibration_bins') != policy['behavior']['calibration_bins'] or config.get('hit_tie_policy') != policy['behavior']['hit_tie_policy']):
            raise Blocked('Behavioral evaluation differs from recorded settings')
    output = _path(root, config['output'])
    if not output.is_relative_to(directory):
        raise Blocked('Task output must be within its run directory')
    inputs = {}
    for key in INPUT_FIELDS[operation]:
        values = config.get(key)
        if values is None and key in OPTIONAL_INPUTS:
            continue
        for name in values if isinstance(values, list) else [values]:
            path = _path(root, name)
            if not path.exists():
                raise Blocked('Missing component input: '+str(name))
            files = sorted(path.rglob('*')) if path.is_dir() else [path]
            if output == path or (path.is_dir() and output.is_relative_to(path)):
                raise Blocked('Task output cannot be nested in an input directory')
            for item in files:
                if item.is_symlink():
                    raise Blocked('Task inputs cannot contain symlinks')
                if item.is_file():
                    if item == output or output.is_relative_to(item) or path == output:
                        raise Blocked('Task input/output overlap')
                    inputs[str(item.relative_to(root))] = file_hash(item)
    payload = {'schema_version': 1, 'kind': 'stage0_component_task', 'fixture': fixture,
               'operation': operation, 'model': config.get('model'), 'config': config,
               'snapshot_path': str(snapshot_path.relative_to(root)), 'snapshot_sha256': snapshot['snapshot_sha256'],
               'inputs': inputs, 'run_directory': str(directory.relative_to(root))}
    return {'task_sha256': digest(payload), 'payload': payload}


def run(root, record):
    root = Path(root).resolve()
    payload = record['payload']
    if digest(payload) != record['task_sha256'] or payload.get('kind') != 'stage0_component_task':
        raise Blocked('Component task identity mismatch')
    snapshot = _snapshot(_path(root, payload['snapshot_path']))
    if snapshot['snapshot_sha256'] != payload['snapshot_sha256']:
        raise Blocked('Component snapshot changed')
    rebound = bind(root, root/payload['snapshot_path'], payload['operation'], payload['config'],
                   run_directory=root/payload['run_directory'], fixture=payload['fixture'])
    if rebound != record:
        raise Blocked('Component input or configuration changed')
    if not payload['fixture']:
        from econ_interp.shared.run_snapshot import resolve_configuration
        current = resolve_configuration(root)
        if snapshot['payload']['code_sha256'] != current['code_sha256'] or snapshot['payload']['configuration'] != current['configuration']:
            raise Blocked('Source or configuration differs from sealed task')
    directory = root/payload['run_directory']
    receipt = directory/'tasks'/(record['task_sha256']+'.receipt.json')
    if receipt.exists():
        prior = read_json(receipt)
        if prior.get('task_sha256') != record['task_sha256'] or prior.get('snapshot_sha256') != payload['snapshot_sha256']:
            raise Blocked('Component receipt identity changed')
        for name, sha in prior['outputs'].items():
            if file_hash(_path(root, name)) != sha:
                raise Blocked('Completed component output changed')
        return prior
    _publish(directory/'tasks'/(record['task_sha256']+'.json'), canonical(record)+b'\n')
    before = {p for p in directory.rglob('*') if p.is_file()}
    with review_run(directory, run_id=snapshot['payload']['run_id'], snapshot_sha256=payload['snapshot_sha256'], fixture=payload['fixture']):
        if payload['fixture']:
            result = dispatch(payload['operation'], root, payload['config'], snapshot['payload']['configuration']['common']['gates'])
        else:
            result = execute(payload['operation'], root, payload['config'])
    output = _path(root, payload['config']['output'])
    produced = {p for p in directory.rglob('*') if p.is_file()} - before
    produced.update(p for p in (output.rglob('*') if output.is_dir() else [output]) if p.is_file())
    if not produced:
        raise Blocked('Component did not produce its declared outputs')
    result_record = {'task_sha256': record['task_sha256'], 'snapshot_sha256': payload['snapshot_sha256'],
                     'fixture': payload['fixture'], 'result': result,
                     'outputs': {str(p.relative_to(root)): file_hash(p) for p in sorted(produced)}}
    _publish(receipt, canonical(result_record)+b'\n')
    return result_record

"""Explicit CPU operation registry shared by scripts and workflow adapters."""
from pathlib import Path

from econ_interp.shared.config import require_step, validate_gates
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import digest


OPERATIONS = {
    'behavior.build-cluster-manifest': 'build_cluster_manifest',
    'behavior.pilot-fit': 'pilot_fit', 'behavior.train-fit': 'train_fit',
    'behavior.evaluate': 'evaluate', 'behavior.valid-mass': 'valid_mass',
    'behavior.certainty': 'certainty', 'behavior.mixture': 'mixture',
    'profile.evaluate': 'profiles', 'freeze.power': 'power',
    'pairs.split': 'split', 'pairs.build': 'build', 'pairs.certainty-build': 'certainty-build',
    'pairs.confounds': 'confounds', 'pairs.inputs': 'inputs',
    'pairs.close-call-repair': 'close-call-repair',
    'pairs.evaluation-inputs': 'evaluation-inputs', 'pairs.certainty-design': 'certainty-design', 'pairs.swap-design': 'swap-design', 'pairs.power-inputs': 'power-inputs', 'profile.synthetic': 'synthetic',
}


def dispatch(operation, root, config, gates):
    """No dynamic imports or executable configuration; callers enforce entry guards."""
    from econ_interp.shared.reports.review import current_run, review_run
    if current_run() is None:
        destination = Path(root)/config.get('output', 'reports/component-runs')
        if destination.suffix in {'.json', '.parquet', '.yaml'}:
            destination = destination.parent
        with review_run(destination, run_id=operation+'-'+digest(config)[:16]):
            return dispatch(operation, root, config, gates)
    from econ_interp.stage0 import runner
    if operation not in OPERATIONS:
        raise ValueError('Unknown component: ' + operation)
    stage, action = operation.split('.')
    if operation == 'profile.synthetic':
        from econ_interp.stage0.profile.acceptance import run
        return run(root, config, gates)
    if operation == 'behavior.build-cluster-manifest':
        from econ_interp.stage0.behavior.clusters import build
        return build(root, config, gates)
    if stage == 'pairs':
        return runner.pairs(root, config, gates, action)
    return getattr(runner, OPERATIONS[operation])(root, config, gates)


def execute(operation, root, config):
    from econ_interp.shared.guards import execution_scope
    with execution_scope(operation, config.get('model')):
        return _execute(operation, root, config)


def _execute(operation, root, config):
    root = Path(root).resolve()
    if operation not in OPERATIONS:
        raise ValueError('Unknown component')
    require_step('profile.evaluate' if operation == 'profile.synthetic' else operation)
    gates = parse_data((root / 'config/gates.yaml').read_bytes())
    validate_gates(gates, root / 'config/gates.schema.json')
    return dispatch(operation, root, config, gates)

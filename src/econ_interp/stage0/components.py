"""Explicit CPU operation registry shared by scripts and workflow adapters."""
from pathlib import Path

from econ_interp.shared.config import require_step, stage0_requirements, validate_gates
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import frozen, no_go, verify_sources
from econ_interp.shared.io import read_json, write_json, file_hash, digest


OPERATIONS = {
    'behavior.pilot-fit': 'pilot_fit', 'behavior.train-fit': 'train_fit',
    'behavior.evaluate': 'evaluate', 'behavior.valid-mass': 'valid_mass',
    'behavior.certainty': 'certainty', 'behavior.mixture': 'mixture',
    'profile.evaluate': 'profiles', 'freeze.power': 'power',
    'pairs.split': 'split', 'pairs.build': 'build', 'pairs.certainty-build': 'certainty-build',
    'pairs.confounds': 'confounds', 'profile.synthetic': 'synthetic',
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
        from econ_interp.stage0.profile.synthetic import generate
        from econ_interp.stage0.profile.adapter import Scorer
        from econ_interp.stage0.profile.vendor import verify
        expected = {'rows', 'policy', 'bindings', 'design_manifest', 'output'}
        if set(config) != expected:
            raise ValueError('Synthetic config must bind rows, policy, bindings, design_manifest and output')
        policy = parse_data((root / config['policy']).read_bytes())
        result = generate(read_json(root / config['rows']), policy, gates,
                          Scorer(root, read_json(root / config['bindings'])),
                          design_sha256=file_hash(root / config['design_manifest']),
                          scorer_sha256=verify(root)['sha256'])
        write_json(root / config['output'], result)
        from econ_interp.stage0.profile.power import check
        checked = check(result, gates, equality_tolerance=policy['synthetic_agents']['equality_tolerance'])
        runner.emit(root, 'profile.power', None, checked['decision'],
                    'synthetic_acceptance' if checked['decision'] == 'PASS' else 'redesign_before_use',
                    checked, gates['profile'], step=2)
        if checked['decision'] != 'PASS':
            runner.stop(root, 'profile.power', 'Design-specific synthetic acceptance failed')
        return result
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
    verify_sources(root); frozen(root); no_go(root); stage0_requirements(root)
    gates = parse_data((root / 'config/gates.yaml').read_bytes())
    validate_gates(gates, root / 'config/gates.schema.json')
    return dispatch(operation, root, config, gates)

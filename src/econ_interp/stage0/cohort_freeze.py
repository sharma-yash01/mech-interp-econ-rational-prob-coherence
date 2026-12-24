"""Six-model freeze assembly; publication remains blocked on real prerequisites."""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, frozen, no_go, verify_sources
from econ_interp.shared.io import read_json, file_hash, digest, canonical
from econ_interp.shared.reports.review import _publish
from econ_interp.stage0.freeze import safe_path, committed_source
from econ_mechanistic.shared.branches import cohort
from econ_mechanistic.shared.policy import validate_transition, produce_transition


ARTIFACTS = {'fits', 'bootstrap_draws', 'pairs', 'split_manifest', 'clusters',
             'profile', 'power', 'behavior_report', 'capture_inventory', 'model_selection'}


def prepare(root, config):
    root = Path(root).resolve()
    no_go(root); verify_sources(root)
    if frozen(root):
        raise Blocked('A finalized freeze cannot be regenerated')
    required = {'schema_version', 'run_snapshot', 'models', 'gate_reports', 'inputs',
                'validation_losses', 'human1', 'environment_lock', 'prereg_text', 'def_resolutions'}
    if set(config) != required or config['schema_version'] != 2:
        raise ValueError('Complete schema-version-2 cohort freeze configuration required')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    if set(config['models']) != set(policy['coverage']['models']):
        raise Blocked('Freeze must account for all six roster models')
    if set(config['def_resolutions']) != {f'DEF-{i}' for i in range(1, 25)} or not all(config['def_resolutions'].values()):
        raise Blocked('Resolve every DEF before freezing')
    snapshot = read_json(safe_path(root, config['run_snapshot']))
    if digest(snapshot['payload']) != snapshot['snapshot_sha256'] or snapshot['payload'].get('unresolved'):
        raise Blocked('Unresolved or corrupt run snapshot')
    if snapshot['payload']['configuration']['common']['scientific_policy'] != policy:
        raise Blocked('Freeze policy differs from sealed run settings')
    from econ_interp.shared.run_snapshot import resolve_configuration
    if snapshot['payload']['code_sha256'] != resolve_configuration(root)['code_sha256']:
        raise Blocked('Freeze source differs from run snapshot')
    human1 = read_json(safe_path(root, config['human1']))
    validate_transition(root, human1, gate='HUMAN-1', model=None)
    reports = [read_json(safe_path(root, p)) for p in config['gate_reports']]
    from econ_interp.stage0.profile.power import require_afriat
    require_afriat(reports, policy, [read_json(safe_path(root, p)) for p in config['inputs'] if p.endswith('.json')],
                   snapshot['payload']['configuration']['common']['gates'])
    losses = read_json(safe_path(root, config['validation_losses']))
    selection = cohort([r for r in reports if r['model'] is not None], policy, losses)
    lock = read_json(safe_path(root, config['environment_lock']))
    run_template = snapshot['payload']['configuration'].get('inference', {}).get('run_template', {})
    dependency_lock = run_template.get('dependency_lock_path', 'requirements.lock')
    if lock.get('status') != 'RESOLVED' or lock.get('requirements_sha256') != file_hash(safe_path(root, dependency_lock)):
        raise Blocked('Resolved environment evidence must match the sealed dependency lock')
    names = set(config['inputs'] + config['gate_reports'])
    names.update(config[k] for k in ('run_snapshot', 'validation_losses', 'human1', 'environment_lock', 'prereg_text'))
    model_selections = {}
    for model, entry in config['models'].items():
        if set(entry) != {'model_config', 'artifacts'}:
            raise ValueError('Per-model freeze entry requires model_config and artifacts')
        model_config = parse_data(safe_path(root, entry['model_config']).read_bytes())
        if model_config['name'] != model:
            raise Blocked('Model configuration identity mismatch')
        names.add(entry['model_config'])
        if selection['models'][model]['status'] == 'ELIGIBLE':
            if set(entry['artifacts']) != ARTIFACTS:
                raise Blocked('Missing eligible-model freeze artifacts: '+model)
            selected = read_json(safe_path(root, entry['artifacts']['model_selection']))
            if selected.get('model') != model or selected.get('snapshot_sha256') != snapshot['snapshot_sha256']:
                raise Blocked('Model selections must bind model and run snapshot')
            model_selections[model] = selected
        names.update(entry['artifacts'].values())
    for pattern in ('config/**/*.yaml', 'config/**/*.json', 'src/**/*.py', 'scripts/*.py', 'requirements/*.lock'):
        names.update(str(p.relative_to(root)) for p in root.glob(pattern))
    names.update(['requirements.lock', 'PLAN.md', 'AGENTS.md', policy['authority'], policy['automation']['execution_amendment']])
    text = safe_path(root, config['prereg_text']).read_bytes()
    if not text.strip():
        raise Blocked('Preregistration text is empty')
    commit = committed_source(root)
    candidate = {'schema_version': 2, 'git_commit': commit,
                 'files': {name: file_hash(safe_path(root, name)) for name in sorted(names)},
                 'selections': {'eligibility': selection, 'models': model_selections, 'def_resolutions': config['def_resolutions']},
                 'snapshot_sha256': snapshot['snapshot_sha256'], 'configuration': config}
    from econ_mechanistic.shared.policy import _validate_branches
    from econ_interp.shared.reports.gate_report import GateReport
    inputs = list(dict.fromkeys(config['inputs']+[config['validation_losses']]))
    _validate_branches(root, {'inputs': {n: file_hash(safe_path(root, n)) for n in inputs},
                             'validation_losses': config['validation_losses'], 'evaluation': selection,
                             'decision': selection['decision']},
                       [GateReport.model_validate(r) for r in reports], policy, 'HUMAN-2', None,
                       freeze_manifest=candidate)
    _publish(root/'prereg/PREREG.md', text)
    candidate['files']['prereg/PREREG.md'] = file_hash(root/'prereg/PREREG.md')
    _publish(root/'prereg/frozen_candidate.json', canonical(candidate)+b'\n')
    return {'status': 'CANDIDATE', 'human_label': 'HUMAN-2', 'sha256': file_hash(root/'prereg/frozen_candidate.json'), 'eligibility': selection}


def finalize(root, *, run_directory, run_id):
    root = Path(root).resolve()
    no_go(root); verify_sources(root)
    candidate_path = safe_path(root, 'prereg/frozen_candidate.json')
    candidate = read_json(candidate_path)
    if candidate.get('schema_version') != 2:
        raise Blocked('Use the legacy signed finalizer for legacy candidates')
    if committed_source(root) != candidate['git_commit']:
        raise Blocked('Freeze source revision changed')
    for name, expected in candidate['files'].items():
        if file_hash(safe_path(root, name)) != expected:
            raise Blocked('Freeze candidate input changed: '+name)
    # Freeze publication is inert without the validated transition. A crash in
    # between is safe and repeatable; no guard treats a candidate as approval.
    _publish(root/'prereg/frozen.json', candidate_path.read_bytes())
    config = candidate['configuration']
    result = produce_transition(root, gate='HUMAN-2', model=None,
        inputs=list(dict.fromkeys(config['inputs']+[config['validation_losses']])),
        outputs=['prereg/frozen.json', 'prereg/PREREG.md'], gate_reports=config['gate_reports'],
        evaluation=candidate['selections']['eligibility'], predecessor=config['human1'],
        validation_losses=config['validation_losses'], run_directory=run_directory, run_id=run_id,
        snapshot_sha256=candidate['snapshot_sha256'])
    return {'status': 'FROZEN', **result}

"""Exploratory Job 2 before the cohort freeze (D75).

The frozen route stays separate: these runs hash their own inputs, never write a
HUMAN-2 or HUMAN-3 record, and keep every report outside the gate directories.
"""
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.gate_scope import resolve_report
from econ_mechanistic.shared.branches import cohort
from econ_mechanistic.shared.policy import REQUIRED


AUTHORITY = 'decisions/USER-2026-12-29-job2-before-freeze.yaml'
NAME = 'exploratory-pre-freeze'
GATES = sorted(REQUIRED['HUMAN-2'] | {'C3.confounds'})


def authorize(root, model):
    record = parse_data(safe_path(root, AUTHORITY).read_bytes())
    rule = record.get('instructions', {}).get('D75_job2_before_freeze') or {}
    if (rule.get('steps'), rule.get('analysis'), rule.get('splits')) != ([4, 5, 6], 'exploratory', ['train', 'validation']):
        raise Blocked('Invalid pre-freeze Job 2 authority')
    if model not in rule.get('models', []):
        raise Blocked(f'Pre-freeze Job 2 is not authorized for {model}')


def snapshot_path(model):
    return f'prereg/{NAME}/{model}.json'


def probe_path(model):
    return f'prereg/{NAME}/{model}.probe.json'


def _hashes(root, names):
    return {name: file_hash(safe_path(root, name)) for name in sorted(set(names))}


def _verified(root, name, model):
    value = read_json(safe_path(root, name))
    if (value.get('status'), value.get('analysis'), value.get('model')) != ('PRE_FREEZE', 'exploratory', model):
        raise Blocked('Wrong pre-freeze snapshot scope')
    for path, expected in value['files'].items():
        if file_hash(safe_path(root, path)) != expected:
            raise Blocked(f'Changed pre-freeze input: {path}')
    return value


def fit_recovery(root, model):
    path = root/f'artifacts/job1/{model}/fit-recovery.json'
    return ({'decision': read_json(path).get('decision'), 'sha256': file_hash(path)} if path.is_file()
            else {'decision': 'NOT_RUN', 'sha256': None})


def eligibility(root, model, policy):
    """The cohort rules on this model's bound gates; an unresolved gate or a failed screen still blocks."""
    names, reports = [], []
    for gate in GATES:
        name, extra = resolve_report(root, f'reports/gates/{model}.{gate}.json')
        evidence = f'reports/{model}./{gate}.evidence.json'
        report = GateReport.model_validate(read_json(safe_path(root, name)))
        if ((report.model, report.gate_id, report.inputs_sha256) != (model, gate, digest(read_json(safe_path(root, evidence))))
                or 'fixture' in {report.timestamp, report.git_commit}):
            raise Blocked(f'Unbound gate evidence: {model}/{gate}')
        names += [name, evidence, *extra]
        reports.append(report.model_dump())
    coverage = {**policy['coverage'], 'models': [model], 'main_primary_candidate': model,
                'cross_family_replication_candidates': [], 'replication_exact_tie_order': []}
    entry = cohort(reports, {'coverage': coverage}, {})['models'][model]
    if entry['status'] != 'ELIGIBLE':
        raise Blocked(f"Model is ineligible for Job 2: {model} ({entry['reason']})")
    return entry, names


def handoff(root, config, *, create):
    """Verify the model's snapshot. Step 4 writes it once, before measuring anything."""
    from econ_interp.stage0.cohort_freeze import repaired_stimulus_bindings
    from econ_interp.stage0.stimuli.fixed_chance import freeze_bindings, manifest_path

    root, model = Path(root).resolve(), config['model']
    authorize(root, model)
    if config['expansion_freeze']:
        raise Blocked('Pre-freeze Job 2 covers the cohort models only')
    target = snapshot_path(model)
    if (root/target).is_file():
        return _verified(root, target, model)
    if not create:
        raise Blocked('Run the pre-freeze Step 4 first')
    if (root/'prereg/frozen.json').exists():
        raise Blocked('The cohort is frozen; run Job 2 without --pre-freeze')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    entry, names = eligibility(root, model, policy)
    job = f'artifacts/job1/{model}'
    inputs = f'{job}/pair-inputs/inputs.json'
    names += [AUTHORITY, policy['coverage']['roster_authority'], policy['analysis']['job2']['authority'],
              'config/gates.yaml', 'config/scientific-spec.yaml', 'config/stimuli.yaml',
              f'{job}/train-fit/selected.fit.json', f'{job}/train-fit/selection.json']
    names += [config[key] for key in ('model_config', 'pairs', 'clusters', 'split_manifest')]
    names += [f'{directory}/complete.json' for directory in config['score_directories']]
    names += [f'{config[key]}/design_manifest.json' for key in ('stimuli', 'swapped_stimuli')]
    names += repaired_stimulus_bindings(root, model, {'close_call_repair': f'{job}/close-call-repair/repair.json',
                                                      'pair_input_manifest': inputs})
    settings = policy['analysis']['job2'].get('exploratory_fixed_chance')
    if settings:
        names += freeze_bindings(root, manifest_path(inputs), model, settings)
    write_json(root/target, {'schema_version': 1, 'status': 'PRE_FREEZE', 'analysis': 'exploratory', 'model': model,
                             'eligibility': entry, 'fit_recovery': fit_recovery(root, model), 'files': _hashes(root, names)})
    return _verified(root, target, model)


def seal_probe(root, model, *, step):
    """Bind the Step 6 inputs, at Step 4 when they exist, and record when that happened."""
    from econ_interp.stage0.cohort_freeze import probe_design_bindings

    root, target = Path(root).resolve(), probe_path(model)
    if (root/target).is_file():
        return _verified(root, target, model)
    if step == 4 and not (root/f'artifacts/job1/{model}/probe-inputs/probe-design.json').is_file():
        return None
    write_json(root/target, {'schema_version': 1, 'status': 'PRE_FREEZE', 'analysis': 'exploratory', 'model': model,
                             'sealed_at_step': step, 'files': _hashes(root, probe_design_bindings(root, model))})
    return _verified(root, target, model)


def sites(root, output, model):
    """Step 5's site list, only while it still matches the Step 4 and Step 5 results."""
    path = safe_path(root, (output/'exploratory-sites.json').relative_to(root).as_posix())
    value = read_json(path)
    if (value.get('model') != model or value.get('localization_sha256') != file_hash(output/'step04.json')
            or value.get('routing_sha256') != file_hash(output/'step05.json')):
        raise Blocked('Pre-freeze site list differs from its Step 4 or Step 5 result')
    if value['evaluation']['branch'] != 'sites_frozen' or not value['sites']:
        raise Blocked('Step 6 needs at least one routed site')
    return path, value['sites']

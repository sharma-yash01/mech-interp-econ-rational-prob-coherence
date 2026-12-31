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
CONTINUATION_AUTHORITY = 'decisions/USER-2026-12-29-job2-continuation-and-job3-build.yaml'
CONTINUATION = 'exploratory-continuation.json'
GATES = sorted(REQUIRED['HUMAN-2'] | {'C3.confounds'})


def authorize(root, model):
    record = parse_data(safe_path(root, AUTHORITY).read_bytes())
    rule = record.get('instructions', {}).get('D75_job2_before_freeze') or {}
    if (rule.get('steps'), rule.get('analysis'), rule.get('splits')) != ([4, 5, 6], 'exploratory', ['train', 'validation']):
        raise Blocked('Invalid pre-freeze Job 2 authority')
    if model not in rule.get('models', []):
        raise Blocked(f'Pre-freeze Job 2 is not authorized for {model}')


def continuation_authority(root):
    path = safe_path(root, CONTINUATION_AUTHORITY)
    record = parse_data(path.read_bytes())
    rules = record.get('instructions', {})
    continuation = rules.get('O29_exploratory_continuation', {})
    band = rules.get('O28_handoff_bands', {})
    if (record.get('checkpoint_approval') is not False or continuation.get('decision') != 'approved'
            or band.get('analysis') != 'exploratory' or band.get('splits') != ['train', 'validation']
            or band.get('thresholds') != [0.50, 0.70]):
        raise Blocked('Invalid O28/O29 exploratory authority')
    return {'authority_sha256': file_hash(path), 'thresholds': band['thresholds']}


def continuation_record(root, output, model, steps, reports):
    authority = continuation_authority(root)
    scope = steps[0].get('continuation_authority')
    if authority != scope or steps[1].get('continuation_authority') != scope:
        raise Blocked('Steps 4 and 5 require the same O29 authority')
    files = {'step04.json': file_hash(output/'step04.json'), 'step05.json': file_hash(output/'step05.json')}
    for name in ('step04-exploratory-sites.json', 'step04-exploratory-fixed-chance.json'):
        expected = steps[0]['result'].get({'step04-exploratory-sites.json': 'exploratory_sites_sha256',
                                          'step04-exploratory-fixed-chance.json': 'fixed_chance_sha256'}[name])
        if expected:
            if file_hash(safe_path(output, name)) != expected:
                raise Blocked(f'Changed localization evidence: {name}')
            files[name] = expected
    sites = steps[1]['result']['exploratory_routing']['sites']
    return {'analysis': 'exploratory', 'model': model, **authority, 'files': files,
            'verdicts': {r['gate_id']: {key: r[key] for key in ('decision', 'branch_taken', 'inputs_sha256')}
                         for r in reports},
            'probe': 'eligible' if sites else 'blocked_missing_site', 'sites': sites,
            'limitations': steps[0]['result']['scientific_checks'],
            'fit_recovery': steps[0].get('fit_recovery'), 'causal_headline': steps[0].get('causal_headline')}


def verify_continuation(root, output, model):
    steps = [read_json(safe_path(output, f'step{n:02}.json')) for n in (4, 5)]
    reports = [read_json(safe_path(root, f'reports/{NAME}/gates/{model}.{gate}.json'))
               for gate in ('C2.localization', 'C2.routing')]
    for number, (step, report) in enumerate(zip(steps, reports), 4):
        if ((step.get('model'), step.get('step'), step.get('analysis'), step.get('before_freeze'))
                != (model, number, 'exploratory', True)
                or (report['model'], report['analysis'], report['inputs_sha256'], report['decision'], report['branch_taken'])
                != (model, 'exploratory', digest(step), step['result']['decision'],
                    step['result'].get('branch_taken', 'routing'))):
            raise Blocked(f'Unbound exploratory Step {number} verdict')
    if (steps[1]['localization_sha256'] != file_hash(output/'step04.json')
            or steps[1]['identity_sha256'] != steps[0]['identity_sha256']):
        raise Blocked('Exploratory routing does not bind localization')
    path = safe_path(output, CONTINUATION)
    value = read_json(path)
    if value != continuation_record(root, output, model, steps, reports):
        raise Blocked('Exploratory continuation differs from the bound reports')
    return path, value


def snapshot_path(model):
    return f'prereg/{NAME}/{model}.json'


def probe_path(model):
    return f'prereg/{NAME}/{model}.probe.json'


def _hashes(root, names):
    return {name: file_hash(safe_path(root, name)) for name in sorted(set(names))}


def _verified(root, name, model, *, historical_policy=None):
    value = read_json(safe_path(root, name))
    if (value.get('status'), value.get('analysis'), value.get('model')) != ('PRE_FREEZE', 'exploratory', model):
        raise Blocked('Wrong pre-freeze snapshot scope')
    for path, expected in value['files'].items():
        actual = safe_path(root, historical_policy if historical_policy and path == 'config/scientific-spec.yaml' else path)
        if file_hash(actual) != expected:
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


def handoff(root, config, *, create, historical_policy=None):
    """Verify the model's snapshot. Step 4 writes it once, before measuring anything."""
    from econ_interp.stage0.cohort_freeze import repaired_stimulus_bindings
    from econ_interp.stage0.stimuli.fixed_chance import freeze_bindings, manifest_path

    root, model = Path(root).resolve(), config['model']
    authorize(root, model)
    if config['expansion_freeze']:
        raise Blocked('Pre-freeze Job 2 covers the cohort models only')
    target = snapshot_path(model)
    if (root/target).is_file():
        if historical_policy is not None:
            original = parse_data(safe_path(root, historical_policy).read_bytes())
            current = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
            for section in ('step7', 'stage2a'):
                if section not in original['analysis']:
                    current['analysis'].pop(section, None)
            if current != original:
                raise Blocked('Historical Job 2 policy differs outside the new Job 3 methods')
        snapshot = _verified(root, target, model, historical_policy=historical_policy)
        if (root/CONTINUATION_AUTHORITY).is_file() and snapshot.get('continuation') != continuation_authority(root):
            raise Blocked('Start O29 in a fresh checkout with a rebuilt D40 inventory')
        return snapshot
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
    continuation = None
    fixed_chance = None
    if (root/CONTINUATION_AUTHORITY).is_file():
        from econ_interp.stage0.stimuli.pair_inputs import exact_span_rule

        continuation = continuation_authority(root)
        rebuild = exact_span_rule(policy['pairs'], model)
        binding = read_json(safe_path(root, inputs)).get('exact_option_a_span_rebuild')
        if not rebuild or binding != {'policy': rebuild, 'authority_sha256': file_hash(safe_path(root, rebuild['authority']))}:
            raise Blocked('D40 requires rebuilt equal-length pair inputs for O29')
        pairs_manifest = safe_path(root, str(Path(config['pairs']).with_name('manifest.json')))
        built = read_json(pairs_manifest)
        if (built.get('model') != model or built.get('exact_option_a_span_rebuild') != binding
                or built.get('pair_input_manifest_sha256') != file_hash(root/inputs)
                or set(built.get('files', {})) != {'pairs.parquet', 'clusters.json', 'supply.json'}
                or any(file_hash(safe_path(pairs_manifest.parent, name)) != checksum
                       for name, checksum in built['files'].items())):
            raise Blocked('O29 requires pairs built from the D40 equal-length inventory')
        names += [CONTINUATION_AUTHORITY, rebuild['authority'], pairs_manifest.relative_to(root).as_posix(),
                  inputs, (pairs_manifest.parent/'supply.json').relative_to(root).as_posix()]
    if settings:
        inventory = manifest_path(inputs)
        if continuation:
            names += freeze_bindings(root, inventory, model, settings, splits=('train', 'validation'),
                                     require_complete=False)
            counts = read_json(safe_path(root, str(inventory)))['splits']
            fixed_chance = {split: {'count': counts[split]['count'], 'required': settings['counts'][split]}
                            for split in ('train', 'validation')}
        else:
            names += freeze_bindings(root, inventory, model, settings)
    write_json(root/target, {'schema_version': 1, 'status': 'PRE_FREEZE', 'analysis': 'exploratory', 'model': model,
                             'eligibility': entry, 'continuation': continuation, 'fixed_chance': fixed_chance, 'fit_recovery': fit_recovery(root, model), 'files': _hashes(root, names)})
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
    if (root/CONTINUATION_AUTHORITY).is_file():
        path, value = verify_continuation(root, output, model)
        if not value['sites']:
            raise Blocked('Step 6 probe needs at least one routed site')
        return path, value['sites']
    path = safe_path(root, (output/'exploratory-sites.json').relative_to(root).as_posix())
    value = read_json(path)
    if (value.get('model') != model or value.get('localization_sha256') != file_hash(output/'step04.json')
            or value.get('routing_sha256') != file_hash(output/'step05.json')):
        raise Blocked('Pre-freeze site list differs from its Step 4 or Step 5 result')
    if value['evaluation']['branch'] != 'sites_frozen' or not value['sites']:
        raise Blocked('Step 6 needs at least one routed site')
    return path, value['sites']

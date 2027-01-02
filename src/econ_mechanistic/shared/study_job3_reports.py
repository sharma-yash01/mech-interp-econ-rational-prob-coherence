"""Publish Step 7 selection evidence and verify its handoff to confirmation."""

from datetime import datetime, timezone
from pathlib import Path

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.shared.reports.review import write_review
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.branches import stage
from econ_mechanistic.shared import job4_selection
from econ_mechanistic.shared.policy import produce_transition
from econ_mechanistic.stage2a import secondary_plan
from econ_mechanistic.stage2a.step7 import immutable_json


def winner_name(root, model):
    from econ_interp.shared.config_data import parse_data

    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    primary = policy['coverage']['main_primary_candidate']
    return 'prereg/winner.json' if model == primary else f'prereg/winners/{model}.json'


def _rotation_refs(root, manifest):
    replay = manifest['replay']
    winner = replay['winner']
    refs = [(ref, 'primary') for ref in [winner, *replay['ranks'].values(), *replay['permuted']]]
    for cue in replay['cues'].values():
        refs.extend((ref, 'primary') for ref in [cue['fit'], *cue.get('permuted', ())])
    chance = replay.get('chance')
    if chance:
        analysis = 'exploratory' if chance['mapping'] == 'chance_of_winning' else 'primary'
        refs.extend((ref, analysis) for ref in [chance['fit'], *chance['permuted']])
    names = set()
    output = root/'artifacts/job3'/manifest['model']
    if replay['ranks'].get(str(winner['job']['rank'])) != winner:
        raise Blocked('Winning rank rotation differs from the frozen winner')
    for ref, analysis in refs:
        if ref.get('run_sha256') != manifest['run_sha256'] or ref['job']['analysis'] != analysis:
            raise Blocked('Winner replay contains a rotation outside its declared run or analysis')
        path = safe_path(root, output.relative_to(root)/ref['rotation'])
        if path.parent != output/'fits' or file_hash(path) != ref['rotation_sha256']:
            raise Blocked('Winner replay rotation failed verification')
        names.add(str(path.relative_to(root)))
    return names


def validate_winner(root, model):
    winner_path = safe_path(root, winner_name(root, model))
    winner = read_json(winner_path)
    if (winner.get('model'), winner.get('analysis')) != (model, 'primary'):
        raise Blocked('Confirmation requires the frozen winner for this model')
    evidence_name = f'artifacts/job3/{model}/step07.evidence.json'
    evidence = read_json(safe_path(root, evidence_name))
    result = evidence['result']
    if (result.get('decision') != 'PASS' or result.get('permuted_decision') != 'PASS'
            or result.get('replay') != winner['replay'] or result.get('selection') != winner['selection']
            or result.get('run_sha256') != digest(evidence['run']) or result['run_sha256'] != winner['run_sha256']
            or result['selection']['validation_ia'] <= result['selection']['permuted_p95']):
        raise Blocked('Winner differs from the accepted validation and permuted-control evidence')
    _rotation_refs(root, winner)
    return winner_path, winner, evidence_name


def confirmation_bindings(root, model, name):
    """Verify the immutable winner and the future Steps 8–10 execution inventory."""
    from econ_interp.shared.config_data import parse_data

    manifest_path = safe_path(root, name)
    manifest = read_json(manifest_path)
    winner_path, winner, evidence_name = validate_winner(root, model)
    expected = {'schema_version': 1, 'model': model, 'freeze_sha256': file_hash(safe_path(root, 'prereg/frozen.json')),
                'winner_sha256': file_hash(winner_path), 'split_sha256': winner['split_sha256'],
                'procedure_sha256': file_hash(safe_path(root, manifest['procedure']))}
    if manifest.get('schema_version') == 2:
        from econ_mechanistic.shared.study_confirmation import compile_manifest
        expected['schema_version'] = 2
        if manifest != compile_manifest(root, model, manifest['procedure']):
            raise Blocked('HUMAN-4 requires the complete compiled Steps 8–10 inventory')
    elif read_json(root/'prereg/frozen.json').get('schema_version') == 2:
        raise Blocked('Study HUMAN-4 requires a version 2 confirmation inventory')
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise Blocked('Confirmation manifest does not bind the exact winner, split, and procedure')
    frozen = read_json(root/'prereg/frozen.json')
    if (winner['freeze_sha256'] != expected['freeze_sha256']
            or frozen['files'].get(winner['split_manifest']) != expected['split_sha256']
            or file_hash(safe_path(root, winner['split_manifest'])) != expected['split_sha256']):
        raise Blocked('Winner split differs from the cohort freeze')
    units = manifest.get('units')
    if (not isinstance(units, list) or not units or any(not isinstance(u, dict) or not u for u in units)
            or {u.get('step') for u in units} != {8, 9, 10}
            or len({digest(u) for u in units}) != len(units)
            or manifest.get('inventory_sha256') != digest(units)):
        raise Blocked('Confirmation requires a sealed inventory of distinct measurement units')
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    replay = winner['replay']
    ranks = {str(r) for r in gates['das']['ranks']}
    expected_random = gates['das']['random_subspaces_per_rank']
    expected_permuted = gates['das']['permuted_fits']
    if (set(replay['ranks']) != ranks or set(replay['random']) != ranks
            or any(len(items) != expected_random or len({i['seed'] for i in items}) != expected_random
                   for items in replay['random'].values())
            or len(replay['permuted']) != expected_permuted or
            set(replay['cues']) != {'max_payoff', 'min_payoff', 'probability_of_minimum'}
            or any(len(replay['cues'][k]['permuted']) != expected_permuted
                   for k in ('min_payoff', 'probability_of_minimum'))):
        raise Blocked('Missing Step 7 replay rank, seed, or control inventory')
    outputs = {str(winner_path.relative_to(root)), *_rotation_refs(root, winner)}
    inputs = {str(manifest_path.relative_to(root)), manifest['procedure'], winner['split_manifest'], evidence_name}
    if manifest.get('secondary_sha256'):
        record_path, record = secondary_plan.verified(root, model)
        if file_hash(record_path) != manifest['secondary_sha256'] or not record['main_winner']:
            raise Blocked('HUMAN-4 requires the validation-bound secondary selection')
        folder = f'artifacts/job3/{model}'
        inputs.update({f'{folder}/{secondary_plan.NAME}', f'{folder}/step07-own-choice.json'})
        outputs.add(str(record_path.relative_to(root)))
        outputs.update(f'{folder}/{ref["rotation"]}' for ref in secondary_plan.references(record['entries']))
    if job4_selection.AUTHORITY in frozen['files']:
        name = f'prereg/job4-selection/{model}.json'
        record = read_json(safe_path(root, name))
        evidence_path = safe_path(root, evidence_name)
        if record != job4_selection.selection_record(root, model, evidence_path,
                                                      read_json(evidence_path)['result'], frozen):
            raise Blocked('HUMAN-4 requires the validation-bound R12 selection')
        inputs.add(job4_selection.AUTHORITY)
        if record['secondary_validation_sha256']:
            inputs.add(str(evidence_path.with_name('step07-secondary-validation.json').relative_to(root)))
        outputs.add(name)
        if record['exploratory_secondary']:
            outputs.add(record['exploratory_secondary']['rotation'])
            outputs.update(value['rotation'] for value in record['exploratory_secondary']['directions'].values())
    return inputs, outputs


def _secondary_selection(root, model):
    name = secondary_plan.record_name(model)
    immutable_json(root/name, secondary_plan.selection(root, model, read_json(root/'prereg/frozen.json')))
    return name


def publish(root, output, result_path, identity, gates, *, split_path, primary_model, confirmation_manifest,
            snapshot_sha256):
    result = read_json(result_path)
    model, analysis = identity['model'], identity['analysis']
    if (result.get('analysis'), result.get('run_sha256')) != (analysis, digest(identity)):
        raise Blocked('Step 7 result does not belong to this run')
    exploratory = analysis == 'exploratory'
    report_dir = output/'reports/gates' if exploratory else root/'reports/gates'
    evidence = {'run': identity, 'result': result}
    prefix = 'exploratory-' if exploratory else ''
    evidence_path = output/f'{prefix}step07.evidence.json'
    immutable_json(evidence_path, evidence)
    selection = result['selection']
    did_win = selection.get('winner') is not None
    intervals = list(selection.get('comparisons', {}).get(selection.get('winner'), {}).values())
    weakest = min(intervals, key=lambda value: value['ci'][0]) if intervals else {}
    reports, names = [], []
    for gate, outcome, statistic, ci in (
        ('C1.winner', 'PASS' if did_win else 'UNRESOLVED', weakest.get('mean'), weakest.get('ci')),
        ('C1.permuted', result.get('permuted_decision', 'UNRESOLVED'), selection.get('validation_ia'), None),
    ):
        path = report_dir/f'{prefix}{model}.{gate}.json'
        stamp = read_json(path)['timestamp'] if path.exists() else datetime.now(timezone.utc).isoformat()
        record = GateReport(gate_id=gate, step=7, model=model, analysis=analysis, inputs_sha256=digest(evidence),
                            statistic=statistic, ci95=ci, threshold=gates['das'],
                            permuted_p95=selection.get('permuted_p95') if gate == 'C1.permuted' else None,
                            decision=outcome, branch_taken='development_only' if exploratory else
                            ('winner_selection' if gate == 'C1.winner' else 'permuted_control'),
                            timestamp=stamp, git_commit=identity['git_commit']).model_dump(mode='json')
        immutable_json(path, record)
        reports.append(record)
        names.append(str(path.relative_to(root)))

    summary = {'decision': result['decision'], 'reports': names, 'human4': 'pending_confirmation_manifest'}
    if exploratory:
        return {**summary, 'human4': 'exploratory_only'}
    secondary = bool(identity.get('config', {}).get('secondary_fits'))
    if result['decision'] != 'PASS':
        gate, path = ('C1.permuted', names[1]) if did_win else ('C1.winner', names[0])
        report = next(r for r in reports if r['gate_id'] == gate)
        review = write_review(root, report, evidence, run={'directory': output, 'run_id': digest(identity),
                                                           'snapshot_sha256': snapshot_sha256, 'fixture': False})
        # The main result above is final. R9 and R12 selections follow it and use validation evidence only.
        selected = {}
        if secondary:
            selected['secondary_selection'] = _secondary_selection(root, model)
            selected['job4_selection'] = job4_selection.publish(root, model, evidence_path, result,
                                                                read_json(root/'prereg/frozen.json'))
        # The stop blocks another Step 7 run, so it comes last. An interrupted publication can then resume.
        stop = root/f'decisions/NOGO-{gate}.{model}.yaml'
        immutable_json(stop, {'gate_id': gate, 'model': model, 'decision': 'STOP', 'report': path,
                              'reason': 'Step 7 did not clear the validation comparison and required controls',
                              'review': str(Path(review['markdown']).relative_to(root))})
        return {**summary, 'human4': 'blocked_at_C1', **selected}

    manifest = {'schema_version': 1, 'model': model, 'analysis': 'primary', 'run_sha256': digest(identity),
                'freeze_sha256': file_hash(safe_path(root, 'prereg/frozen.json')),
                'split_manifest': str(split_path.relative_to(root)), 'split_sha256': file_hash(split_path),
                'model_revision': identity['model_revision'], 'replay': result['replay'],
                'selection': selection, 'causal_headline': identity['causal_headline']}
    _rotation_refs(root, manifest)
    winner = winner_name(root, model)
    if (winner == 'prereg/winner.json') != (model == primary_model):
        raise Blocked('Primary winner placement differs from the frozen study policy')
    immutable_json(root/winner, manifest)
    if secondary:
        summary['secondary_selection'] = _secondary_selection(root, model)
    if confirmation_manifest is None:
        return {**summary, 'winner': winner}

    job4_selection.publish(root, model, evidence_path, result, read_json(root/'prereg/frozen.json'))
    inputs, outputs = confirmation_bindings(root, model, confirmation_manifest)
    transition = produce_transition(
        root, gate='HUMAN-4', model=model,
        inputs=sorted({*inputs, str(evidence_path.relative_to(root)), str((output/'run-config.json').relative_to(root))}),
        outputs=sorted(outputs), gate_reports=names, evaluation=stage('HUMAN-4', model, reports),
        run_directory=output, run_id=digest(identity), predecessor=f'decisions/HUMAN-3.{model}.json',
        confirmation_manifest=confirmation_manifest, snapshot_sha256=snapshot_sha256,
    )
    return {**summary, 'winner': winner, 'human4': transition['decision']}

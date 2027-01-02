"""Build R12's trace-selection artifact solely from bound Step 7 evidence."""

import math

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.stage2a.step7 import immutable_json


AUTHORITY = 'decisions/USER-2026-12-31-job4-r12-selection.yaml'
SIMPLICITY = ('ev', 'max_payoff', 'chance_of_winning', 'utility_curve', 'ev_plus_chance')


def instrument(root, model, ref, run_id):
    job = ref['job']
    relative = f'artifacts/job3/{model}/{ref["rotation"]}'
    path = safe_path(root, relative)
    if (path.parent != root/'artifacts/job3'/model/'fits' or ref['run_sha256'] != run_id
            or file_hash(path) != ref['rotation_sha256']):
        raise Blocked('R12 trace does not bind a verified Step 7 rotation')
    return {'target': job['target'], 'site': job['site'], 'rank': job['rank'], 'seed': job['seed'],
            'rotation': relative, 'rotation_sha256': ref['rotation_sha256']}


def select(root, model, result):
    """Keep the accepted primary trace and apply the secondary validation rule."""
    run_id = result['run_sha256']
    main = (instrument(root, model, result['replay']['winner'], run_id)
            if result['decision'] == 'PASS' and result['permuted_decision'] == 'PASS' else None)
    secondary = result.get('secondary_validation')
    if secondary is None:
        return main, None, 'secondary_evidence_missing'
    if secondary.get('split') != 'validation':
        raise Blocked('R12 selection accepts validation evidence only')
    candidates = {target: item for target, item in secondary['targets'].items()
                  if item['beats_shuffled'] is True and item['beats_random'] is True
                  and type(item['prediction_error']) in (float, int) and math.isfinite(item['prediction_error'])}
    if set(candidates) - set(SIMPLICITY):
        raise Blocked('Unregistered R12 trace candidate')
    if main:
        candidates = {target: item for target, item in candidates.items()
                      if target != main['target'] and item.get('paired_advantage_ci95')
                      and item['paired_advantage_ci95'][0] > 0}
    if not candidates:
        return main, None, 'no_eligible_secondary_direction'
    best_error = min(item['prediction_error'] for item in candidates.values())
    tied = [target for target in SIMPLICITY if target in candidates
            and (candidates[target]['prediction_error'] == best_error
                 or any(candidates[target].get('paired_ties', {}).get(other, False)
                        for other, item in candidates.items() if item['prediction_error'] == best_error))]
    if main and len(tied) > 1:
        return main, None, 'secondary_tie'
    target = tied[0]
    chosen = instrument(root, model, candidates[target]['fit'], run_id)
    if chosen['target'] != target:
        raise Blocked('R12 secondary rotation target differs from its validation score')
    transfer = secondary.get('transfer', {})
    status = transfer.get('decision')
    if status not in {'PASS', 'FAIL'}:
        return main, None, 'validation_transfer_unresolved'
    directions = ('shared',) if status == 'PASS' else ('payoff', 'chance')
    fitted = [instrument(root, model, transfer['fits'][key], run_id) for key in directions]
    return main, {**chosen, 'analysis': 'exploratory',
                  'directions': dict(zip(directions, fitted, strict=True))}, 'selected'


def selection_record(root, model, evidence_path, result, freeze):
    if AUTHORITY not in freeze['files']:
        return None
    authority = safe_path(root, AUTHORITY)
    record = parse_data(authority.read_bytes())
    if (file_hash(authority) != freeze['files'][AUTHORITY] or record.get('status') != 'approved'
            or record.get('rule') != 'R12' or record.get('selection', {}).get('source_split') != 'validation'
            or record.get('sealed_results') != 'continue_or_stop_only'):
        raise Blocked('R12 authority differs from the frozen validation-only selection rule')
    if read_json(evidence_path)['result'] != result:
        raise Blocked('R12 requires the verified Step 7 validation result')
    secondary_path = evidence_path.with_name('step07-secondary-validation.json')
    secondary_sha = None
    if secondary_path.is_file():
        supplement = read_json(secondary_path)
        if supplement.get('run_sha256') != result['run_sha256']:
            raise Blocked('R12 supplemental scores belong to another Step 7 run')
        result = {**result, 'secondary_validation': supplement}
        secondary_sha = file_hash(secondary_path)
    main, secondary, status = select(root, model, result)
    unpaired = {}
    if main is None and secondary:
        from econ_mechanistic.shared.study_job3 import FREEZE_RULES, freeze_rule

        rule, _ = freeze_rule(root, freeze['files'], 'job4_secondary_trace_without_main_winner')
        if (rule['label'], rule['main_result']) != ('exploratory', 'unchanged'):
            raise Blocked('A secondary trace without a main winner must stay exploratory')
        unpaired = {'without_main_winner': {'authority': FREEZE_RULES, 'label': rule['label'],
                                            'main_result': rule['main_result']}}
    return {
        'schema_version': 1, 'model': model, 'source_split': 'validation', **unpaired,
        'main': main, 'exploratory_secondary': secondary, 'secondary_status': status,
        'if_no_trace': 'report_step5_route_only' if main is None and secondary is None else None,
        'authority_sha256': file_hash(authority), 'validation_evidence_sha256': file_hash(evidence_path),
        'secondary_validation_sha256': secondary_sha,
        'freeze_sha256': file_hash(safe_path(root, 'prereg/frozen.json')),
        'sealed_admission_checks': record['stops'],
    }


def publish(root, model, evidence_path, result, freeze):
    record = selection_record(root, model, evidence_path, result, freeze)
    if record is None:
        return None
    name = f'prereg/job4-selection/{model}.json'
    immutable_json(root/name, record)
    return name

"""Formal recipient files for the Job 3 pre-freeze builders. No choice readout enters a design file."""

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, read_parquet
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.pair_inputs import design_row, gain_rows


DEVELOPMENT = ('pilot', 'train', 'validation')


def k4_recipients(root, sub, condition, *, risky_only, token_length):
    """R6 source: every non-test primary gain problem, in both listing orders and both letter assignments."""
    assignments = read_json(safe_path(root, sub['split_manifest']))['assignments']
    formal = [row for key in ('stimuli', 'swapped_stimuli') for row in gain_rows(root/sub[key], assignments)
              if row['split'] in DEVELOPMENT and row['analysis'] != 'secondary'
              and (row['template'], row['frame']) == (condition['template'], condition['frame'])]
    # D72: a repaired validation menu replaces its original in pair designs.
    repaired = {row['problem_id'] for row in formal if row.get('pair_only')}
    rows = {split: [] for split in DEVELOPMENT}
    for row in formal:
        if row['split'] == 'validation' and row['problem_id'] in repaired and not row.get('pair_only'):
            continue
        item = design_row(row, token_length(row))
        if not risky_only or item['b_type'] == 'risky':
            rows[row['split']].append(item)
    if any(not items for items in rows.values()):
        raise Blocked('K4 needs pilot, train and validation recipients')
    return {split: sorted(items, key=lambda item: item['id']) for split, items in rows.items()}


def pair_recipients(root, model, condition, *, risky_only):
    """Near-indifferent formal recipients from Job 1. Training uses three templates with A first (DEF-13)."""
    folder = f'artifacts/job1/{model}/pair-inputs'
    manifest = read_json(safe_path(root, f'{folder}/inputs.json'))
    path = safe_path(root, f'{folder}/recipients.json')
    if manifest['model'] != model or manifest['files']['recipients.json'] != file_hash(path):
        raise Blocked('Job 1 recipients differ from their pair-input manifest')
    rows = {'train': [], 'validation': [], 'test': []}
    for row in read_json(path):
        if row['split'] not in rows or row['frame'] != condition['frame'] or risky_only and row['b_type'] != 'risky':
            continue
        if row['a_first_sign'] == 1 if row['split'] == 'train' else row['template'] == condition['template']:
            rows[row['split']].append(row)
    if any(not items for items in rows.values()):
        raise Blocked('Job 1 has no eligible recipients in one split')
    return rows


def audit_pair_ids(root, model, pairs, branch):
    """Formal pairs whose recipient is in the branch dissociation set. Job 1 leaves test problems out of that set."""
    folder = f'artifacts/job1/{model}/pair-inputs'
    manifest = read_json(safe_path(root, f'{folder}/inputs.json'))
    name = 'dissociation-ev.json' if branch == 'ev' else 'dissociation.json'
    path = safe_path(root, f'{folder}/{name}')
    if manifest['files'][name] != file_hash(path):
        raise Blocked('Job 1 dissociation set differs from its manifest')
    selected = {row['formal_prompt_id'] for row in read_json(path)}
    return sorted({pair['id'] for pair in read_parquet(safe_path(root, pairs))
                   if pair['recipient']['split'] in {'validation', 'test'}
                   and pair['recipient']['formal_prompt_id'] in selected})


def behavior(root, train_fit, *, risky_only):
    """Scored pilot, training and validation choices for the EV + chance fit. Test answers do not exist here."""
    from econ_interp.stage0.runner import observations

    fields = ('id', 'problem_id', 'cluster_id', 'split', 'a', 'b', 'a_first_sign', 'a_label_sign', 'b_type')
    rows = {split: [] for split in DEVELOPMENT}
    for row in observations(root, train_fit, allowed_splits=set(DEVELOPMENT)):
        if not risky_only or row['b_type'] == 'risky':
            rows[row['split']].append({**{key: row[key] for key in fields}, 'observed_p_a': row['observed_probability']})
    return rows

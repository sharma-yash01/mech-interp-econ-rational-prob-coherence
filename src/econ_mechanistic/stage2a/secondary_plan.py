"""Choose secondary sealed-test entrants from validation, then list their measurement units."""

from collections import defaultdict

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.transfer_pairs import CELLS, POOLS
from econ_mechanistic.stage2a.secondary_values import TARGETS


PREFIX = 'secondary_'
VALUE_PAIRS = 'value_separating'
NAME = 'step07-secondary-validation.json'


def is_secondary(unit):
    return unit['measurement'].startswith(PREFIX)


def record_name(model):
    return f'prereg/secondary-selection/{model}.json'


def selection(root, model, frozen):
    """Build the record from bound Step 7 validation evidence. A target must beat its own shuffled fits."""
    from econ_mechanistic.shared.study_job3 import FOUR_JOB_AUTHORITY, user_rule

    path, rule = user_rule(root, FOUR_JOB_AUTHORITY, 'R9_secondary_confirmation')
    if frozen['files'].get(FOUR_JOB_AUTHORITY) != file_hash(path) or rule['inventory'] != 'one_per_model':
        raise Blocked('Secondary confirmation requires the frozen R9 authority')
    folder = root/'artifacts/job3'/model
    evidence_path, secondary_path, ceiling_path = (safe_path(root, (folder/name).relative_to(root)) for name in
                                                   ('step07.evidence.json', NAME, 'step07-own-choice.json'))
    evidence, secondary, ceiling = map(read_json, (evidence_path, secondary_path, ceiling_path))
    result, identity = evidence['result'], evidence['run']
    run_id = digest(identity)
    if (any(item.get('run_sha256') != run_id for item in (result, secondary, ceiling))
            or {secondary.get('split'), ceiling.get('split')} != {'validation'} or identity['model'] != model):
        raise Blocked('Secondary selection needs one validation-only Step 7 run')
    config = identity['config']
    entries, refused = {}, {}
    seeds = None
    for target in TARGETS:
        item = secondary['targets'][target]
        seeds = [entry['seed'] for entry in item['random']]
        if item['beats_shuffled'] is not True:
            refused[target] = 'did_not_beat_shuffled_controls_on_validation'
            continue
        entries[target] = {'role': 'value', 'fit': item['fit'], 'permuted': item['permuted'],
                           'comparator': {key: item['comparator'][key] for key in ('role', 'fit')},
                           'pools': ['cells', VALUE_PAIRS]}
    entries['own_choice'] = {'role': 'ceiling', 'fit': ceiling['fit'], 'permuted': ceiling['permuted'], 'pools': ['cells']}
    transfer = secondary['transfer']
    if transfer.get('fits'):
        for pool in POOLS:
            entries[f'transfer_{pool}'] = {'role': 'transfer', 'fit': transfer['fits'][pool],
                                           'permuted': transfer['permuted'][pool],
                                           'pools': [CELLS[other] for other in POOLS if other != pool]}
    else:
        refused['transfer'] = transfer.get('reason', 'not_run')
    for ref in references(entries):
        saved = safe_path(root, f'artifacts/job3/{model}/{ref["rotation"]}')
        if ref['run_sha256'] != run_id or file_hash(saved) != ref['rotation_sha256']:
            raise Blocked('Secondary entrant rotation failed verification')
    split_path = next(name for name in identity['inputs'] if frozen['files'].get(name) and
                      name == read_json_config(root, config['job2'])['split_manifest'])
    return {'schema_version': 1, 'analysis': 'secondary', 'model': model, 'run_sha256': run_id,
            'main_decision': result['decision'], 'main_winner': result['decision'] == 'PASS',
            'freeze_sha256': file_hash(safe_path(root, 'prereg/frozen.json')),
            'split_manifest': split_path, 'split_sha256': file_hash(root/split_path),
            'validation_evidence_sha256': file_hash(evidence_path), 'secondary_validation_sha256': file_hash(secondary_path),
            'own_choice_sha256': file_hash(ceiling_path), 'secondary_fits': config['secondary_fits'],
            'random_seeds': seeds, 'entries': entries, 'refused': refused}


def read_json_config(root, name):
    from econ_interp.shared.config_data import parse_data

    return parse_data(safe_path(root, name).read_bytes())


def references(entries):
    refs = []
    for item in entries.values():
        refs.extend([item['fit'], *item['permuted'], *([item['comparator']['fit']] if 'comparator' in item else [])])
    return list({ref['rotation_sha256']: ref for ref in refs}.values())


def verified(root, model):
    path = safe_path(root, record_name(model))
    record = read_json(path)
    if record != selection(root, model, read_json(safe_path(root, 'prereg/frozen.json'))):
        raise Blocked('Secondary selection differs from its bound validation evidence')
    return path, record


def require_equal_spans(index, sites):
    """D40 uses equal-length whole lines only. Return the kept index and the drops by cell."""
    if not any(site['role'] == 'a_span' for site in sites):
        return index, {}
    missing = [key for key, row in index.items() if row['within_frame'] and type(row.get('equal_span')) is not bool]
    if missing:
        raise Blocked('Whole-line confirmation needs the pre-freeze span check for every design pair')
    counts = defaultdict(lambda: {'total': 0, 'dropped': 0})
    kept = {}
    for key, row in index.items():
        if not row['within_frame']:
            kept[key] = row
            continue
        cell = counts[str(row['cell'])]
        cell['total'] += 1
        if row['equal_span']:
            kept[key] = row
        else:
            cell['dropped'] += 1
    return kept, dict(sorted(counts.items()))


def compile_secondary(index, record, gates, *, split, risky_only):
    """One floor per pool and site, then every entrant, its shuffled fits, its comparator and 50 directions."""
    primary = gates['primary_analysis']
    groups = defaultdict(list)
    for pair_id, row in sorted(index.items()):
        if not row['within_frame'] or risky_only and row['b_type'] != 'risky':
            continue
        condition = row['condition']
        if row['cell'] in (1, 2, 3, 4):
            if (condition['template'], condition['frame']) == (primary['template'], primary['frame']):
                groups['cells', condition['a_first_sign']].append(pair_id)
        elif row['cell'] in {VALUE_PAIRS, *CELLS.values()}:
            groups[row['cell'], 0].append(pair_id)
    order = 1 if primary['position'] == 'first_listed' else -1
    if record['entries'] and not groups.get(('cells', order)):
        raise Blocked('Secondary confirmation needs the primary-condition Cells 1–4')
    units, empty = [], []
    for name, entry in sorted(record['entries'].items()):
        for pool in entry['pools']:
            if not any(key[0] == pool for key in groups):
                empty.append(f'{name}:{pool}')

    def unit(measurement, control, sha, site, target, condition, ids):
        return {'step': 8, 'measurement': PREFIX+measurement, 'condition': condition, 'control': control,
                'instrument_sha256': sha, 'split': split, 'pair_ids': ids, 'site': site, 'target': target,
                'problem_ids': sorted({index[p]['problem_id'] for p in ids}), 'analysis': 'secondary'}

    for (pool, sign), ids in sorted(groups.items(), key=lambda item: (item[0] != ('cells', order), item[0])):
        condition = {'pool': pool, **({'template': primary['template'], 'frame': primary['frame'],
                                       'a_first_sign': sign} if pool == 'cells' else {})}
        entrants = {name: entry for name, entry in sorted(record['entries'].items()) if pool in entry['pools']}
        sites = list({digest(entry['fit']['job']['site']): entry['fit']['job']['site']
                      for entry in entrants.values()}.values())
        floors, rest = [], {}
        for site in sites:
            floors.append(unit('floor', 'whole_site', digest(['whole_site', site]), site, None, condition, ids))
            for seed in record['random_seeds']:
                item = unit('rank', f'random:1:{seed}', digest(['random', record['run_sha256'], site, '1', seed]),
                            site, None, condition, ids)
                rest[digest(item)] = item
        for name, entry in entrants.items():
            site = entry['fit']['job']['site']
            members = [(f'{name}:winner', entry['fit']),
                       *((f'{name}:permuted:{i}', ref) for i, ref in enumerate(entry['permuted']))]
            if 'comparator' in entry:
                members.append((f"reference:{entry['comparator']['fit']['rotation_sha256'][:16]}",
                                entry['comparator']['fit']))
            for control, ref in members:
                item = unit('rank', control, ref['rotation_sha256'], ref['job']['site'], ref['job']['target'], condition, ids)
                rest[digest(item)] = item
        units += [*floors, *rest.values()]
    return units, sorted(empty)

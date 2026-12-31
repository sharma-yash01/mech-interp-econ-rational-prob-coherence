"""Compile the protected unit inventory without loading model inputs or outcomes."""
from collections import defaultdict

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest


FOLLOWUP = {
    9: {'cells', 'max_payoff', 'cross_frame_behavior', 'cross_frame', 'fixed_chance'},
    10: {'necessity'},
}
OPTIONAL = {
    9: {'cue_tests', 'decoys'},
    10: {'dominance', 'independence', 'transitivity'},
}


def condition(row):
    recipient = row['recipient']
    return {key: recipient[key] for key in ('template', 'frame', 'a_first_sign')}


def index_pairs(rows, assignments, split):
    """Only formal pair IDs, positions, and source identities enter the plan."""
    index = {}
    for row in rows:
        recipient = row['recipient']
        problem = recipient['problem_id']
        if (row['id'] in index or recipient['split'] != split or assignments.get(problem) != split
                or assignments.get(row['donor_problem_id']) != split):
            raise Blocked('Invalid pair in protected design index')
        index[row['id']] = {'problem_id': problem, 'condition': condition(row),
                            'cell': row['cell'], 'b_type': recipient['b_type'], 'sha256': digest(row),
                            'within_frame': not bool(row.get('donor_frame'))}
        if not index[row['id']]['within_frame']:
            index[row['id']].update(donor_frame=row['donor_frame'], within_frame_pair_id=row['within_frame_pair_id'])
    return index


def compile_units(index, winner, gates, *, split, risky_only, followup, stage2a=False):
    if split not in {'test', 'validation'} or type(risky_only) is not bool:
        raise Blocked('Confirmation needs a declared split and certainty scope')
    replay = winner['replay']
    chosen = replay['winner']
    selected_rank = chosen['job']['rank']
    site = chosen['job']['site']
    grouped = defaultdict(list)
    for pair_id, row in sorted(index.items()):
        if not row['within_frame'] or type(row['cell']) is not int or row['cell'] not in {1, 2, 3, 4}:
            continue
        if not risky_only or row['b_type'] == 'risky':
            grouped[tuple(row['condition'][k] for k in ('template', 'frame', 'a_first_sign'))].append(pair_id)
    primary = gates['primary_analysis']
    order = 1 if primary['position'] == 'first_listed' else -1
    primary_key = (primary['template'], primary['frame'], order)
    if {index[p]['cell'] for p in grouped.get(primary_key, ())} != {1, 2, 3, 4}:
        raise Blocked('Confirmation requires all primary cells under the frozen certainty scope')

    def unit(step, measurement, control, instrument_sha, pair_ids, descriptor, scope):
        return {'step': step, 'measurement': measurement, 'condition': descriptor, 'control': control,
                'instrument_sha256': instrument_sha, 'split': split, 'pair_ids': pair_ids,
                'problem_ids': sorted({index[p]['problem_id'] for p in pair_ids}), 'analysis': scope}

    units = []
    for key, ids in sorted(grouped.items(), key=lambda item: (item[0] != primary_key, item[0])):
        desc = index[ids[0]]['condition']
        scope = 'primary' if key == primary_key else 'secondary'
        controls = [('floor', 'whole_site', digest(['whole_site', site]))]
        controls += [('rank', f'rank:{rank}', ref['rotation_sha256']) for rank, ref in sorted(replay['ranks'].items())]
        for measurement in ('rank', 'reverse_span', 'reverse_single'):
            if measurement != 'rank':
                controls.append((measurement, 'winner', chosen['rotation_sha256']))
            controls.extend((measurement, f'permuted:{i}', ref['rotation_sha256'])
                            for i, ref in enumerate(replay['permuted']))
            rank_groups = replay['random'].items() if measurement == 'rank' else [
                (str(selected_rank), replay['random'][str(selected_rank)])]
            controls.extend((measurement, f'random:{rank}:{entry["seed"]}',
                             digest(['random', winner['run_sha256'], site, rank, entry['seed']]))
                            for rank, entries in sorted(rank_groups) for entry in entries)
        audit = 'rank_identity' if selected_rank == 1 else 'content_audit'
        controls.append((audit, 'winner', chosen['rotation_sha256']))
        units += [unit(8, measurement, control, sha, ids, desc, scope)
                  for measurement, control, sha in controls]

    if stage2a:
        for record in followup:
            units.append(unit(record['step'], record['measurement'], record['control'], record['instrument_sha256'],
                              record['pair_ids'], record['condition'], record['analysis']))
    elif split == 'test':
        for step, required in FOLLOWUP.items():
            supplied = [row for row in followup if row['step'] == step]
            omitted_frame = {'cross_frame', 'cross_frame_behavior'} if site['role'] == 'a_span' and step == 9 else set()
            names = {u['measurement'] for u in supplied}
            if not required-omitted_frame <= names <= (required-omitted_frame) | OPTIONAL[step]:
                raise Blocked(f'Incomplete or invalid Step {step} measurement inventory')
            paired = defaultdict(list)
            for item in supplied:
                paired[(item['measurement'], digest(item['condition']), item['analysis'])].append(item)
            for (measurement, _, _), items in paired.items():
                controls = {u['control'] for u in items}
                if len(controls) != len(items) or any(u['pair_ids'] != items[0]['pair_ids'] for u in items):
                    raise Blocked('Follow-up controls must cover identical pairs exactly once per condition')
                if measurement == 'cross_frame_behavior':
                    needed = {'baseline'}
                elif measurement in required:
                    rank = '1' if measurement in {'max_payoff', 'fixed_chance'} else str(selected_rank)
                    needed = {'winner', *(f'permuted:{i}' for i in range(len(replay['permuted']))),
                              *(f'random:{rank}:{entry["seed"]}' for entry in replay['random'][rank])}
                else:
                    needed = set()
                if not needed <= controls:
                    raise Blocked(f'Missing Step {step} {measurement} controls')
            rotation_hashes = {ref['rotation_sha256'] for ref in [*replay['ranks'].values(), *replay['permuted']]}
            for cue in replay.get('cues', {}).values():
                rotation_hashes.update(ref['rotation_sha256'] for ref in [cue['fit'], *cue.get('permuted', ())])
            for record in supplied:
                control, *parts = record['control'].split(':')
                measurement = record['measurement']
                if measurement in {'fixed_chance', 'decoys'} and record['analysis'] != 'exploratory':
                    raise Blocked('Fixed-chance and decoy measurements require exploratory scope')
                sha = record['instrument_sha256']
                if control in {'winner', 'permuted'} and sha not in rotation_hashes:
                    raise Blocked('Follow-up uses an instrument outside the Step 7 replay bundle')
                if measurement in {'cells', 'cross_frame', 'necessity'} and control == 'winner':
                    if sha != chosen['rotation_sha256']:
                        raise Blocked('Follow-up winner patch requires the selected rotation')
                if measurement in {'cells', 'cross_frame', 'necessity'} and control == 'permuted':
                    if len(parts) != 1 or not parts[0].isdigit() or int(parts[0]) >= len(replay['permuted']):
                        raise Blocked('Follow-up uses an unknown permuted rotation')
                    if sha != replay['permuted'][int(parts[0])]['rotation_sha256']:
                        raise Blocked('Follow-up permuted patch differs from its replay receipt')
                if measurement == 'max_payoff' and control == 'winner':
                    fit = replay.get('cues', {}).get('max_payoff', {}).get('fit', {})
                    if sha != fit.get('rotation_sha256') or fit['job']['rank'] != 1:
                        raise Blocked('Maximum-payoff diagnostic requires the frozen rank-1 cue fit')
                ids = record['pair_ids']
                if not ids or ids != sorted(set(ids)) or not set(ids) <= index.keys():
                    raise Blocked('Follow-up unit has unknown or noncanonical pair IDs')
                units.append(unit(step, record['measurement'], record['control'], record['instrument_sha256'],
                                  ids, record['condition'], record['analysis']))
        if any(row['step'] not in FOLLOWUP for row in followup):
            raise Blocked('Unexpected follow-up step')
    elif followup:
        raise Blocked('Chat 3 rehearsal accepts Step 8 validation units only')
    if len({digest(u) for u in units}) != len(units):
        raise Blocked('Duplicate protected measurement units')
    return units

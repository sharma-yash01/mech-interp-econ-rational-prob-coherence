"""Compile follow-up units from frozen formal IDs, without held-out outcomes."""
from collections import defaultdict

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.stage0.stimuli.fixed_chance import NAME as FIXED_CHANCE
from econ_mechanistic.stage2a.replay import control_bundle


def primary_condition(condition, gates):
    primary = gates['primary_analysis']
    sign = 1 if primary['position'] == 'first_listed' else -1
    return condition == {'template': primary['template'], 'frame': primary['frame'], 'a_first_sign': sign}


def declarations(index, winner, gates, *, risky_only):
    """Select all eligible formal rows per condition and freeze exact control identities."""
    site = winner['replay']['winner']['job']['site']
    groups = defaultdict(list)
    conditions = {}
    for pair_id, item in sorted(index.items()):
        if risky_only and item['b_type'] != 'risky':
            continue
        condition = item['condition']
        key = digest(condition)
        conditions[key] = condition
        cell = item['cell']
        if item['within_frame'] and type(cell) is int and cell in (1, 2, 3, 4):
            groups['cells', key, 'winner'].append(pair_id)
            groups['necessity', key, 'winner'].append(pair_id)
        elif cell == 'max_payoff':
            groups['max_payoff', key, 'max_payoff'].append(pair_id)
        elif cell == FIXED_CHANCE:
            groups['fixed_chance', key, 'winner'].append(pair_id)
            groups['fixed_chance', key, 'chance_of_winning'].append(pair_id)
        elif not item['within_frame'] and site['role'] != 'a_span':
            frame = item['donor_frame']
            if item['within_frame_pair_id'] not in index or frame not in {'units', 'fraction'}:
                raise Blocked('Cross-frame design lacks its canonical companion')
            framed = {**condition, 'donor_frame': frame}
            frame_key = digest(framed)
            conditions[frame_key] = framed
            groups['cross_frame', frame_key, 'winner'].append(pair_id)
            groups['cross_frame_behavior', frame_key, 'winner'].append(pair_id)

    omissions = {}
    if site['role'] == 'a_span':
        omissions['step09.cross_frame'] = 'not_run_whole_line_alignment_unset'
    if not any(name == 'fixed_chance' for name, _, _ in groups):
        omissions['step09.fixed_chance'] = 'not_run_frozen_exploratory_pair_supply_empty'
    for required in ('cells', 'necessity', 'max_payoff'):
        if not any(name == required and primary_condition(conditions[key], gates) for name, key, _ in groups):
            raise Blocked(f'Frozen design needs primary {required} pairs')
    if site['role'] != 'a_span':
        for frame in ('units', 'fraction'):
            cells = {index[p]['cell'] for (name, key, _), ids in groups.items()
                     if name == 'cross_frame' and conditions[key]['donor_frame'] == frame
                     and primary_condition({k: v for k, v in conditions[key].items() if k != 'donor_frame'}, gates)
                     for p in ids}
            if cells != {1, 3}:
                raise Blocked(f'Frozen primary cross-frame design requires Cells 1 and 3 in {frame}')

    units = []
    for (name, key, target), ids in sorted(groups.items()):
        condition = conditions[key]
        scoped = {k: v for k, v in condition.items() if k != 'donor_frame'}
        scope = 'primary' if primary_condition(scoped, gates) else 'secondary'
        if name == 'fixed_chance':
            scope = 'exploratory'
            condition = {**condition, 'target': target}
        if name == 'cross_frame_behavior':
            controls = {'baseline': digest(['cross_frame_behavior', condition])}
        else:
            fit, null, randoms = control_bundle(winner, gates, target)
            rank = fit['job']['rank']
            controls = {'winner': fit['rotation_sha256'],
                        **{f'permuted:{i}': ref['rotation_sha256'] for i, ref in enumerate(null)},
                        **{f'random:{rank}:{item["seed"]}': digest(['random', winner['run_sha256'], site,
                                                                  str(rank), item['seed']]) for item in randoms}}
        units.extend({'step': 10 if name == 'necessity' else 9, 'measurement': name, 'condition': condition,
                      'control': control, 'instrument_sha256': sha, 'pair_ids': ids, 'analysis': scope}
                     for control, sha in controls.items())
    return units, omissions

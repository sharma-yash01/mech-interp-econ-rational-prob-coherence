"""Execute the predeclared Step 9 and Step 10 interventions."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.stimuli.fixed_chance import movement
from econ_interp.stage0.stimuli.job3_inputs import cues
from econ_interp.stage0.stimuli.pairs import predicted_gap
from econ_mechanistic.shared.interventions import positions
from econ_mechanistic.stage2a import followup_scores as scores
from econ_mechanistic.stage2a.scoring import ev_cell3_equivalence, swap_oriented
from econ_mechanistic.stage2a.step7 import stable_seed
from econ_mechanistic.stage2a.step8 import row_metadata


def patch_row(live, pair, site, module, target, *, resample=None):
    recipient, donor = pair['recipient'], pair['donor']
    original = live.baseline(recipient)
    swap = live.baseline(donor)
    patched = live.patch(recipient, donor if resample is None else resample, site, instrument=module)
    result = {**row_metadata(pair, target, live.revision), 'baseline_gap': float(original['gap']),
              'input_swap_gap': float(swap['gap']), 'patched_gap': float(patched['gap']),
              'valid_label_mass': float(patched['valid_mass'])}
    if not np.isfinite([result[key] for key in ('baseline_gap', 'input_swap_gap', 'patched_gap', 'valid_label_mass')]).all():
        raise Blocked('Nonfinite Stage 2a choice measurement')
    return result


def position_donors(pairs, site, seed):
    by_length = defaultdict(list)
    for pair in pairs:
        by_length[len(positions(pair['recipient'], site.role))].append(pair)
    donors = {}
    for group in by_length.values():
        order = sorted(group, key=lambda pair: (stable_seed(seed, pair['id']), pair['id']))
        for i, pair in enumerate(order):
            recipient = pair['recipient']
            other = next((candidate['recipient'] for candidate in [*order[i+1:], *order[:i]]
                          if candidate['recipient']['problem_id'] != recipient['problem_id']), None)
            if other is None:
                raise Blocked('Necessity needs another eligible problem at the matched position and span length')
            donors[pair['id']] = other
    return donors


def contrast_groups(units):
    result = defaultdict(list)
    for unit in units:
        result[unit['measurement'], digest(unit['condition']), unit['analysis']].append(unit)
    return result


def frame_agreement(rows, threshold):
    matches = defaultdict(list)
    for row in rows:
        matches[row['problem_id']].append(row['agrees'])
    if not matches:
        raise Blocked('Cross-frame behavior requires frozen paired menus')
    agreement = float(np.mean([np.mean(group) for group in matches.values()]))
    return {'behavioral_agreement': agreement, 'problems': len(matches),
            'pass': agreement >= threshold}


@dataclass
class Followup:
    runner: object
    kernel: object
    site: object
    load_pairs: object
    instrument: object
    fits: dict
    baseline: dict
    winner_target: str
    behavioral_target: str
    gates: dict
    seed: int

    def measure(self, unit):
        measurement = unit['measurement']
        pairs = list(self.load_pairs(unit))
        if [pair['id'] for pair in pairs] != unit['pair_ids']:
            raise Blocked('Measurement did not load the exact frozen pairs')
        if measurement == 'cross_frame_behavior':
            rows = []
            for pair in pairs:
                across = float(self.kernel.baseline(pair['donor'])['gap'])
                within = float(self.kernel.baseline(pair['within_donor'])['gap'])
                if not np.isfinite([across, within]).all():
                    raise Blocked('Nonfinite cross-frame base choice')
                rows.append({'problem_id': pair['recipient']['problem_id'],
                             'agrees': (across > 0 and within > 0) or (across < 0 and within < 0)})
            return rows
        module = self.instrument(unit)
        target = 'ev' if measurement == 'fixed_chance' else (
            'max_payoff' if measurement == 'max_payoff' else self.winner_target)
        donors = position_donors(pairs, self.site, self.seed) if measurement == 'necessity' else {}
        result = []
        for pair in pairs:
            menu, swapped = pair['target_menu'], pair['donor_a']
            if measurement == 'max_payoff':
                a, b = (Lottery.from_dict(item) for item in (menu['a'], swapped))
                if cues(a)[:2] != cues(b)[:2] or cues(a)[2] == cues(b)[2]:
                    raise Blocked('Maximum-payoff positive control must change maximum payoff alone among the priority cues')
            if measurement == 'fixed_chance':
                movement(menu['a'], swapped)
            observed = patch_row(self.kernel, pair, self.site, module, target, resample=donors.get(pair['id']))
            if measurement == 'cross_frame':
                donor = pair['within_donor']
                within = self.kernel.patch(pair['recipient'], donor, self.site, instrument=module)
                observed.update(within_gap=float(within['gap']),
                                within_swap_gap=float(self.kernel.baseline(donor)['gap']),
                                within_valid_label_mass=float(within['valid_mass']))
            if measurement == 'necessity':
                observed.update(position_gap=self.baseline['mean_gap_by_listing_position'][str(pair['a_first_sign'])],
                                fitted_gap=predicted_gap(menu, self.fits[self.behavioral_target], self.gates))
            result.append(observed)
        return result

    def behavior(self, units):
        result = {}
        for unit in units:
            if unit['measurement'] == 'cross_frame_behavior':
                items = self.runner.execute(unit, lambda: self.measure(unit))
                result[digest(unit['condition'])] = frame_agreement(
                    items, self.gates['cross_frame']['behavioral_agreement_min'])
        return result

    def prepare(self, units, *, index=0, count=1):
        behavior = self.behavior(units)
        wanted = [unit for unit in units if unit['measurement'] != 'cross_frame_behavior'
                  and (unit['measurement'] != 'cross_frame' or behavior[digest(unit['condition'])]['pass'])]
        for unit in wanted[index::count]:
            self.runner.execute(unit, lambda: self.measure(unit))

    def execute(self, units):
        behavior = self.behavior(units)
        measured, skipped = {}, {}
        for unit in units:
            name = unit['measurement']
            if name == 'cross_frame_behavior':
                continue
            if name == 'cross_frame':
                record = behavior.get(digest(unit['condition']))
                if record is None:
                    raise Blocked('Cross-frame transfer requires its paired clean behavior unit')
                if not record['pass']:
                    skipped[digest(unit)] = 'behavioral_agreement_failed'
                    continue
            measured[digest(unit)] = self.runner.execute(unit, lambda: self.measure(unit))
        return measured, skipped, behavior


def summarize(units, rows, behavior, degradation, gates, seed, *, ev_cell3=False):
    settings = gates['bootstrap']['gate_B'], seed
    reports = []
    for (name, key, scope), instruments in contrast_groups(units).items():
        item = {'measurement': name, 'condition': instruments[0]['condition'], 'analysis': scope}
        if name == 'cross_frame_behavior':
            continue
        if name == 'cross_frame':
            item.update(behavior[key])
            if not behavior[key]['pass']:
                reports.append({**item, 'decision': 'UNRESOLVED', 'branch': 'behavioral_frame_difference'})
                continue

        by_control = {u['control']: rows[digest(u)] for u in instruments}
        winner = next(u for u in instruments if u['control'] == 'winner')
        observed = by_control.pop('winner')
        check = degradation(winner, observed)
        if name == 'cells':
            cell_reports = {}
            by_cell = {cell: [row for row in observed if row['cell'] == cell] for cell in (1, 2, 3, 4)}
            for cell, data in by_cell.items():
                controls = {control: [row for row in values if row['cell'] == cell]
                            for control, values in by_control.items()}
                if cell == 3 and ev_cell3:
                    result = ev_cell3_equivalence(data, gates['cells']['cell2'], repetitions=settings[0], seed=seed)
                    causal = scores.causal(swap_oriented(data), {key: swap_oriented(group)
                                                                  for key, group in controls.items()},
                                           gates, settings, check)
                else:
                    causal = scores.causal(data, controls, gates, settings, check)
                    result = scores.cell_result(cell, data, causal, gates['cells'][f'cell{cell}'], settings)
                cell_reports[str(cell)] = {**result, 'causal': causal}
            item.update(cells=cell_reports, ratio=scores.cell_ratio(by_cell[1], by_cell[2], gates, settings))
        else:
            causal = scores.causal(observed, by_control, gates, settings, check)
            item['causal'] = causal
            if name == 'necessity':
                item.update(scores.necessity(observed, by_control, gates, settings))
            elif name == 'cross_frame':
                compared = scores.cross_frame(observed, gates, settings)
                within = lambda data: [{**row, 'patched_gap': row['within_gap'],
                                         'input_swap_gap': row['within_swap_gap']} for row in data]
                item.update(compared, within_frame_causal=scores.causal(
                    within(observed), {control: within(group) for control, group in by_control.items()},
                    gates, settings, check))
        reports.append(item)
    return reports

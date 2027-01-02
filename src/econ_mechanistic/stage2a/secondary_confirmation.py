"""Run and score the secondary part of a model's single sealed inventory."""

from collections import defaultdict
import math

import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_mechanistic.shared.causal_reporting import summarize
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a import transfer
from econ_mechanistic.stage2a.multiplicity import bootstrap_p, holm
from econ_mechanistic.stage2a.scoring import effects, recovery, swap_oriented
from econ_mechanistic.stage2a.secondary_plan import VALUE_PAIRS, is_secondary
from econ_mechanistic.stage2a.secondary_values import TARGETS


PENDING = {'decision': 'UNRESOLVED', 'reason': 'pending_step10'}


class SecondaryConfirmation:
    def __init__(self, runner, kernel, units, *, load_pairs, instrument, entries, gates, seed, rules, approved):
        self.runner, self.kernel, self.units = runner, kernel, [u for u in units if is_secondary(u)]
        self.load_pairs, self.instrument = load_pairs, instrument
        self.entries, self.gates, self.seed = entries, gates, seed
        self.rules, self.approved = rules, approved
        self.repetitions = gates['bootstrap']['gate_B']
        self.percentile = gates['das']['permuted_percentile']

    def _measure(self, unit, floor):
        site, module = Site(**unit['site']), None if floor is None else self.instrument(unit)
        rows = []
        for pair in self.load_pairs(unit):
            recipient, donor = pair['recipient'], pair['donor']
            patched = self.kernel.patch(recipient, donor, site, instrument=module)
            row = {'pair_id': pair['id'], 'patched_gap': float(patched['gap']),
                   'valid_label_mass': float(patched['valid_mass'])}
            if floor is None:
                menu = pair['target_menu']
                row.update(baseline_gap=float(self.kernel.baseline(recipient)['gap']),
                           input_swap_gap=float(self.kernel.baseline(donor)['gap']),
                           cluster_id=pair['cluster_id'], b_type=pair['b_type'], cell=pair['cell'],
                           split=unit['split'], model_revision=self.kernel.revision,
                           a_first_sign=menu['a_first_sign'], a_label_sign=menu['a_label_sign'],
                           targets={name: dict(value) for name, value in pair['targets'].items()})
            if not all(math.isfinite(value) for value in row.values() if type(value) is float):
                raise Blocked('Nonfinite secondary measurement')
            rows.append(row)
        if [row['pair_id'] for row in rows] != unit['pair_ids']:
            raise Blocked('Secondary measurement did not load the exact frozen pairs')
        return rows

    def groups(self):
        result = defaultdict(list)
        for unit in self.units:
            result[digest(unit['condition'])].append(unit)
        return list(result.values())

    def floors(self, units):
        """Measure every whole-site floor in one pool, oriented by the measured input swap."""
        result = {}
        for unit in units:
            if unit['control'] != 'whole_site':
                continue
            rows = self.runner.execute(unit, lambda: self._measure(unit, None))
            ratio = recovery([{**row, 'cell': None} for row in swap_oriented(rows)], repetitions=self.repetitions, seed=self.seed)
            limits, value = self.gates['bottleneck']['full_site_floor'], ratio['estimate']
            decision = ('UNRESOLVED' if value is None else 'PASS' if value >= limits['pass_min'] else
                        'FAIL' if value < limits['bypass_below'] else 'BETWEEN')
            result[digest(unit['site'])] = {'site': unit['site'], 'rows': rows, 'unit': unit,
                                            'report': {**ratio, 'decision': decision}}
        return result

    def eligible(self, units, floors):
        """A failed floor stops every instrument at that site. Comparators need one open site in the pool."""
        opened = {key for key, item in floors.items() if item['report']['decision'] == 'PASS'}
        wanted = []
        for unit in units:
            if unit['control'] == 'whole_site':
                continue
            reference = unit['control'].startswith('reference:')
            if (opened if reference else digest(unit['site']) in opened):
                wanted.append(unit)
        return wanted

    def open_floors(self):
        for units in self.groups():
            self.floors(units)

    def prepare(self, *, index=0, count=1):
        """Claim and measure this worker's share. Each unit still has exactly one ledger claim."""
        for units in self.groups():
            floors = self.floors(units)
            rows = next(iter(floors.values()))['rows']
            for position, unit in enumerate(self.eligible(units, floors)):
                if position % count == index:
                    self.runner.execute(unit, lambda: self._measure(unit, rows))

    def execute(self):
        reports, skipped = [], {}
        for units in self.groups():
            floors = self.floors(units)
            rows = next(iter(floors.values()))['rows']
            measured = {}
            wanted = self.eligible(units, floors)
            for unit in wanted:
                measured[unit['control'], digest(unit['site'])] = self.runner.execute(
                    unit, lambda: self._measure(unit, rows))
            done = {digest(unit) for unit in wanted}
            skipped.update({digest(unit): 'full_site_floor_did_not_pass' for unit in units
                            if unit['control'] != 'whole_site' and digest(unit) not in done})
            reports.append(self._report(units[0]['condition'], floors, measured))
        return {'pools': reports, 'skipped': skipped, **self._conclude(reports)}

    def _report(self, condition, floors, measured):
        pool, entrants = condition['pool'], {}
        for name, entry in sorted(self.entries.items()):
            if pool not in entry['pools']:
                continue
            key = digest(entry['fit']['job']['site'])
            floor = floors[key]
            if floor['report']['decision'] != 'PASS':
                entrants[name] = {'decision': 'UNRESOLVED', 'reason': 'full_site_floor_did_not_pass'}
                continue
            rows = floor['rows']
            own = measured[f'{name}:winner', key]
            nulls = [measured[f'{name}:permuted:{i}', key] for i in range(len(entry['permuted']))]
            random = [items for (control, site), items in measured.items()
                      if control.startswith('random:') and site == key]
            if entry['role'] == 'transfer':
                entrants[name] = self._transfer(rows, own, nulls, random)
            else:
                entrants[name] = self._value(name, entry, rows, own, nulls, random, measured)
        return {'condition': condition, 'floors': [{'site': item['site'], **item['report']} for item in floors.values()],
                'entrants': entrants}

    def _transfer(self, rows, own, nulls, random):
        def change(items):
            return [item['patched_gap']-row['baseline_gap'] for item, row in zip(items, rows, strict=True)]

        scored = [{**row, 'input_swap_change': row['input_swap_gap']-row['baseline_gap'],
                   'full_state_change': row['patched_gap']-row['baseline_gap']} for row in rows]
        return transfer.direction_report(scored, change(own), list(map(change, nulls)), list(map(change, random)),
                                         self.rules['transfer'], repetitions=self.repetitions, seed=self.seed)

    def _value(self, name, entry, rows, own, nulls, random, measured):
        formula = name if name in TARGETS else None

        def observed(items, target=formula):
            merged = []
            for row, item in zip(rows, items, strict=True):
                swap = row['input_swap_gap']-row['baseline_gap']
                prediction = row['targets'][target] if target else {
                    'predicted_change': swap, 'base_p_a': float(row['baseline_gap'] > 0),
                    'p_a': float(row['input_swap_gap'] > 0)}
                # Cell 2 otherwise takes its orientation from maximum payoff, which is not this target.
                merged.append({**{k: v for k, v in row.items() if k != 'targets'}, **item, 'cell': None,
                               'design_cell': row['cell'], 'predicted_change': prediction['predicted_change'],
                               'ia': int((item['patched_gap'] > 0) == (prediction['p_a'] > .5)),
                               'error': abs(item['patched_gap']-row['baseline_gap']-prediction['predicted_change'])})
            return merged

        def mean_effect(items):
            return float(np.mean(effects(items)[0]))

        winner, shuffled, matched = observed(own), list(map(observed, nulls)), list(map(observed, random))
        ia = [float(np.mean([row['ia'] for row in items])) for items in (winner, *shuffled, *matched)]
        count = len(shuffled)
        limits = {'shuffled': float(np.percentile(ia[1:1+count], self.percentile)),
                  'random': float(np.percentile(ia[1+count:], self.percentile))}
        report = {'role': entry['role'], 'decision': 'UNRESOLVED', 'n': len(rows), 'raw_ia': ia[0], 'ia_p95': limits,
                  'beats_shuffled': ia[0] > limits['shuffled'], 'beats_random': ia[0] > limits['random'],
                  'by_cell': {str(cell): {'n': len(items), 'predicted': float(np.mean([r['predicted_change'] for r in items])),
                                          'measured': float(np.mean([r['patched_gap']-r['baseline_gap'] for r in items]))}
                              for cell in sorted({r['design_cell'] for r in winner}, key=str)
                              for items in [[r for r in winner if r['design_cell'] == cell]]},
                  'by_label': {str(sign): mean_effect(items) for sign in (-1, 1)
                               for items in [[r for r in winner if r['a_label_sign'] == sign]] if items}}
        if len({row['cluster_id'] for row in rows}) < 2:
            return {**report, 'reason': 'insufficient_clusters'}
        report['causal'] = summarize(winner, permuted_statistics=list(map(mean_effect, shuffled)),
                                     random_statistics=list(map(mean_effect, matched)), degradation=PENDING,
                                     repetitions=self.repetitions, seed=self.seed, stratify=True,
                                     permuted_percentile=self.percentile)
        if 'comparator' in entry:
            ref = entry['comparator']['fit']
            baseline = observed(measured[f"reference:{ref['rotation_sha256'][:16]}", digest(ref['job']['site'])],
                                ref['job']['target'])
            advantage = [a['error']-b['error'] for a, b in zip(baseline, winner, strict=True)]
            report['comparison'] = {
                'role': entry['comparator']['role'], 'target': ref['job']['target'],
                'prediction_error': float(np.mean([row['error'] for row in winner])),
                'reference_error': float(np.mean([row['error'] for row in baseline])),
                'p': bootstrap_p(advantage, rows, repetitions=self.repetitions, seed=self.seed),
                **{key: value for key, value in interval(advantage, rows, repetitions=self.repetitions, level=.95,
                                                         seed=self.seed, stratify=True).items() if key in {'mean', 'ci'}}}
        report['decision'] = 'PASS' if report['beats_shuffled'] and report['beats_random'] else 'FAIL'
        return report

    def _conclude(self, reports):
        """Holm uses the primary presentation only. Other pools are reported beside it."""
        primary = next(item for item in reports if item['condition']['pool'] == 'cells')['entrants']
        directions = {}
        for item in reports:
            for name, report in item['entrants'].items():
                if name.startswith('transfer_'):
                    directions[name.removeprefix('transfer_')] = {'p': None, **report}
        moved = (transfer.conclude(directions, approved=self.approved) if set(directions) == {'payoff', 'chance'}
                 else {'decision': 'UNRESOLVED', 'reason': 'missing_direction', 'p': None})
        p = {name: primary.get(name, {}).get('comparison', {}).get('p') for name in TARGETS}
        rule = self.rules['multiplicity']
        table = holm({**p, 'transfer': moved['p']}, alpha=rule['familywise_alpha'])
        targets = {}
        for name in TARGETS:
            report = primary.get(name)
            if report is None:
                targets[name] = {'decision': 'NOT_ENTERED'}
                continue
            comparison = report.get('comparison', {})
            targets[name] = {'control_decision': report['decision'],
                             'predicts_better_than_reference': bool(table[name]['reject'] and comparison.get('mean', 0) > 0)}
        return {'targets': targets, 'transfer': moved, 'value_separating_pool': VALUE_PAIRS,
                'multiplicity': {'method': rule['method'], 'familywise_alpha': rule['familywise_alpha'],
                                 'scope': rule['scope'], 'comparisons': table}}


def damage_units(units, entries):
    """One damage check per traced instrument. Shuffled, random and comparator rows are controls."""
    names = {f'{name}:winner' for name in entries}
    return [unit for unit in units if is_secondary(unit) and unit['control'] in names]


def with_damage(result, checks):
    """Attach Step 10 damage results. A target needs its controls and every damage check to pass."""
    import copy

    final = copy.deepcopy(result)
    by_name = defaultdict(list)
    for item in checks:
        by_name[item['entry']].append(item['result'])
        for pool in final['pools']:
            report = pool['entrants'].get(item['entry'], {})
            if pool['condition'] == item['condition']:
                report['degradation'] = item['result']
                if 'causal' in report:
                    report['causal']['degradation'] = item['result']
    final['degradation'] = {}
    for name, items in by_name.items():
        decisions = {item['decision'] for item in items}
        final['degradation'][name] = ('FAIL' if 'FAIL' in decisions else 'PASS' if decisions == {'PASS'} else 'UNRESOLVED')
    for name, item in final['targets'].items():
        if item.get('decision') == 'NOT_ENTERED':
            continue
        states = {item['control_decision'], final['degradation'].get(name, 'UNRESOLVED')}
        item['decision'] = 'FAIL' if 'FAIL' in states else 'PASS' if states == {'PASS'} else 'UNRESOLVED'
    checks = {final['degradation'].get(f'transfer_{pool}', 'UNRESOLVED') for pool in ('payoff', 'chance')}
    if final['transfer']['decision'] == 'PASS' and checks != {'PASS'}:
        final['transfer'] = {**final['transfer'], 'decision': 'FAIL' if 'FAIL' in checks else 'UNRESOLVED',
                             'before_damage_check': 'PASS'}
    return final

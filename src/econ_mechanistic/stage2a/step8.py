"""Step 8 execution shared by study confirmation and validation rehearsal."""
from collections import defaultdict
import math

import numpy as np

from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.guards import Blocked
from econ_interp.shared.lotteries import Lottery
from econ_mechanistic.shared.causal_reporting import summarize
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a.confirmation_audit import content_audit, rank_identity
from econ_mechanistic.stage2a.scoring import effects, ev_cell3_equivalence, recovery, swap_oriented
from econ_mechanistic.stage2a.secondary_plan import is_secondary


def row_metadata(pair, target, revision):
    recipient = pair['recipient']
    maximums = [max(x for _, x in Lottery.from_dict(item).outcomes)
                for item in (pair['target_menu']['a'], pair['donor_a'])]
    return {'pair_id': pair['id'], 'cluster_id': pair['cluster_id'], 'b_type': pair['b_type'],
            'cell': pair['cell'], 'split': recipient['split'], 'model_revision': revision,
            'predicted_change': pair['targets'][target]['predicted_change'],
            'max_payoff_change': float(maximums[1]-maximums[0])}


class Confirmation:
    def __init__(self, runner, kernel, units, *, load_pairs, instrument, audit_projection,
                 target, site, last_layer, gates, seed, degradation, on_floor=None, ev_cell3=False):
        self.runner, self.kernel = runner, kernel
        self.units = [u for u in units if u['step'] == 8 and not is_secondary(u)]
        self.load_pairs, self.instrument = load_pairs, instrument
        self.audit_projection = audit_projection
        self.target, self.site, self.gates = target, site, gates
        self.ev_cell3 = ev_cell3 and target == 'ev'
        self.seed, self.degradation, self.on_floor = seed, degradation, on_floor
        self.repetitions = gates['bootstrap']['gate_B']
        prefix, start_layer = site.module.rsplit('.', 1)
        self.layer_span = [Site(f'{prefix}.{layer}', site.role) for layer in range(int(start_layer), last_layer+1)]

    def _measure(self, unit, floor):
        measurement = unit['measurement']
        instrument = None if measurement == 'floor' else self.instrument(unit)
        rows = []
        for pair in self.load_pairs(unit):
            recipient, donor = pair['recipient'], pair['donor']
            if measurement == 'floor':
                base, swap = (float(self.kernel.baseline(row)['gap']) for row in (recipient, donor))
                metadata = row_metadata(pair, self.target, self.kernel.revision)
                metadata.update(baseline_gap=base, input_swap_gap=swap)
            else:
                metadata = floor[pair['id']]
                base, swap = metadata['baseline_gap'], metadata['input_swap_gap']
            prediction = pair['targets'][self.target]
            if not math.isfinite(base) or not math.isfinite(swap):
                raise Blocked('Invalid baseline or input-swap logit gap')
            if measurement.startswith('reverse'):
                direction = np.sign(metadata['max_payoff_change'] if pair['cell'] == 2 else metadata['predicted_change'])
                if direction*(swap-base) < self.gates['bottleneck']['reverse_interchange']['qualifying_input_swap_min']:
                    continue
                sites = self.layer_span if measurement == 'reverse_span' else [self.site]
                result = self.kernel.reverse_interchange(recipient, donor, sites, instrument)
                gap = float(result['gap'])
                if not math.isfinite(gap):
                    raise Blocked('Invalid reverse-interchange logit gap')
                rows.append({**metadata, 'recovery': (gap-swap)/(base-swap),
                             'valid_label_mass': float(result['valid_mass']) if 'valid_mass' in result else None,
                             'baseline_gap': swap, 'input_swap_gap': base, 'patched_gap': gap,
                             'predicted_change': -metadata['predicted_change'],
                             'max_payoff_change': -metadata['max_payoff_change']})
            elif measurement in {'rank_identity', 'content_audit'}:
                audit = self.audit_projection(pair, instrument, measurement)
                if audit is not None:
                    rows.append({**metadata, **audit})
            else:
                result = self.kernel.patch(recipient, donor, self.site, instrument=instrument)
                patched, mass = float(result['gap']), float(result['valid_mass'])
                if not np.isfinite([patched, mass]).all():
                    raise Blocked('Invalid patched gap or valid-label mass')
                rows.append({**metadata, 'patched_gap': patched, 'valid_label_mass': mass,
                             'story': (base > 0) == (prediction['base_p_a'] > .5),
                             'ia': int((patched > 0) == (prediction['p_a'] > .5)),
                             'no_patch_ia': int((base > 0) == (prediction['p_a'] > .5))})
        return rows

    def groups(self):
        groups = defaultdict(list)
        for unit in self.units:
            groups[tuple(unit['condition'][k] for k in ('template', 'frame', 'a_first_sign'))].append(unit)
        return list(groups.values())

    def open_floors(self):
        limit = self.gates['bottleneck']['full_site_floor']['pass_min']
        for first, *_ in self.groups():
            rows = self.runner.execute(first, lambda: self._measure(first, None))
            value = recovery(rows, repetitions=self.repetitions, seed=self.seed)['estimate']
            if first['analysis'] == 'primary' and (value is None or value < limit):
                return

    def prepare(self, *, index=0, count=1):
        """Measure this worker's share after each floor. `execute` then reads the committed results."""
        limit = self.gates['bottleneck']['full_site_floor']['pass_min']
        for first, *rest in self.groups():
            floor = self.runner.execute(first, lambda: self._measure(first, None))
            value = recovery(floor, repetitions=self.repetitions, seed=self.seed)['estimate']
            if value is None or value < limit:
                if first['analysis'] == 'primary':
                    return
                continue
            by_pair = {row['pair_id']: row for row in floor}
            for position, unit in enumerate(rest):
                if position % count == index:
                    self.runner.execute(unit, lambda: self._measure(unit, by_pair))

    def execute(self):
        results = []
        for units in self.groups():
            first, *rest = units
            if first['measurement'] != 'floor':
                raise Blocked('Full-site floor must precede rank access')
            floor = self.runner.execute(first, lambda: self._measure(first, None))
            ratio = recovery(floor, repetitions=self.repetitions, seed=self.seed)
            thresholds = self.gates['bottleneck']['full_site_floor']
            value = ratio['estimate']
            status = ('UNRESOLVED' if value is None else 'PASS' if value >= thresholds['pass_min'] else
                      'FAIL' if value < thresholds['bypass_below'] else 'BETWEEN')
            report = {'condition': first['condition'], 'analysis': first['analysis'],
                      'floor': {**ratio, 'decision': status}, 'ranks_read': False}
            if self.site.role == 'answer_position':
                report['floor_note'] = 'A late answer-token whole-state swap approaches 1 by construction.'
            results.append(report)
            if self.on_floor is not None:
                self.on_floor(first, report)
            if status != 'PASS':
                if first['analysis'] == 'primary':
                    break
                continue
            by_pair = {row['pair_id']: row for row in floor}
            measurements = {}
            for unit in rest:
                key = (unit['measurement'], unit['control'])
                measurements[key] = self.runner.execute(unit, lambda: self._measure(unit, by_pair))
            report.update(self._report(floor, measurements), ranks_read=True)
        return results

    def _report(self, floor, measurements):
        ranks = {control.split(':')[1]: rows for (kind, control), rows in measurements.items()
                 if kind == 'rank' and control.startswith('rank:')}
        chosen = next(u for u in self.units if u['measurement'] == 'reverse_span' and u['control'] == 'winner')
        winner_rank = next(u['control'].split(':')[1] for u in self.units if
                           u['measurement'] == 'rank' and u['control'].startswith('rank:')
                           and u['instrument_sha256'] == chosen['instrument_sha256'])
        winner = ranks[winner_rank]
        permuted = [rows for (kind, control), rows in measurements.items()
                    if kind == 'rank' and control.startswith('permuted:')]
        random = [rows for (kind, control), rows in measurements.items()
                  if kind == 'rank' and control.startswith(f'random:{winner_rank}:')]
        percentile = self.gates['das']['permuted_percentile']

        def ia(rows):
            story = [r for r in rows if r['story']]
            return {'n_story': len(story), 'n': len(rows),
                    'raw': float(np.mean([r['ia'] for r in story])) if story else None,
                    'adjusted': float(np.mean([r['ia']-r['no_patch_ia'] for r in story])) if story else None}

        rank_ia = {rank: ia(rows) for rank, rows in ranks.items()}
        nulls = [ia(rows)['raw'] for rows in permuted]
        full = ia(floor)
        observed = rank_ia[winner_rank]['raw']
        p95 = float(np.percentile(nulls, percentile)) if nulls and None not in nulls else None
        per_decision = ('UNRESOLVED' if observed is None or p95 is None else
                        'PASS' if observed > p95 else 'FAIL')
        limits = self.gates['bottleneck']['rank1']
        r1, r4, r8 = (rank_ia[rank]['raw'] for rank in ('1', '4', '8'))
        rank_decision = 'UNRESOLVED'
        if None not in (full['raw'], r1, r4, r8):
            checks = (r1 >= limits['ratio_to_full_site_min']*full['raw'] and
                      r8-r1 <= limits['rank8_minus_rank1_max'])
            rank_decision = 'PASS' if checks and per_decision == 'PASS' and r1 > p95 else 'UNRESOLVED'

        reverse = {}
        limits = self.gates['bottleneck']['reverse_interchange']
        for name in ('reverse_span', 'reverse_single'):
            rows = measurements[name, 'winner']
            stats = {'mean': None, 'ci': None}
            if len({r['cluster_id'] for r in rows}) >= 2:
                stats = interval([r['recovery'] for r in rows], rows, repetitions=self.repetitions, level=.95,
                                 seed=self.seed, stratify=True)
                null = [items for (kind, control), items in measurements.items()
                        if kind == name and control.startswith('permuted:')]
                controls = [items for (kind, control), items in measurements.items()
                            if kind == name and control.startswith('random:')]
                null_means = [float(np.mean([r['recovery'] for r in items])) for items in null]
                stats['permuted_recovery_p95'] = float(np.percentile(null_means, percentile))
                stats['causal'] = self._causal(rows, null, controls, percentile)
            reverse[name] = stats
        span = reverse['reverse_span']
        reverse_decision = 'UNRESOLVED'
        if span['mean'] is not None:
            if span['mean'] >= limits['pass_mean_min'] and span['ci'][0] > limits['pass_ci_lower_gt']:
                if (per_decision == 'PASS' and span['mean'] > span['permuted_recovery_p95']
                        and span['causal']['above_permuted_DAS_p95']):
                    reverse_decision = 'PASS'
            elif span['mean'] <= limits['fail_max']:
                reverse_decision = 'FAIL'
            elif span['ci'][0] > limits['fail_max'] and span['ci'][1] < limits['pass_mean_min']:
                reverse_decision = 'BETWEEN'
        single = reverse['reverse_single']['mean']
        reverse.update(decision=reverse_decision, self_repair_gap=span['mean']-single
                       if span['mean'] is not None and single is not None else None)

        audit_key = 'rank_identity' if winner_rank == '1' else 'content_audit'
        audit = rank_identity if winner_rank == '1' else content_audit
        audit_results = audit(measurements[audit_key, 'winner'],
                              self.gates['bottleneck']['rank1_identity' if winner_rank == '1' else audit_key],
                              repetitions=self.repetitions, seed=self.seed)
        if audit_results['decision'] == 'PASS' and per_decision != 'PASS':
            audit_results['decision'] = 'UNRESOLVED'
        if None not in (r1, r4) and r4-r1 > self.gates['bottleneck']['rank1']['cue_rank4_minus_rank1_gt']:
            if audit_key == 'content_audit' and audit_results['decision'] == 'FAIL':
                rank_decision = 'FAIL'

        limits = self.gates['bottleneck']['input_swap_reference']
        cells = {}
        ev_cell3 = {}
        for cell in (1, 3):
            def subset(rows):
                return [r for r in rows if r['cell'] == cell]

            rows = subset(winner)
            ratio = recovery(rows, repetitions=self.repetitions, seed=self.seed)
            value = ratio['estimate']
            decision = ('UNRESOLVED' if value is None else 'FAIL' if value < limits['fail_below'] else
                        'PASS' if value >= limits['pass_min'] and per_decision == 'PASS' else 'BETWEEN')
            cells[str(cell)] = {**ratio, 'decision': decision}
            if len({r['cluster_id'] for r in rows}) >= 2:
                cells[str(cell)]['causal'] = self._causal(rows, list(map(subset, permuted)),
                                                         list(map(subset, random)), percentile)
                if decision == 'PASS' and not cells[str(cell)]['causal']['above_permuted_DAS_p95']:
                    cells[str(cell)]['decision'] = 'UNRESOLVED'
            if cell == 3 and self.ev_cell3:
                equivalents = ev_cell3_equivalence(rows, self.gates['cells']['cell2'],
                                                    repetitions=self.repetitions, seed=self.seed)
                oriented = swap_oriented(rows)
                if len({row['cluster_id'] for row in rows}) >= 2:
                    equivalents['causal'] = self._causal(oriented,
                        [swap_oriented(subset(group)) for group in permuted],
                        [swap_oriented(subset(group)) for group in random], percentile)
                ev_cell3 = {'ev_cell3_equivalence': equivalents, 'exploratory_ev_cell3_swap_oriented': {
                    'analysis': 'exploratory', **recovery(oriented, repetitions=self.repetitions, seed=self.seed)}}
        causal = self._causal(winner, permuted, random, percentile)
        floor_causal = self._causal(floor, permuted, random, percentile)
        return {'full_site_ia': full, 'rank_ia': rank_ia, 'rank1_decision': rank_decision,
                'permuted': {'observed': observed, 'p95': p95, 'statistics': nulls, 'decision': per_decision},
                'random_ia': {control: ia(rows) for (kind, control), rows in measurements.items()
                              if kind == 'rank' and control.startswith('random:')},
                'reverse': reverse, audit_key: audit_results, 'input_swap_reference': cells,
                'degradation': self.degradation, 'causal': causal, 'floor_causal': floor_causal, **ev_cell3}


    def _causal(self, rows, permuted, random, percentile):
        if len({r['cluster_id'] for r in rows}) < 2:
            return None
        return summarize(rows, permuted_statistics=[float(np.mean(effects(x)[0])) for x in permuted],
                         random_statistics=[float(np.mean(effects(x)[0])) for x in random],
                         degradation=self.degradation, repetitions=self.repetitions, seed=self.seed,
                         stratify=True, permuted_percentile=percentile)

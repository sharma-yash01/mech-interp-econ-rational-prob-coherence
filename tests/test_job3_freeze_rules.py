"""Chat A freeze rules on planted fixtures: secondary tests, transfer, K15, shuffles, spans, damage and sharding."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, FOUR_JOB_RUN, execution_scope, no_go
from econ_interp.shared.io import digest, write_json
from econ_interp.stage0.stimuli.transfer_pairs import CELLS, POOLS
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.shared.job3_acceptance import options
from econ_mechanistic.shared.measurements import MeasurementRunner, require_unit
from econ_mechanistic.shared.shards import Shards
from econ_mechanistic.shared.study_job3 import FREEZE_RULES
from econ_mechanistic.stage2a import own_choice, secondary_plan, transfer
from econ_mechanistic.stage2a.confirmation_plan import index_pairs
from econ_mechanistic.stage2a.degradation import Degradation, combine
from econ_mechanistic.stage2a.fit_queue import FitQueue
from econ_mechanistic.stage2a.multiplicity import FAMILY, holm
from econ_mechanistic.stage2a.scoring import ev_cell3_equivalence
from econ_mechanistic.stage2a.secondary_confirmation import SecondaryConfirmation, damage_units, with_damage
from econ_mechanistic.stage2a.secondary_values import TARGETS, comparator
from econ_mechanistic.stage2a.step7 import SerialFits
from econ_mechanistic.stage2a.targets import own_choice_permutation
from test_job3_step7 import planted_kernel
from test_job3_step8 import design
from test_mechanistic_kernels import TinyModel


ROOT = Path(__file__).resolve().parents[1]
RULES = parse_data((ROOT/FREEZE_RULES).read_bytes())['instructions']
GATES = parse_data((ROOT/'config/gates.yaml').read_bytes())
SPEC = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
SPAN = Site('model.layers.0', 'a_span')


def shard_job(folder, *, devices, shard=None, fail=False):
    """Each unit is one exclusive file, like a ledger claim. Runs again inside spawned workers."""
    folder = Path(folder)

    def claim(name):
        (folder/name).open('x').close()

    def prepare(*, index, count):
        if fail and index:
            raise RuntimeError('planted worker failure')
        for unit in range(index, 7, count):
            claim(f'unit-{unit}')

    return Shards(shard_job, (str(folder),), devices, shard).split(lambda: claim('floor'), prepare)


def failing_job(folder, *, devices, shard=None):
    if shard:
        raise RuntimeError('planted worker failure')
    return Shards(failing_job, (folder,), devices, shard).split(lambda: None, lambda **_: None)


class Statistics(unittest.TestCase):
    def test_holm_counts_a_missing_comparison_as_one(self):
        p = dict(zip(FAMILY, (.01, .02, .04, None), strict=True))
        table = holm(p, alpha=.05)
        np.testing.assert_allclose([table[name]['p_holm'] for name in FAMILY], [.04, .06, .08, 1.])
        self.assertEqual([table[name]['reject'] for name in FAMILY], [True, False, False, False])
        with self.assertRaises(Blocked):
            holm({'transfer': .01}, alpha=.05)

    def test_reference_without_a_main_winner_is_the_ev_fit_at_that_site(self):
        grid = [{'job': {'kind': 'grid', 'target': target, 'rank': rank, 'site': vars(SPAN)}, 'name': f'{target}-{rank}'}
                for target in ('ev', 'max_payoff') for rank in (1, 2)]
        self.assertEqual(comparator({'grid': grid}, SPAN), ('ev_reference', grid[0]))
        self.assertEqual(comparator({'grid': grid, 'replay': {'winner': grid[3]}}, SPAN), ('primary_winner', grid[3]))
        with self.assertRaises(Blocked):
            comparator({'grid': grid}, Site('model.layers.1', 'a_span'))

    def test_k15_tests_the_patch_against_the_ev_prediction(self):
        limits = GATES['cells']['cell2']

        def judge(patch):
            rows = [{'cluster_id': str(i), 'b_type': 'risky', 'cell': 3, 'baseline_gap': 0., 'input_swap_gap': sign,
                     'patched_gap': sign*patch, 'predicted_change': sign*.4} for i in range(12) for sign in [(-1.)**i]]
            return ev_cell3_equivalence(rows, limits, repetitions=50, seed=1)

        match = judge(.4)
        self.assertEqual((match['decision'], match['zero_centered']['decision']), ('PASS', 'FAIL'))
        self.assertAlmostEqual(match['predicted_mean'], .4)
        still = judge(0.)
        self.assertEqual((still['decision'], still['zero_centered']['decision']), ('FAIL', 'PASS'))

    def test_own_choice_shuffle_stays_in_presentation_and_leaves_the_problem(self):
        pairs = [{'id': f'{problem}-{order}-{k}', 'recipient': {'problem_id': str(problem)},
                  'target_menu': {'template': 'canonical', 'frame': 'canonical', 'a_first_sign': order, 'a_label_sign': 1,
                                  'b_type': 'risky'},
                  'targets': {'own_choice': {'p_a': problem+100*(order > 0)+k/10}}}
                 for problem in range(6) for order in (-1, 1) for k in range(2)]
        values, report = own_choice_permutation(pairs, 4)
        for pair, value in zip(pairs, values, strict=True):
            self.assertEqual(value >= 100, pair['target_menu']['a_first_sign'] > 0)
            self.assertNotEqual(int(value) % 100, int(pair['recipient']['problem_id']))
        self.assertEqual(sorted(values), sorted(p['targets']['own_choice']['p_a'] for p in pairs))
        self.assertEqual(own_choice_permutation(pairs, 4), (values, report))
        with self.assertRaisesRegex(Blocked, 'exchangeable'):
            own_choice_permutation(pairs[:4], 4)


class SeparateReaders(torch.nn.Module):
    """One reader takes the payoff cue from token 1 and another takes the chance cue from token 2."""

    def forward(self, x):
        cues = torch.zeros_like(x[:, 3:4])
        cues[..., 0], cues[..., 1] = x[:, 1:2, 0], x[:, 2:3, 1]
        return torch.cat([x[:, :3], x[:, 3:4]+cues], dim=1)


class Transfer(unittest.TestCase):
    """Token 1 carries the payoff cue and token 2 the chance cue.

    The separate case needs separate readers. If both cues add into one output, a direction along that
    output moves both, so the test cannot tell it from a shared value.
    """

    def run_transfer(self, root, *, shared):
        # A wide hidden state keeps random directions away from the planted one. The fast rate only shortens the fixture.
        width, das = 32, SPEC['analysis']['das']
        settings = {**das, 'epochs': 12, 'batch_size': 8, 'optimizer': {**das['optimizer'], 'lr': .05}}
        runner = SerialFits(planted_kernel(width), width, root/'output', f'transfer-{shared}', settings, 3, None, GATES,
                            execution=options('cached_batched', 8, 0), provenance={'fixture': True}, tokenizer_revision='tiny')
        model = runner.kernel.model
        if not shared:
            model.model.layers[1] = SeparateReaders()
        with torch.no_grad():
            model.model.embed_tokens.weight.zero_()
            model.lm_head.weight.zero_()
            for cue in (0, 0 if shared else 1):
                model.lm_head.weight[65, cue] = 4.
            for token, cue, value in ((1, 0, .5), (2, 0, -.5), (3, 0 if shared else 1, .6), (4, 0 if shared else 1, -.6)):
                model.model.embed_tokens.weight[token, cue] = value

        def rows(pool, split, count):
            result = []
            for i in range(count):
                start, other = (1, 2) if i % 2 else (2, 1), (3, 4)[i//2 % 2]
                ids = ((start[0], other), (start[1], other)) if pool == 'payoff' else (
                    (2-(i//2 % 2), start[0]+2), (2-(i//2 % 2), start[1]+2))
                problem = f'{split}-{pool}-{i}'
                sides = [{'id': f'{problem}-{k}', 'problem_id': problem, 'split': split, 'model_revision': 'tiny',
                          'input_ids': [30, *pair, 31], 'answer_position': 3, 'label_ids': [65, 66],
                          'sites': {'a': {'span': [1, 2], 'final': 2}}} for k, pair in enumerate(ids)]
                menu = {'template': 'canonical', 'frame': 'canonical', 'a_first_sign': 1, 'a_label_sign': (-1)**(i//4),
                        'b_type': 'risky'}
                result.append({'id': problem, 'recipient': sides[0], 'donor': sides[1], 'donor_problem_id': problem,
                               'cluster_id': problem, 'b_type': 'risky', 'cell': CELLS[pool], 'template': 'canonical',
                               'primary': True, 'targets': {}, 'target_menu': menu})
            return result

        named = {transfer.pool_name(pool): rows(pool, 'train', 24) for pool in POOLS}
        named[transfer.VALIDATION] = [row for pool in POOLS for row in rows(pool, 'validation', 16)]
        pools, _ = own_choice.attach_targets(runner, named, named[transfer.VALIDATION])
        runner.queue = FitQueue(root/'ledger')
        arguments = (runner, SPAN, pools, 1, tuple(range(10, 20)), tuple(range(30, 80)), RULES['job3_transfer_pass'])
        with redirect_stdout(StringIO()):
            result = transfer.run(*arguments, approved=False)
            self.assertEqual(result, transfer.run(*arguments, approved=False))
        self.assertEqual(len(list((runner.output/'fits').glob('secondary-fit-*.pt'))), 22)
        return result

    def test_a_shared_value_direction_transfers(self):
        with TemporaryDirectory() as folder:
            result = self.run_transfer(Path(folder).resolve(), shared=True)
        report = {pool: {k: v for k, v in item.items() if k != 'own_pool'} for pool, item in result['directions'].items()}
        self.assertEqual(result['outcome_under_drafted_rule'], 'PASS', report)
        self.assertEqual(result['decision'], 'UNRESOLVED')
        self.assertNotIn('shared', result['fits'])
        self.assertEqual(transfer.conclude(result['directions'], approved=True)['decision'], 'PASS')

    def test_two_separate_cues_do_not_transfer(self):
        with TemporaryDirectory() as folder:
            result = self.run_transfer(Path(folder).resolve(), shared=False)
        self.assertEqual(result['outcome_under_drafted_rule'], 'FAIL')
        for item in result['directions'].values():
            self.assertLess(item['whole_site_fraction'], .2)
            self.assertGreater(item['own_pool']['whole_site_fraction'], .6)
        self.assertEqual(transfer.conclude(result['directions'], approved=True)['decision'], 'FAIL')


class Kernel:
    """A planted model: chance drives the choice, and only the chance and transfer directions carry it."""
    revision = 'tiny'
    whole = 1.
    calls = 0

    def baseline(self, row):
        require_unit(row, self.revision)
        return {'gap': row['gap']}

    def patch(self, recipient, donor, site, *, instrument):
        require_unit(recipient, self.revision)
        self.calls += 1
        good = instrument and (instrument.startswith(('chance_of_winning:winner', 'own_choice:winner'))
                               or instrument.startswith('transfer') and instrument.endswith('winner'))
        scale = self.whole if instrument is None else 1. if good else .3 if instrument.startswith('reference') else 0.
        return {'gap': recipient['gap']+scale*(donor['gap']-recipient['gap']), 'valid_mass': .99}


class SealedSecondary(unittest.TestCase):
    site = {'module': 'model.layers.0', 'role': 'a_span'}

    def fixture(self, folder, *, directory='receipts'):
        rows, _, gates = design('test')
        gates['bootstrap']['gate_B'] = 400
        base = rows[0]
        for cell in (secondary_plan.VALUE_PAIRS, *CELLS.values()):
            rows += [{**base, 'id': f'{cell}-{i}', 'cell': cell, 'donor_problem_id': f'{cell}-{i}',
                      'recipient': {**base['recipient'], 'id': f'{cell}-{i}', 'problem_id': f'{cell}-{i}'}} for i in range(4)]
        index = index_pairs(rows, {row['recipient']['problem_id']: 'test' for row in rows}, 'test')

        def ref(name, target='own_choice'):
            return {'job': {'site': self.site, 'target': target, 'rank': 1}, 'rotation_sha256': digest(name), 'run_sha256': 'run'}

        def entry(name, role, pools, **extra):
            return {'role': role, 'fit': ref(name, name), 'permuted': [ref(f'{name}-{i}') for i in range(2)], 'pools': pools, **extra}

        entries = {name: entry(name, 'value', ['cells', secondary_plan.VALUE_PAIRS],
                               comparator={'role': 'ev_reference', 'fit': ref('ev', 'ev')}) for name in TARGETS[:2]}
        entries['own_choice'] = entry('own_choice', 'ceiling', ['cells'])
        for pool in POOLS:
            other, = set(POOLS)-{pool}
            entries[f'transfer_{pool}'] = entry(f'transfer_{pool}', 'transfer', [CELLS[other]])
        record = {'entries': entries, 'random_seeds': [5, 6], 'run_sha256': 'run'}
        units, empty = secondary_plan.compile_secondary(index, record, gates, split='test', risky_only=True)
        self.assertEqual(empty, [])
        identity = {name: name for name in ('run_id', 'model', 'model_revision', 'freeze_sha256', 'winner_sha256',
                                            'split_sha256', 'procedure_sha256', 'human4_sha256')} | {'model_revision': 'tiny'}
        inventory = {'identity': identity, 'units': units}
        runner = MeasurementRunner(Objects(folder/'store'), identity, inventory, digest(inventory), maximum_bytes=1 << 20,
                                   directory=folder/directory, authorize=lambda _: None)
        by_id = {row['id']: row for row in rows}

        def load(unit):
            for i, name in enumerate(unit['pair_ids']):
                pair, sign = by_id[name], 1 if i % 2 else -1
                menu = {**pair['recipient'], 'a_label_sign': sign}
                side = {**pair['recipient'], 'pair_id': name}

                def target(scale):
                    return {'predicted_change': scale*sign, 'base_p_a': .5-.1*sign, 'p_a': .5+.1*sign}

                yield {**pair, 'cluster_id': name, 'b_type': 'risky', 'target_menu': menu,
                       'recipient': {**side, 'gap': -.5*sign}, 'donor': {**side, 'gap': .5*sign},
                       'targets': {'ev': target(.1), 'chance_of_winning': target(1.), 'utility_curve': target(-1.)}}

        kernel = Kernel()
        return units, entries, kernel, SecondaryConfirmation(
            runner, kernel, units, load_pairs=load, instrument=lambda unit: unit['control'], entries=entries, gates=gates,
            seed=3, rules={'transfer': RULES['job3_transfer_pass'], 'multiplicity': RULES['job3_secondary_multiplicity']},
            approved=False)

    def test_targets_controls_holm_and_damage(self):
        with TemporaryDirectory() as folder:
            units, entries, kernel, test = self.fixture(Path(folder))
            result = test.execute()
            count = kernel.calls
            self.assertEqual(test.execute(), result)
            self.assertEqual(kernel.calls, count)
        chance, curve = result['targets']['chance_of_winning'], result['targets']['utility_curve']
        self.assertEqual((chance['control_decision'], chance['predicts_better_than_reference']), ('PASS', True))
        self.assertEqual((curve['control_decision'], curve['predicts_better_than_reference']), ('FAIL', False))
        self.assertEqual(result['targets']['ev_plus_chance'], {'decision': 'NOT_ENTERED'})
        self.assertEqual((result['transfer']['decision'], result['transfer']['outcome_under_drafted_rule']), ('UNRESOLVED', 'PASS'))
        self.assertEqual(len(result['multiplicity']['comparisons']), 4)
        checked = damage_units(units, entries)
        self.assertEqual(len(checked), sum(len(entry['pools']) for entry in entries.values()))

        def final(decision):
            return with_damage(result, [{'entry': unit['control'].split(':')[0], 'condition': unit['condition'],
                                         'result': {'decision': decision}} for unit in checked])

        self.assertEqual(final('PASS')['targets']['chance_of_winning']['decision'], 'PASS')
        self.assertEqual(final('FAIL')['targets']['chance_of_winning']['decision'], 'FAIL')
        self.assertEqual(with_damage(result, [])['targets']['chance_of_winning']['decision'], 'UNRESOLVED')

    def test_two_workers_share_one_ledger_without_repeating_a_unit(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            units, _, first, one = self.fixture(folder)
            _, _, second, two = self.fixture(folder, directory='other')
            one.open_floors()
            one.prepare(index=0, count=2)
            two.prepare(index=1, count=2)
            total = first.calls+second.calls
            self.assertEqual(total, sum(len(unit['pair_ids']) for unit in units))
            self.assertGreater(second.calls, 0)
            one.execute()
            self.assertEqual(first.calls+second.calls, total)

    def test_a_failed_floor_stops_every_instrument_at_that_site(self):
        with TemporaryDirectory() as folder:
            units, _, kernel, test = self.fixture(Path(folder))
            kernel.whole = .2
            result = test.execute()
            self.assertEqual(len(result['skipped']), sum(unit['control'] != 'whole_site' for unit in units))
            self.assertEqual(result['targets']['chance_of_winning']['control_decision'], 'UNRESOLVED')
            self.assertEqual(result['transfer']['outcome_under_drafted_rule'], 'UNRESOLVED')

    def test_unequal_whole_line_pairs_are_dropped_and_counted(self):
        index = {str(i): {'within_frame': i != 3, 'cell': 1, 'equal_span': i != 0} for i in range(4)}
        kept, drops = secondary_plan.require_equal_spans(index, [self.site])
        self.assertEqual((set(kept), drops), ({'1', '2', '3'}, {'1': {'total': 3, 'dropped': 1}}))
        self.assertEqual(secondary_plan.require_equal_spans(index, [{'role': 'b_final'}]), (index, {}))
        with self.assertRaisesRegex(Blocked, 'span check'):
            secondary_plan.require_equal_spans({'0': {'within_frame': True, 'cell': 1}}, [self.site])


class Route(unittest.TestCase):
    def test_c1_stop_opens_only_the_secondary_route_for_that_model(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            stop = root/'decisions/NOGO-C1.winner.tiny.yaml'
            write_json(stop, {'gate_id': 'C1.winner', 'model': 'tiny', 'decision': 'STOP'})

            def blocked(operation, model='tiny'):
                try:
                    with execution_scope(operation, model):
                        no_go(root)
                except Blocked:
                    return True
                return False

            self.assertTrue(blocked('job3.secondary'))
            shutil.copy(ROOT/FOUR_JOB_RUN, root/FOUR_JOB_RUN)
            self.assertFalse(blocked('job3.secondary'))
            for operation in ('HUMAN-4', 'job3.step08', 'job3.step09', 'job3.step10'):
                self.assertTrue(blocked(operation), operation)
            write_json(root/'decisions/NOGO-C4.floor.tiny.yaml', {'gate_id': 'C4.floor', 'model': 'tiny', 'decision': 'STOP',
                                                                  'affected': ['job3.secondary']})
            self.assertTrue(blocked('job3.secondary'))

    def test_shards_claim_every_unit_once_and_report_a_stopped_worker(self):
        with TemporaryDirectory() as folder:
            self.assertFalse(shard_job(folder, devices=['cpu:0', 'cpu:1', 'cpu:2']))
            self.assertEqual({path.name for path in Path(folder).iterdir()}, {'floor', *(f'unit-{i}' for i in range(7))})
            with self.assertRaisesRegex(Blocked, 'cpu:1'):
                failing_job(folder, devices=['cpu:0', 'cpu:1'])
        with self.assertRaisesRegex(Blocked, 'distinct'):
            Shards(shard_job, (), ['cuda:0', 'cuda:0'])


class SpanDamage(unittest.TestCase):
    def test_span_placement_is_separate_and_both_must_pass(self):
        corpus = ([[5, 6, 7, 8, 9, 10], [11, 12, 13, 14, 15, 16]], [{0}, {1}],
                  [{'id': str(i), 'input_ids': [20+i, 21, 22, 23, 24], 'question_positions': [0, 1, 2][:3-i],
                    'label_ids': [65, 66], 'answer': 'A'} for i in range(2)])
        model = TinyModel(width=4).eval()
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            bench = Degradation(model, corpus, {'block_tokens': 6}, GATES['degradation'], 1, Path(folder), {'model': 'tiny'})
            clean = bench.corpus_check('clean', (), None, span=3)
            same = bench.corpus_check('identity', ['model.layers.0'], lambda base, source: base, span=3)
            patched = bench.corpus_check('whole', ['model.layers.0'], None, span=3)
            ordinary = bench.corpus_check('whole', ['model.layers.0'], None)
            self.assertEqual(len(list(Path(folder).glob('degradation-corpus-*.json'))), 4)
        self.assertAlmostEqual(clean['mean_nll'], same['mean_nll'], places=5)
        self.assertNotAlmostEqual(clean['mean_nll'], patched['mean_nll'], places=5)
        self.assertEqual((clean['span_tokens'], clean['arc_shorter_spans']), (3, 2))
        self.assertNotIn('span_tokens', ordinary)
        passed, failed = {'decision': 'PASS'}, {'decision': 'FAIL'}
        self.assertEqual(combine(passed, passed)['decision'], 'PASS')
        self.assertEqual(combine(passed, failed)['decision'], 'FAIL')
        self.assertEqual(combine(failed, passed)['decision'], 'FAIL')
        self.assertEqual(combine(passed, {'decision': 'UNRESOLVED'})['decision'], 'UNRESOLVED')


if __name__ == '__main__':
    unittest.main()

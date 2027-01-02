"""Chat A acceptance with generated rows, local files, and tiny CPU models."""
import importlib.util
import multiprocessing
import os
from pathlib import Path
import signal
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.special import expit
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.storage_filesystem import Filesystem
from econ_interp.stage0.behavior.decision_values import components, fit_secondary
from econ_interp.stage0.stimuli.job3_inputs import value_separating_pairs
from econ_mechanistic.shared import job4_selection
from econ_mechanistic.stage1 import packed_resume
from econ_mechanistic.stage1.localization_reuse import same_files
from econ_mechanistic.stage2a import own_choice, secondary_values
from econ_mechanistic.stage2a.fit_queue import FitQueue, ElasticReplicas, gpu_lease
from test_job3_execution import fixture_runner, pairs as training_pairs, SETTINGS
from test_v26_drivers import config, pairs, row


ROOT = Path(__file__).resolve().parents[1]


def launcher():
    spec = importlib.util.spec_from_file_location('chat_a_launcher', ROOT/'scripts/launch_job3.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture_chain(settings, output, stop):
    def interrupt(step):
        if step == stop:
            os.kill(os.getpid(), signal.SIGKILL)

    launcher().run_fixture_chain(ROOT, settings, output, checkpoint=interrupt)


class LocalTransport(Filesystem):
    def check_private(self):
        return {'fixture': True}


class ChatA(unittest.TestCase):
    def test_freeze_through_step10_resumes_after_each_kill(self):
        common = config()
        reports = {str(i): {**common, 'pairs': pairs()} for i in range(4, 11)}
        reports['5'].update(candidate_layer=0, rows=[row(3)])
        reports['6'].update(targets=['value'], probe={'outer_folds': 2, 'inner_folds': 2, 'alpha_grid': [.01, 1.]})
        for split, start, count in (('train', 0, 16), ('validation', 17, 8)):
            reports['6'][split] = [{**row(i), 'parsed_numbers': [i, i % 2], 'targets': {'value': i}}
                                   for i in range(start, start+count)]
        targets = {'ev': .25, 'max_payoff': .75}
        data = [{**p, 'target_p_a': targets, 'story_consistent': dict.fromkeys(targets, True)} for p in pairs()]
        reports['7'].update(target_branch='ev', train_pairs=data, validation_pairs=data, sites=[common['site']],
                            fixture_epochs=1, fit_seeds=[1, 2, 3], ranks=[1], permutation_seeds=[4])
        reports['8']['site'] = {'module': 'model.layers.1', 'role': 'answer_position'}
        reports['8']['frozen_fixture'] = {'site': reports['8']['site'], 'pairs_sha256': digest(pairs()),
                                            'run_id': 'chat-a-resume-fixture'}
        revision = 'fixture-'+digest(common['model'])
        sample = {'rows': [{'split': 'fixture', 'model_revision': revision, 'cluster_id': str(i),
                            'b_type': 'sure', 'baseline_gap': 0., 'patched_gap': .7, 'input_swap_gap': 1.}
                           for i in range(4)], 'permuted': [.1], 'random': [.2], 'degradation': {'decision': 'PASS'}}
        reports['9']['contrasts'] = dict.fromkeys((
            'cell1', 'cell2', 'cell3', 'cell4', 'max_payoff', 'priority_minimum', 'priority_probability',
            'priority_maximum', 'cross_frame_within', 'cross_frame_across'), sample)
        reports['10']['contrasts'] = dict.fromkeys(('winner_resample', 'matched_random_resample'), sample)
        reports['10']['degradation'] = {'wikitext_mean_nll': [1., 1.02], 'arc_easy_accuracy': [.9, .9],
                                          'valid_label_mass': [.97]}
        plan = {'purpose': 'fixture', 'stages': reports}
        process = multiprocessing.get_context('spawn').Process
        with TemporaryDirectory() as temporary:
            output = Path(temporary).resolve()
            for stop in range(3, 11):
                worker = process(target=fixture_chain, args=(plan, output, stop))
                worker.start()
                worker.join(60)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
                    self.fail(f'Fixture timed out in Step {stop}')
                self.assertEqual(worker.exitcode, -signal.SIGKILL, f'Step {stop}')
            final = launcher().run_fixture_chain(ROOT, plan, output)
            self.assertEqual(final, launcher().run_fixture_chain(ROOT, plan, output))
            self.assertEqual(read_json(output/'fixture-step08.json')['result']['fixture_full_site_floor'], 'PASS')
            self.assertTrue(read_json(output/'fixture-step10.json')['result']['degradation']['fixture_acceptance'])

    def test_site_checkpoint_restores_on_empty_output(self):
        from econ_interp.shared.storage import StoragePolicy

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            remote, old, new = (root/name for name in ('remote', 'old', 'new'))
            remote.mkdir()
            policy = StoragePolicy(backend='filesystem', filesystem_root=str(remote), prefix='fixture/step6',
                                   transfer_interval_seconds=1., chunk_tokens=8, max_object_bytes=10000,
                                   spool_bytes=20000, reserve_bytes=0, reader_cache_bytes=20000,
                                   workers=1, queue_objects=1, attempts=1, retry_seconds=0.,
                                   timeout_seconds=2, remote_budget_bytes=100000)
            transport = LocalTransport(policy)
            sites = [{'role': 'a_span', 'layer': 0}, {'role': 'a_span', 'layer': 1}]
            identity = {'seed': 1, 'retain_features': False}
            bundle = {'train': [], 'validation': []}
            settings = {'outer_folds': 2, 'inner_folds': 2, 'alpha_grid': [1.]}
            evaluated = []

            def solve(items, *_args, checkpoint=None, **options):
                outputs = []
                for site in items:
                    result = {'site': site, 'r2': site['layer']/2}
                    outputs.append(result)
                    if checkpoint:
                        evaluated.append(site)
                        checkpoint(result)
                        if len(evaluated) == 1:
                            raise InterruptedError('fixture site checkpoint')
                return outputs

            def analyze(action, output):
                return packed_resume.analyze(action, output, identity, {}, remote, bundle, {}, settings,
                                             sites, transport, width=4, policy=policy, publish_span=None,
                                             backup_transport=transport)

            with (
                patch.object(packed_resume, 'replay', side_effect=lambda *a, **k: (a[4], {'objects': 0, 'bytes': 0})),
                patch.object(packed_resume.packed_probe, 'analyze', side_effect=solve),
            ):
                analyze('benchmark', old)
                with self.assertRaises(InterruptedError):
                    analyze('probe', old)
                self.assertEqual(read_json(old/'step06-partial.json')['finished'], sites[:1])
                report = analyze('probe', new)
            self.assertEqual(report['performance_this_invocation']['resumed_sites'], 1)
            self.assertEqual(evaluated, sites)
            self.assertEqual(read_json(new/'step06-partial.json')['missing'], [])

    def test_own_choice_fits_and_borrowed_replica(self):
        from econ_mechanistic.shared.interventions import Site
        import torch

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            sites = [Site(f'model.layers.{i}', 'a_span') for i in range(7)]
            validation = training_pairs('validation')
            training = training_pairs('train')
            for pair in [*training, *validation]:
                pair['target_menu'] = {'template': 'canonical', 'frame': 'canonical', 'a_first_sign': 1,
                                       'a_label_sign': 1, 'b_type': 'risky'}
            runner = fixture_runner('cpu', root/'output', 'chat-a', SETTINGS)
            for _ in range(5):
                runner.kernel.model.model.layers.append(torch.nn.Identity())
            pools, validation = own_choice.attach_targets(runner, dict.fromkeys(sites, training), validation)
            runner.queue = FitQueue(root/'ledger')
            own_choice.run(runner, sites, pools, validation, (1, 2, 3), tuple(range(12, 22)))
            report = read_json(runner.output/'step07-own-choice.json')
            self.assertEqual(len(list((runner.output/'fits').glob('secondary-fit-*.pt'))), 19)
            self.assertEqual(len(report['permuted']), 10)
            site = sites[0]
            lock = gpu_lease(root/'leases', 'cuda:2')
            with ElasticReplicas(root/'leases', [], ['cuda:2'], fixture_runner,
                                 (runner.output, runner.identity, SETTINGS), {site: pools[site]}, validation) as elastic:
                self.assertEqual(list(elastic.idle(set(), 1)), [])
                lock.close()
                worker, = list(elastic.idle(set(), 1))
                job = {**report['grid'][0]['job'], 'seed': 99}
                queue = FitQueue(root/'borrowed-ledger', elastic=elastic)
                baselines = [(0., 0.)]*len(validation)
                queue.run('borrowed', [job, {**job, 'seed': 100}], runner, {site: pools[site]}, validation,
                          baselines, {site: [0.]*len(validation)})
                self.assertIsNotNone(worker)
                self.assertIsNone(gpu_lease(root/'leases', 'cuda:2'))
            with gpu_lease(root/'leases', 'cuda:2') as released:
                self.assertFalse(released.closed)

    def test_secondary_grid_does_not_replace_primary_results(self):
        from econ_mechanistic.shared.interventions import Site
        from econ_mechanistic.stage2a.step7 import run_grid
        import torch

        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            sites = [Site(f'model.layers.{i}', 'a_span') for i in range(7)]
            training, validation = training_pairs('train'), training_pairs('validation')
            for pair in [*training, *validation]:
                pair['targets']['utility_curve'] = pair['targets']['utility']
                pair['targets']['ev_plus_chance'] = pair['targets']['ev']
            runner = fixture_runner('cpu', root/'output', 'chat-a-secondary', SETTINGS)
            for _ in range(5):
                runner.kernel.model.model.layers.append(torch.nn.Identity())
            runner.queue = FitQueue(root/'ledger')
            pools = dict.fromkeys(sites, training)

            def primary():
                return run_grid(runner, 'ev', sites[:1], [], pools, validation, [1, 2, 3], [1],
                                control_seeds=[10, 11], random_seeds={1: [22, 23]}, support_targets=False)

            before = primary()
            evidence = secondary_values.run(runner, sites, pools, validation, [1, 2, 3], range(12, 22),
                                            range(30, 80), result=before)
            self.assertEqual(set(evidence['targets']), set(secondary_values.TARGETS))
            self.assertEqual(len(list((runner.output/'fits').glob('secondary-fit-*.pt'))), 57)
            self.assertEqual(before, primary())

    def test_r12_binds_validation_and_r3_detects_a_changed_pair(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            fits = root/'artifacts/job3/tiny/fits'
            rotation = fits/'test-rotation.pt'
            rotation.parent.mkdir(parents=True)
            rotation.write_bytes(b'tiny rotation')
            freeze = root/'prereg/frozen.json'
            authority = root/job4_selection.AUTHORITY
            authority.parent.mkdir()
            authority.write_bytes((ROOT/job4_selection.AUTHORITY).read_bytes())
            frozen = {'files': {job4_selection.AUTHORITY: file_hash(authority)}}
            write_json(freeze, frozen)
            fit = {'job': {'target': 'ev', 'rank': 1, 'seed': 3, 'site': {'role': 'a_span', 'module': 'model.layers.1'}},
                   'run_sha256': 'identity', 'rotation': 'fits/test-rotation.pt', 'rotation_sha256': file_hash(rotation)}
            result = {'decision': 'PASS', 'permuted_decision': 'PASS', 'run_sha256': 'identity',
                      'replay': {'winner': fit}}
            evidence = fits.parent/'step07.evidence.json'
            write_json(evidence, {'result': result})
            path = job4_selection.publish(root, 'tiny', evidence, result, frozen)
            self.assertEqual(read_json(root/path)['main']['target'], 'ev')
            with self.assertRaisesRegex(Blocked, 'validation evidence only'):
                job4_selection.select(root, 'tiny', {**result, 'secondary_validation': {'split': 'test'}})
            chance = {**fit, 'job': {**fit['job'], 'target': 'chance_of_winning'}}
            candidate = {'fit': chance, 'prediction_error': .1, 'paired_advantage_ci95': [.05, .20],
                         'beats_shuffled': True, 'beats_random': True}
            validation = {'split': 'validation', 'targets': {'chance_of_winning': candidate},
                          'transfer': {'decision': 'PASS', 'fits': {'shared': chance}}}
            _, secondary, status = job4_selection.select(root, 'tiny', {**result, 'secondary_validation': validation})
            self.assertEqual((status, secondary['target']), ('selected', 'chance_of_winning'))
            candidate['beats_shuffled'] = False
            _, secondary, status = job4_selection.select(root, 'tiny', {**result, 'secondary_validation': validation})
            self.assertEqual((status, secondary), ('no_eligible_secondary_direction', None))
            source = root/'historical'
            source.mkdir()
            pair_file = root/'pairs.json'
            write_json(pair_file, ['pair-1'])
            write_json(source/'pairs.json', ['pair-1'])
            hashes = {'pairs.json': file_hash(pair_file)}
            self.assertTrue(same_files(root, source, hashes, hashes, [('pairs.json', 'pairs.json')]))
            write_json(pair_file, ['pair-2'])
            self.assertFalse(same_files(root, source, hashes, hashes, [('pairs.json', 'pairs.json')]))

    def test_fixture_ev_plus_chance_fit_recovers_planted_logits(self):
        def lottery(p, high, low):
            return {'outcomes': [[f'{p}/10', str(high)], [f'{10-p}/10', str(low)]]}

        def fit(known):
            rows = []
            for i in range(80):
                menu = {'split': 'fixture', 'a': lottery(1+i % 8, 20+i % 11, 1),
                        'b': lottery(1+i % 7, 15+i % 4, 2),
                        'a_first_sign': (-1)**i, 'a_label_sign': (-1)**(i//2)}
                menu['observed_p_a'] = float(expit(components(menu, certainty=False)@known))
                rows.append(menu)
            report = fit_secondary(rows, bounds=[(0, 10), (0, 10), (-3, 3), (-3, 3)], certainty=False)
            self.assertEqual(report['status'], 'FIT')
            np.testing.assert_allclose(report['coefficients'], known, atol=.003)

        for signal_values in ([2., 0., .4, -.2], [0., 1., .4, -.2], [2., 1., .4, -.2]):
            fit(signal_values)

    def test_value_separating_menus_are_order_balanced_and_formula_only(self):
        rows = [{'id': str(i), 'problem_id': str(i), 'split': 'fixture', 'a_first_sign': (-1)**i, 'a': 0}
                for i in range(6)]
        predictors = dict.fromkeys(secondary_values.TARGETS, lambda menu: menu['a']/10)
        predictors['ev'] = lambda menu: menu['a']
        kwargs = {'split': 'fixture', 'minimum_gap': .4, 'count': 4, 'aligned': lambda *_: True}
        report = value_separating_pairs(rows, [1, 2], predictors, **kwargs)
        self.assertEqual(report, value_separating_pairs(reversed(rows), [2, 1], predictors, **kwargs))
        self.assertEqual(report['shortfall'], 0)
        self.assertEqual(sum(row['recipient']['a_first_sign'] for row in report['rows']), 0)
        rows[0]['observed_gap'] = 0
        with self.assertRaisesRegex(Blocked, 'formal menus only'):
            value_separating_pairs(rows, [1, 2], predictors, **kwargs)

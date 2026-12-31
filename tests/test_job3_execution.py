"""Development-only Step 7 execution, cache and archive acceptance fixtures."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, write_json
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.shared.job3_acceptance import accepted_method, comparison, options
from econ_mechanistic.stage1.archive_batches import seal, verify_archive
from econ_mechanistic.stage2a.das import patched, train
from econ_mechanistic.stage2a.donor_cache import DonorCache
from econ_mechanistic.stage2a.fit_queue import FitQueue, replicas
from econ_mechanistic.stage2a.step7 import SerialFits, measurements, run_grid
from test_job3_step7 import GATES, POLICY, pair, planted_kernel


SPAN = Site('model.layers.0', 'a_span')
SETTINGS = {**POLICY['analysis']['das'], 'epochs': 1, 'batch_size': 4}


def pairs(split):
    rows = [pair(i, split) for i in range(2, 10)]
    for i, item in enumerate(rows):
        item['target_p_a'] = item['targets']['ev']['p_a']
        for position, side in enumerate(('recipient', 'donor')):
            # Preserve indicated positions and add a true mixture of input lengths.
            item[side]['input_ids'] = item[side]['input_ids'] + [32]*((i+position) % 3)
            item[side]['id'] += f'-{side}-{i}'
    return rows


def fixture_runner(device, root, identity, settings):
    return SerialFits(planted_kernel(), 4, root, identity, settings, 3, None, GATES,
                      execution=options('cached_batched', 2, 0), provenance={'fixture': True},
                      tokenizer_revision='tiny')


class Job3Execution(unittest.TestCase):
    def test_cache_batch_and_combined_match_serial(self):
        from pyvene import LowRankRotatedSpaceIntervention

        from econ_mechanistic.shared.interventions import LiveInterventions
        from test_job2_architectures import tiny

        with torch.random.fork_rng():
            torch.manual_seed(717)
            kernel = LiveInterventions(tiny('qwen2', torch.float32), 'tiny', authorize=lambda _: None)
        width = kernel.model.config.hidden_size
        train_rows = pairs('train')
        for i, row in enumerate(train_rows):
            row['donor']['input_ids'][3] = 38+i
            if i % 2 == 0:
                for side in ('recipient', 'donor'):
                    row[side]['sites'] = {'a': {'span': [2], 'final': 2}}
        instrument = LowRankRotatedSpaceIntervention(embed_dim=width, low_rank_dimension=2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            donors = [p['donor'] for p in train_rows]
            cache = DonorCache(path, kernel, SPAN, donors, width=width, tokenizer_revision='tiny', provenance='test')
            reopen = DonorCache(path, kernel, SPAN, donors, width=width, tokenizer_revision='tiny', provenance='test')
            self.assertTrue(reopen.reopened)
            arguments = dict(width=width, rank=2, seed=2, batch_seed=3, settings=SETTINGS, accepted=True)
            for site in (SPAN, Site(SPAN.module, 'answer_position')):
                if site != SPAN:
                    cache = DonorCache(path, kernel, site, donors, width=width, tokenizer_revision='tiny', provenance='test')
                expected = comparison(kernel, site, train_rows, instrument, execution=options('serial', 2, 0))
                reference, _ = train(kernel, site, train_rows, **arguments)
                for mode in ('cached', 'batched', 'cached_batched'):
                    with self.subTest(site=site.role, mode=mode):
                        execution = options(mode, 2, 0)
                        sources = cache if 'cached' in mode else None
                        actual = comparison(kernel, site, train_rows, instrument, execution=execution, sources=sources)
                        self.assertGreater(expected[2].abs().max().item(), 0)
                        for a, b in zip(expected, actual, strict=True):
                            torch.testing.assert_close(a, b, atol=1e-5, rtol=0)
                        fitted, _ = train(kernel, site, train_rows, **arguments, donor_sources=sources,
                                          microbatch_size=execution['microbatch_size'], pad_token_id=0)
                        # A change of basis within a fitted subspace is an equivalent intervention.
                        first, second = [model.rotate_layer.weight for model in (reference, fitted)]
                        torch.testing.assert_close(first @ first.T, second @ second.T, atol=1e-5, rtol=0)
                        expected_gap = torch.stack([r['gap'] for r in patched(
                            kernel, site, train_rows, instrument=reference)])
                        actual_gap = torch.stack([r['gap'] for r in patched(
                            kernel, site, train_rows, instrument=fitted)])
                        update_error = (expected_gap-actual_gap).abs().max().item()
                        passed = update_error <= 1e-5
                        evidence = {site.role: {mode: {'passed': passed, 'timing': {}, 'scoring': {}},
                                                'serial': {'passed': True, 'timing': {}, 'scoring': {}}}}
                        resolved = accepted_method(evidence, {site.role}, mode)
                        self.assertEqual(resolved, mode if passed else 'serial')
                        if mode == 'cached':
                            torch.testing.assert_close(expected_gap, actual_gap, atol=0, rtol=0)
                        print(f'CPU {site.role} {mode}: post-update gap error {update_error:.8g}, selected {resolved}',
                              flush=True)
            with self.assertRaises(Blocked):
                cache({**donors[0], 'split': 'test'})
            next(reopen.path.glob('*.safetensors')).write_bytes(b'corrupt')
            with self.assertRaises(Blocked):
                DonorCache(path, kernel, SPAN, donors, width=width, tokenizer_revision='tiny', provenance='test')

    def test_boundless_uses_study_kernel_and_exact_safe_point(self):
        kernel = planted_kernel()
        settings = {**SETTINGS, 'boundless': POLICY['analysis']['step7']['boundless'], 'epochs': 2}
        arguments = dict(width=4, rank=1, seed=2, batch_seed=3, settings=settings, accepted=True)
        data = pairs('train')
        with self.assertRaises(Blocked):
            train(kernel, SPAN, data, **{**arguments, 'accepted': False})
        with self.assertRaises(ValueError):
            train(kernel, SPAN, data, **{**arguments, 'settings': {**settings, 'boundless': {}}})
        checkpoints = []

        def stop(state):
            checkpoints.append(state)
            raise InterruptedError

        with self.assertRaises(InterruptedError):
            train(kernel, SPAN, data, checkpoint=stop, **arguments)
        expected, _ = train(kernel, SPAN, data, **arguments)
        result, _ = train(kernel, SPAN, data, resume=checkpoints[0], **arguments)
        for key, value in expected.state_dict().items():
            self.assertTrue(torch.equal(value, result.state_dict()[key]))
        self.assertAlmostEqual(result.rotation.temperature.item(), .1)
        self.assertIsInstance(result.learned_dimensions(), int)
        with self.assertRaises(Blocked):
            train(kernel, SPAN, pairs('test'), **arguments)

    def test_boundless_reports_exploratory_fit_and_controls(self):
        from econ_mechanistic.stage2a.step7_boundless import run

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_rows, validation = pairs('train'), pairs('validation')
            settings = {**SETTINGS, 'boundless': POLICY['analysis']['step7']['boundless']}
            runner = fixture_runner('cpu', root/'exploratory-boundless', 'exploratory', settings)
            runner.queue = FitQueue(runner.output/'queue')
            runner.gates = {**GATES, 'das': {**GATES['das'], 'permuted_fits': 1, 'random_subspaces_per_rank': 2},
                            'bootstrap': {**GATES['bootstrap'], 'gate_B': 20}}
            entry = {'analysis': 'exploratory', 'fit_id': 'tiny', 'target': 'ev', 'site': vars(SPAN), 'layer': 0}
            args = dict(seed=3, timing={'a_span': {'fit_seconds': .1, 'control_seconds': .1, 'cold_capture_seconds': .1}},
                        window=30, fixed_output=root, eligible={SPAN: 'eligible'}, excluded={}, midpoint=0)
            call = lambda: run(runner, [entry], {SPAN: train_rows}, validation, **args)
            self.assertEqual(call()['decision'], 'COMPLETE')
            result = read_json(runner.output/'exploratory-boundless-tiny.json')
            self.assertEqual(result['analysis'], 'exploratory')
            self.assertEqual(len(result['permuted']), 1)
            self.assertEqual(len(result['effect']['matched_random_logit_effects']), 2)
            self.assertEqual(call()['completed'], ['tiny'])
            self.assertFalse((root/'prereg/winner.json').exists())

    def test_queued_grid_reuses_receipts_and_preserves_selection(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_rows, validation = pairs('train'), pairs('validation')
            kwargs = dict(control_seeds=[8, 9], random_seeds={1: [21, 22]}, support_targets=False)
            baseline = SerialFits(planted_kernel(), 4, root/'serial', 'serial', SETTINGS, 3, None, GATES)
            expected = run_grid(baseline, 'ev', [SPAN], [], {SPAN: train_rows}, validation, [2, 3, 4], [1], **kwargs)
            runner = fixture_runner('cpu', root/'queue', 'queued', SETTINGS)
            queue = root/'ledger'
            with replicas(['cpu'], fixture_runner, (runner.output, runner.identity, SETTINGS), {SPAN: train_rows},
                          validation) as worker:
                runner.queue = FitQueue(queue, worker, executor_slots=1)
                result = run_grid(runner, 'ev', [SPAN], [], {SPAN: train_rows}, validation, [2, 3, 4], [1], **kwargs)
            self.assertEqual(expected['decision'], result['decision'])
            self.assertEqual(expected['selection']['winner'], result['selection']['winner'])
            runner.queue = FitQueue(queue)
            old = file_hash(runner.complete_path(result['grid'][0]['job']))
            again = run_grid(runner, 'ev', [SPAN], [], {SPAN: train_rows}, validation, [2, 3, 4], [1], **kwargs)
            self.assertEqual(result, again)
            self.assertEqual(old, file_hash(runner.complete_path(result['grid'][0]['job'])))
            completed = next(queue.glob('*.state.json'))
            state = read_json(completed)
            write_json(completed, {**state, 'receipt_sha256': 'changed'})
            with self.assertRaises(Blocked):
                run_grid(runner, 'ev', [SPAN], [], {SPAN: train_rows}, validation, [2, 3, 4], [1], **kwargs)

    def test_archive_rejects_tampering_and_restores_exact_members(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder/'member'
            src.write_bytes(bytes(range(256))*100)
            archive = folder/'archive.tar'
            declaration = seal(archive, {'member': src}, ['fixture'], max_bytes=50000)
            restored = folder/'restored'
            restored.mkdir()
            verify_archive(archive, declaration, restored)
            self.assertEqual((restored/'member').read_bytes(), src.read_bytes())
            self.assertEqual(seal(archive, {'member': src}, ['fixture'], max_bytes=50000), declaration)
            with self.assertRaises(Blocked):
                seal(archive, {'../member': src}, ['fixture'], max_bytes=50000)
            with self.assertRaises(Blocked):
                seal(archive, {'member': src}, ['fixture'], max_bytes=4096)
            archive.write_bytes(archive.read_bytes()[:-1]+b'X')
            with self.assertRaises(Blocked):
                verify_archive(archive, declaration)

    def test_launcher_archives_stage_evidence_with_checksum(self):
        import importlib.util
        import tarfile
        from test_job3_step7 import ROOT

        spec = importlib.util.spec_from_file_location('launch_job3', ROOT/'scripts/launch_job3.py')
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'artifacts/job3/tiny/exploratory-boundless'
            result = output/'exploratory-boundless-status.json'
            receipt = output/'exploratory-boundless.exit.json'
            write_json(result, {'decision': 'COMPLETE'})
            write_json(receipt, {'exit_code': 0})
            write_json(output/'run-config.json', {'run_id': 'tiny'})
            write_json(output/'donors/private.json', {'not_requested': True})
            launcher.stage_archive(root, output, receipt, 'exploratory-boundless', 'tiny', 'fixture')
            archive, = (root/'artifacts/job3-exports').glob('*.tar')
            checksum = archive.with_suffix('.tar.sha256').read_text().split()[0]
            self.assertEqual(file_hash(archive), checksum)
            with tarfile.open(archive) as tar:
                self.assertIn(str(result.relative_to(root)), tar.getnames())
                self.assertFalse(any('donors/' in name for name in tar.getnames()))

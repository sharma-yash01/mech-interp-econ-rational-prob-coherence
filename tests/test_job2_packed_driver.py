"""The separate packed capture and probe actions with a tiny model and fake S3."""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, canonical, file_hash, read_json
from econ_interp.shared.reports.review import _publish
from test_job2_packed_handoff import o29_fixture, EARLIER
from econ_interp.shared.storage_async import UploadLedger
from econ_interp.shared.upload_watch import serve
from test_job2_architectures import tiny
from test_job2_packed_archive import encoded
from test_storage import MemoryS3, policy


ENTRY = Path(__file__).resolve().parents[1]/'scripts/step06_packed.py'
MODULE = importlib.util.spec_from_file_location('step06_packed', ENTRY)
driver = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(driver)


class PackedDriverTests(unittest.TestCase):
    def test_baseline_reuse_requires_exact_inputs(self):
        from econ_mechanistic.stage1 import archive_probe

        rng = np.random.default_rng(46)
        train, validation = ([{'id': f'{split}-{i}', 'cluster_id': f'{split}-{i//2}',
                               'parsed_numbers': [float(i)], 'targets': {'ev': float(i % 7)},
                               'dissociation': True} for i in range(16)] for split in ('train', 'validation'))
        features, baseline = (tuple(rng.normal(size=(16, 4)) for _ in range(2)) for _ in range(2))
        settings = {'outer_folds': 2, 'inner_folds': 2, 'alpha_grid': [.1, 1.]}
        cache = archive_probe.BaselineFits()

        def compare(train, validation, baseline, settings):
            reference = archive_probe.analyze(train, validation, features, baseline, settings, seed=7)
            result = archive_probe.analyze(train, validation, features, baseline, settings, seed=7,
                                           baseline_fits=cache)
            self.assertEqual(reference, result)

        compare(train, validation, baseline, settings)
        compare(train, validation, tuple(x.copy() for x in baseline), settings)
        self.assertEqual(cache.hits, 3)
        changed = (baseline[0].copy(), baseline[1])
        changed[0][0, 0] += 1
        compare(train, validation, changed, settings)
        self.assertEqual(cache.hits, 4)
        for new_train, new_settings in (
                (train[::-1], settings),
                ([{**row, 'cluster_id': row['cluster_id']+'x'} for row in train], settings),
                ([{**row, 'targets': {'ev': -row['targets']['ev']}} for row in train], settings),
                (train, {**settings, 'alpha_grid': [1., .1]})):
            compare(new_train, validation, baseline, new_settings)
            self.assertEqual(cache.hits, 4)

    def test_smoke_capture_runs_without_step5_and_probe_refuses(self):
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            root = Path(tmp).resolve()
            output = root/'step6'
            upstream = root/'step45'
            upstream.mkdir()
            p = policy('s3')
            ledger = UploadLedger(root/'uploads.sqlite')
            settings = {'scope': 'd76', 'target_bytes': 15000,
                        'attention_smoke': {'prompts': 4, 'maximum_overhead': .05},
                        'upload': {'watch_seconds': .02, 'workers_per_model': 4, 'reconnect_seconds': 300,
                                   'pause_seconds': 900, 'alert_interval_seconds': 1800, 'alerts_per_day': 5}}
            model = tiny('qwen2', torch.bfloat16)
            spec = SimpleNamespace(name='fixture', revision='tiny', architecture='qwen2', n_layers=2,
                                   layer_module_path='model.layers')
            train = [encoded('tiny', 'train', i) for i in range(2)]
            validation = [encoded('tiny', 'validation', i) for i in range(2)]
            bundle = {'rows': train+validation, 'train': train, 'validation': validation,
                      'authorized': lambda r: None, 'design': {}, 'geometry_draws': [], 'fit': {}}
            stop = Event()
            uploader = Thread(target=serve, kwargs={'model': 'fixture', 'output': output, 'ledger': ledger,
                                                    'policy': p, 'settings': settings['upload'], 'stop': stop,
                                                    'factory': MemoryS3})
            MemoryS3.objects, MemoryS3.calls, MemoryS3.fail = {}, [], False
            uploader.start()
            cleanup.callback(uploader.join, 3)
            cleanup.callback(stop.set)

            def context(path, *args, **kwargs):
                return driver.packed_archive.make_tarpack(path, {'run.json': b'{}'})

            with (patch.object(driver, 'checked_bundle', return_value=(spec, bundle, {}, {}, {})),
                  patch.object(driver, 'checked_gpu', return_value=({}, {})),
                  patch.object(driver, '_selected_collected', return_value={}),
                  patch.object(driver.packed_context, 'enrich_rows', side_effect=lambda rows, _: rows),
                  patch.object(driver, 'load_model', return_value=(model, None)),
                  patch.object(driver.packed_context, 'context_pack', side_effect=context),
                  patch.object(driver, 'transport', side_effect=MemoryS3)):
                value = driver.capture(root, upstream, output, {'device': 'cpu', 'score_directories': []}, p, settings, ledger, smoke=True)
            self.assertEqual((value['status'], value['prompts']), ('RESTORE_MATCH', 4))
            self.assertFalse(list(upstream.glob('**/step05.json')))
            matrix = np.ones((2, 16), dtype=np.float32)
            span = driver.packed_probe.export_span(output, {'layer': 0}, (train, validation), (matrix, matrix),
                                                  ledger, p)
            self.assertIn(span['key'], MemoryS3.objects)
            self.assertTrue(any('exploratory-validation-0.safetensors' in key for key in MemoryS3.objects))
            self.assertTrue(list(output.glob('*.index.json')))
            with (patch.object(driver, 'git_revision', return_value='a'*40),
                  self.assertRaisesRegex(Blocked, 'Missing.*step04.json')):
                driver.probe(root, upstream, output, {'model': 'fixture'}, p)
            stop.set()
            uploader.join(3)
            self.assertFalse(uploader.is_alive())


    def test_o29_twenty_prompt_restore_capture_probe_and_close(self):
        self._o29_flow(archive_batches=False)

    def test_o29_archive_batches_match_per_pack_and_resume(self):
        old, legacy = self._o29_flow(archive_batches=False)
        new, batched = self._o29_flow(archive_batches=True)
        self.assertEqual(old['sites'], new['sites'])
        self.assertGreater(legacy['probe_objects'], 0)
        self.assertEqual(batched['probe_objects'], 0)
        print({'fixture_storage_comparison': {'per_pack': legacy, 'tar_batches': batched}}, flush=True)

    def test_archive_batch_resumes_after_remote_receipt_before_local_commit(self):
        self._o29_flow(archive_batches=True, stop_before_commit=True)

    def test_optimized_reader_binds_original_and_resumes_completed_sites(self):
        self._o29_flow(archive_batches=False, resumable=True)

    def _o29_flow(self, *, archive_batches, stop_before_commit=False, resumable=False):
        with TemporaryDirectory() as tmp, ExitStack() as cleanup:
            root = Path(tmp).resolve()
            upstream = root/'upstream'
            o29_fixture(upstream)
            for filename in (driver.pre_freeze.CONTINUATION_AUTHORITY,):
                (root/filename).parent.mkdir(parents=True, exist_ok=True)
                (root/filename).write_bytes((upstream/filename).read_bytes())
            leaf = 'exploratory-batched' if archive_batches else 'exploratory-packed'
            output = root/leaf
            smoke = root/(leaf+'-smoke')
            if resumable:
                output = root/f'artifacts/job2/fixture/{leaf}'
                smoke = output.parent/(leaf+'-smoke')
            base_policy = policy('s3')
            storage = type(base_policy).model_validate({**base_policy.model_dump(), 'max_object_bytes': 2000000,
                                                        'reader_cache_bytes': 2000000, 'spool_bytes': 12000000})
            if resumable:
                base_policy = storage
                storage = storage.model_copy(update={'prefix': f'{storage.prefix}/{EARLIER}/fixture/{leaf}',
                                                    'transfer_interval_seconds': None})
            smoke_storage = storage.model_copy(update={'prefix': storage.prefix+'/smoke'})
            ledger = UploadLedger(root/'uploads.sqlite')
            settings = {'scope': 'd76', 'target_bytes': 15000,
                        'attention_smoke': {'prompts': 20, 'maximum_overhead': .05},
                        'upload': {'watch_seconds': .02, 'workers_per_model': 4, 'reconnect_seconds': 300,
                                   'pause_seconds': 900, 'alert_interval_seconds': 1800, 'alerts_per_day': 5}}
            if archive_batches:
                settings['archive_batches'] = True
            spec = SimpleNamespace(name='fixture', revision='tiny', architecture='qwen2', n_layers=2,
                                   layer_module_path='model.layers')
            with torch.random.fork_rng():
                torch.manual_seed(615)
                model = tiny('qwen2', torch.bfloat16)
            train, validation = ([{**encoded('tiny', split, i), 'geometry_payoffs': [{'positions': [1], 'amount': i+1}],
                                   'parsed_numbers': [i+1.], 'targets': {'ev': float(i)}, 'b_type': 'risky',
                                   'dissociation': i % 2 == 0} for i in range(12)] for split in ('train', 'validation'))
            bundle = {'rows': train+validation, 'train': train, 'validation': validation, 'profiles': [],
                      'authorized': lambda row: None, 'design': {}, 'geometry_draws': [.8, 1., 1.2], 'fit': {}}
            identity = {'steps45_commit': EARLIER, 'step6_commit': EARLIER,
                        'fit_recovery': 'FAIL', 'causal_headline': 'unresolved_C7_failed'}
            probe_settings = {'outer_folds': 3, 'inner_folds': 2, 'alpha_grid': [1.], 'curvature_grid': [.8, 1., 1.2]}
            config = {'model': 'fixture', 'device': 'cpu', 'score_directories': [], 'seed': 42}
            MemoryS3.objects, MemoryS3.calls, MemoryS3.fail = {}, [], False
            transfers = {'upload': [], 'restore': [], 'disk': []}

            def observe_disk():
                size = 0
                for path in output.rglob('*'):
                    try:
                        if path.is_file():
                            size += path.stat().st_size
                    except FileNotFoundError:
                        continue
                transfers['disk'].append(size)

            class TimedS3(MemoryS3):
                def put(self, path, key):
                    start = perf_counter()
                    value = super().put(path, key)
                    if Path(path).is_relative_to(output):
                        transfers['upload'].append(perf_counter()-start)
                        observe_disk()
                    return value

                def get(self, ref, path):
                    start = perf_counter()
                    super().get(ref, path)
                    if Path(path).is_relative_to(smoke):
                        transfers['restore'].append(perf_counter()-start)

            def context(path, *args, **kwargs):
                return driver.packed_archive.make_tarpack(path, {'run.json': b'{}'})

            def upload(directory, scoped, upload_ledger=ledger):
                stop = Event()
                worker = Thread(target=serve, kwargs={'model': 'fixture', 'output': directory, 'ledger': upload_ledger,
                                                       'policy': scoped, 'settings': settings['upload'],
                                                       'stop': stop, 'factory': TimedS3})
                worker.start()
                cleanup.callback(worker.join, 3)
                cleanup.callback(stop.set)

            upload(smoke, smoke_storage)
            upload(output, storage)
            with (patch.object(driver, 'checked_bundle', side_effect=lambda *_: (spec, bundle, dict(identity), {}, probe_settings)),
                  patch.object(driver, 'git_revision', return_value=EARLIER),
                  patch.object(driver, 'checked_gpu', return_value=({}, {})),
                  patch.object(driver, '_selected_collected', return_value={}),
                  patch.object(driver.packed_context, 'enrich_rows', side_effect=lambda rows, _: rows),
                  patch.object(driver, 'load_model', return_value=(model, None)),
                  patch.object(driver.packed_context, 'context_pack', side_effect=context),
                  patch.object(driver, 'transport', side_effect=TimedS3)):
                start = perf_counter()
                restore = driver.capture(root, upstream, smoke, config, smoke_storage, settings, ledger, smoke=True)
                smoke_seconds = perf_counter()-start
                self.assertEqual((restore['status'], restore['prompts']), ('RESTORE_MATCH', 20))
                if stop_before_commit:
                    def interrupt(path, raw):
                        if path.parent == output and path.name.endswith('.batch.json'):
                            raise InterruptedError('Fixture loss after remote receipt verification')
                        return _publish(path, raw)

                    with patch('econ_interp.shared.reports.review._publish', side_effect=interrupt):
                        with self.assertRaises(InterruptedError):
                            driver.capture(root, upstream, output, config, storage, settings, ledger, smoke=False)
                    self.assertTrue(list(output.glob('exploratory-train-*.safetensors')))
                start = perf_counter()
                if stop_before_commit:
                    with patch.object(driver.packed_capture, 'capture_pack', side_effect=AssertionError('recapture')):
                        capture = driver.capture(root, upstream, output, config, storage, settings, ledger, smoke=False)
                else:
                    capture = driver.capture(root, upstream, output, config, storage, settings, ledger, smoke=False)
                capture_seconds = perf_counter()-start
                self.assertEqual((capture['status'], capture['records']), ('CAPTURE_VERIFIED', 24))
                start = perf_counter()
                probes = driver.probe(root, upstream, output, config, storage, ledger)
                probe_seconds = perf_counter()-start
                if archive_batches:
                    for batch in capture['batches']:
                        self.assertFalse((output/batch['sealed']['archive']['file']).exists())
                    with patch.object(driver.packed_capture, 'capture_pack', side_effect=AssertionError('recapture')):
                        self.assertEqual(capture, driver.capture(
                            root, upstream, output, config, storage, settings, ledger, smoke=False))
                self.assertEqual({site['site']['role'] for site in probes['sites']}, {'a_span', 'answer_position'})
                closing = driver.close(upstream, output, config, storage, ledger)
                self.assertEqual(closing['status'], 'ALL_FILES_VERIFIED')
                self.assertEqual({gate['decision'] for gate in closing['verdicts'].values()}, {'UNRESOLVED'})
                self.assertEqual(read_json(output/'exploratory-upload-complete.json'), closing)
                if resumable:
                    analyzer = root/'analyzer'
                    analyzer_commit = 'c'*40
                    analyzer_output = analyzer/f'artifacts/job2/fixture/exploratory-optimized-{EARLIER}'
                    config_file = root/'job2-config/fixture.yaml'
                    _publish(config_file, canonical(config))
                    _publish(upstream/driver.pre_freeze.probe_path('fixture'), b'{}')
                    upload(analyzer_output, storage, UploadLedger(analyzer/'uploads.sqlite'))
                    original = {path: file_hash(path) for path in output.rglob('*')
                                if path.is_file() and path.name != 'exploratory-upload-status.json'}

                    def optimized(action):
                        return driver.preserved(analyzer, upstream, root, 'fixture', action,
                                                retain_features=True, expected_commit=analyzer_commit)

                    def interrupt(store, ident, record):
                        if store.root.name == 'exploratory-site-results' and list(store.root.glob('exploratory-*.json')):
                            raise InterruptedError('Fixture loss after one site')
                        return original_put(store, ident, record)

                    original_put = RecordStore.put
                    with (patch.object(driver, 'clean_commit',
                                       side_effect=lambda path: analyzer_commit if path == analyzer else EARLIER),
                          patch.object(driver, 'options', return_value={'ledger_path': 'uploads.sqlite'}),
                          patch.object(driver, 'policy_from_env', return_value=base_policy)):
                        self.assertEqual(optimized('verify')['status'], 'CAPTURE_INPUTS_VERIFIED')
                        self.assertEqual(optimized('benchmark')['record']['status'], 'EXACT_MATCH')
                        with patch.object(RecordStore, 'put', interrupt), self.assertRaises(InterruptedError):
                            optimized('probe')
                        with patch.object(TimedS3, 'get', side_effect=AssertionError('unexpected pack replay')):
                            improved = optimized('probe')
                            self.assertEqual(optimized('probe'), improved)
                        self.assertEqual(improved['performance_this_invocation']['resumed_sites'], 1)
                        self.assertEqual(improved['probe_downloads']['bytes'], 0)
                        for reference, candidate in zip(probes['sites'], improved['sites'], strict=True):
                            self.assertEqual({**reference, 'span_archive': None}, {**candidate, 'span_archive': None})
                        self.assertEqual(optimized('close')['status'], 'ALL_FILES_VERIFIED')
                        self.assertEqual(optimized('close')['analyzer_sha256'],
                                         read_json(analyzer_output/'exploratory-upload-complete.json')['analyzer_sha256'])
                    self.assertEqual(original, {path: file_hash(path) for path in original})
            metrics = {'capture_including_upload_seconds': capture_seconds, 'smoke_with_restore_seconds': smoke_seconds,
                       'probe_objects': probes['probe_downloads']['objects'],
                       'pack_seconds': sum(read_json(f)['performance']['seconds'] for f in output.glob('*.index.json')),
                       'probe_seconds': probe_seconds, 'tar_seconds': 0.,
                       'transport_upload_seconds': sum(transfers['upload']),
                       'smoke_transport_restore_seconds': sum(transfers['restore']),
                       'observed_disk_high_water_bytes': max(transfers['disk'], default=0)}
            if archive_batches:
                timing = [read_json(f) for f in output.glob('exploratory-batch-*.timing.json')]
                metrics.update(tar_seconds=sum(row['tar_seconds'] for row in timing),
                               upload_seconds=sum(row['upload_seconds'] for row in timing),
                               working_high_water_bytes=max(row['working_high_water_bytes'] for row in timing))
            return probes, metrics


if __name__ == '__main__':
    unittest.main()

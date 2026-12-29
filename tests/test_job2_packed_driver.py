"""The separate packed capture and probe actions with a tiny model and fake S3."""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from econ_interp.shared.guards import Blocked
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


if __name__ == '__main__':
    unittest.main()

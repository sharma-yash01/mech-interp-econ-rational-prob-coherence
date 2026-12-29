from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, Mock

from econ_interp.shared.io import read_json, write_json
from econ_interp.shared.storage_async import UploadLedger
from econ_interp.shared.upload_watch import Alerts, PackedUploader, UploadWatch
from econ_mechanistic.stage1.packed_capture import enqueue, restore
from econ_mechanistic.stage1.capture_stats import CaptureShape
from econ_mechanistic.stage1.packed_archive import capture_pack, plan_packs
from econ_interp.shared.models.registry import boundaries
from econ_mechanistic.shared.interventions import LiveInterventions
from test_job2_architectures import tiny
from test_job2_packed_archive import encoded
from test_storage import MemoryS3, policy
import torch


class UploadWatchTests(unittest.TestCase):
    def setUp(self):
        MemoryS3.objects, MemoryS3.calls, MemoryS3.fail = {}, [], False

    def test_stall_pauses_and_resumes_and_receipt_precedes_eviction_and_restart(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)/'model'
            output.mkdir()
            ledger = UploadLedger(Path(tmp)/'upload.sqlite')
            local = output/'pack'
            local.write_bytes(b'packed')
            storage = policy('s3')
            ref = enqueue(ledger, storage, local, evict=True)
            remote = PackedUploader(ledger, output, MemoryS3)
            reconnect, sns = Mock(wraps=remote.reconnect), MagicMock()
            alerts = Alerts(output/'alerts.json', 'tiny', 'fake-topic', sns, minimum_interval=1800, daily_limit=5)
            clock, free = Mock(return_value=1000), Mock(return_value=5000)
            watch = UploadWatch(output, ledger, alerts, reserve_bytes=200, reconnect_after=300, pause_after=900,
                                clock=clock, free_space=free)
            self.assertEqual(watch.check(reconnect), 'ACTIVE')
            clock.return_value += 300
            self.assertEqual(watch.check(reconnect), 'ACTIVE')
            reconnect.assert_called_once()
            sns.publish.assert_not_called()
            clock.return_value += 600
            self.assertEqual(watch.check(reconnect), 'PAUSED')
            sns.publish.assert_called_once()
            self.assertTrue(local.is_file())
            self.assertTrue(remote.step('upload'))
            self.assertTrue(local.is_file())
            self.assertNotIn(ref['receipt_key'], MemoryS3.objects)
            clock.return_value += 60
            self.assertEqual(watch.check(reconnect), 'ACTIVE')
            self.assertTrue(remote.step('verify'))
            self.assertIn(ref['receipt_key'], MemoryS3.objects)
            self.assertFalse(local.exists())
            restarted = PackedUploader(UploadLedger(ledger.path), output, MemoryS3)
            self.assertEqual(enqueue(ledger, storage, local, evict=True, payload=ref), ref)
            self.assertFalse(restarted.step('upload'))
            self.assertFalse(restarted.step('verify'))
            self.assertEqual(MemoryS3.calls.count(ref['key']), 1)
            self.assertEqual(MemoryS3.calls.count(ref['receipt_key']), 1)
            free.return_value = 100
            self.assertEqual(watch.check(reconnect), 'PAUSED')
            free.return_value = 5000
            write_json(output/'exploratory-upload-complete.json', {})
            clock.return_value += 1800
            self.assertEqual(watch.check(reconnect), 'COMPLETE')
            self.assertEqual(sns.publish.call_count, 2)
            self.assertEqual(read_json(watch.path)['verified_bytes'], len(b'packed'))

    def test_only_one_alert_per_problem_and_spacing_quota_across_restart(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'alerts.json'
            sns = MagicMock()
            sns.publish.side_effect = OSError('fixture')
            alerts = Alerts(path, 'tiny', None, sns, minimum_interval=1800, daily_limit=5)
            self.assertFalse(alerts.send('off', 0))
            sns.publish.assert_not_called()
            alerts.topic = 'topic'
            with self.assertLogs('econ_interp.shared.upload_watch', level='WARNING'):
                self.assertTrue(alerts.send('first', 0))
            self.assertFalse(alerts.send('early', 1799))
            self.assertFalse(alerts.send('first', 1900))
            alerts = Alerts(path, 'tiny', 'topic', sns, minimum_interval=1800, daily_limit=5)
            sns.publish.side_effect = None
            for i in range(1, 5):
                self.assertTrue(alerts.send(str(i), i*1800))
            self.assertFalse(alerts.send('daily limit', 5*1800))
            self.assertTrue(alerts.send('next day', 86400))
            self.assertEqual(sns.publish.call_count, 6)

    def test_corrupt_remote_stops_model_keeps_local_pack_and_other_lane_is_independent(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            storage = policy('s3')
            ledger = UploadLedger(root/'upload.sqlite')
            refs = {}
            for name in ('a', 'b'):
                path = root/name/name
                path.parent.mkdir()
                path.write_bytes(name.encode())
                refs[name] = enqueue(ledger, storage, path, evict=True)
            first = PackedUploader(ledger, root/'a', MemoryS3)
            first.step('upload')
            MemoryS3.objects[refs['a']['key']] = b'corrupt'
            with self.assertLogs('econ_interp.shared.storage_async', level='ERROR'):
                first.step('verify')
            alerts = Alerts(root/'a/alerts.json', 'tiny', None, minimum_interval=1800, daily_limit=5)
            first_watch = UploadWatch(root/'a', ledger, alerts, reserve_bytes=0, reconnect_after=300, pause_after=900)
            self.assertEqual(first_watch.check(first.reconnect), 'STOPPED')
            self.assertTrue((root/'a/a').exists())
            second = PackedUploader(ledger, root/'b', MemoryS3)
            self.assertTrue(second.step('upload'))
            self.assertTrue(second.step('verify'))
            self.assertFalse((root/'b/b').exists())

    def test_real_pack_roundtrip_against_fake_s3(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            model = tiny('qwen2', torch.bfloat16)
            kernel = LiveInterventions(model, 'fixture', authorize=lambda row: None)
            shape = CaptureShape.from_model(model, boundaries('qwen2', 2))
            pack, = plan_packs([encoded('fixture', 'train', 0)], shape, scope='d76', target_bytes=8192, attention=True)
            index = capture_pack(output, pack, shape, kernel, scope='d76', attention=True, run_sha256='fixture')
            path = output/index['payload']['file']
            original = path.read_bytes()
            storage = policy('s3')
            ledger = UploadLedger(output/'ledger.sqlite')
            ref = enqueue(ledger, storage, path, evict=True, payload=index['payload'])
            service = PackedUploader(ledger, output, MemoryS3)
            self.assertTrue(service.step('upload'))
            self.assertTrue(service.step('verify'))
            self.assertFalse(path.exists())
            with restore(output, ref, index, MemoryS3(storage)) as downloaded:
                self.assertEqual(downloaded.read_bytes(), original)
            self.assertFalse(downloaded.exists())


if __name__ == '__main__':
    unittest.main()

"""Offline retained-volume drains; no cloud resources or model loading."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from test_storage import MemoryS3, policy
from econ_interp.shared.io import digest, read_json
from econ_interp.shared.storage import single_writer
from econ_interp.shared.storage_async import AsyncObjectWriter, UploadService
from econ_interp.shared.storage_lifetime import collection_access
from econ_interp.shared.storage_transfer import transfer, main


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        MemoryS3.objects = {}; MemoryS3.calls = []; MemoryS3.fail = False
        self.writer = AsyncObjectWriter(self.root/'artifacts/job/residuals', policy('s3'),
                                        'scope', study_root=self.root)
        self.ref = self.writer.tensor(torch.arange(8))
        self.path = self.writer.root/self.ref['file']
        self.scope = 'artifacts/job'

    def call(self, action):
        return transfer(self.root, action, scope=self.scope, timeout=1, factory=MemoryS3)

    def test_drain_repeated_and_metadata_preserved(self):
        metadata = self.root/self.scope/'scores.json'; metadata.write_text('{"preserve":true}')
        value = self.call('status')
        self.assertGreater(value['pending_bytes'], 0)
        value = self.call('drain')
        self.assertEqual(value['destination_readback'], 'VERIFIED')
        self.assertEqual(value['experiment_completion'], 'UNCONFIRMED')
        self.assertFalse(self.path.exists()); self.assertTrue(metadata.exists())
        self.assertTrue(self.writer.ledger.path.exists())
        self.assertEqual(self.call('drain')['pending_bytes'], 0)
        self.assertEqual(self.call('verify')['verified_objects'], 1)

    def test_scope_does_not_drain_other_job(self):
        other = AsyncObjectWriter(self.root/'artifacts/other/residuals', policy('s3'),
                                  'other', study_root=self.root)
        ref = other.tensor(torch.arange(9))
        self.call('drain')
        self.assertTrue((other.root/ref['file']).exists())
        self.assertGreater(other.ledger.status(other.root)['pending_bytes'], 0)

    def test_active_collector_or_service_blocks(self):
        with collection_access(self.root):
            with self.assertRaises(ValueError): self.call('drain')
        with single_writer(self.writer.ledger.path.with_suffix('.service.lock')):
            with self.assertRaises(ValueError): self.call('drain')
        with collection_access(self.root, exclusive=True):
            with self.assertRaises(ValueError):
                with collection_access(self.root): pass

    def test_crash_after_receipt_before_eviction_recovers(self):
        service = UploadService(self.writer.ledger, MemoryS3)
        self.writer.ledger.expedite(); service.step('upload')
        original = Path.unlink
        def crash(path, *a, **kw):
            if path == self.path: raise KeyboardInterrupt()
            return original(path, *a, **kw)
        with patch.object(Path, 'unlink', crash):
            with self.assertRaises(KeyboardInterrupt): service.step('verify')
        # Simulate expiry of the crashed worker's lease, not a production override.
        with self.writer.ledger.db() as db: db.execute('UPDATE uploads SET lease=0')
        self.call('drain'); self.assertFalse(self.path.exists())

    def test_committed_duplicate_cleanup_and_verify_no_deletion(self):
        data = self.path.read_bytes(); self.call('drain'); self.path.write_bytes(data)
        self.call('verify'); self.assertTrue(self.path.exists())
        self.assertGreater(self.call('status')['reclaimable_local_bytes'], 0)
        self.call('drain'); self.assertFalse(self.path.exists())

    def test_corrupt_destination_preserves_local_duplicate(self):
        data = self.path.read_bytes(); self.call('drain'); self.path.write_bytes(data)
        MemoryS3.objects[self.ref['object']['key']] = b'corrupt'
        with self.assertRaises(ValueError): self.call('drain')
        self.assertEqual(self.path.read_bytes(), data)

    def test_missing_pending_source_fails_and_metadata_survives(self):
        self.path.unlink()
        with patch('econ_interp.shared.config.UPLOAD_DEFAULTS', {**__import__('econ_interp.shared.config', fromlist=['UPLOAD_DEFAULTS']).UPLOAD_DEFAULTS,
                                              'attempts':1}):
            with self.assertRaises(OSError): self.call('drain')
        self.assertTrue(self.writer.ledger.path.exists())

    def test_receipt_corruption_detected(self):
        self.call('drain')
        ref = self.ref['object']; receipt = self.path.parent/(digest(ref['key'])+'.receipt.json')
        receipt.write_text('{}')
        with self.assertRaises(ValueError): self.call('verify')

    def test_timeout_does_not_clear_pending_lease(self):
        with self.writer.ledger.db() as db: db.execute('UPDATE uploads SET lease=99999999999')
        with self.assertRaises(TimeoutError): self.call('drain')
        self.assertTrue(self.path.exists())

    def test_empty_scope_not_success(self):
        value = transfer(self.root, 'status', scope='artifacts/absent', factory=MemoryS3)
        self.assertEqual(value['status'], 'NO_MATCHING_OBJECTS')
        with self.assertRaises(ValueError): transfer(self.root, 'drain', scope='artifacts/absent', factory=MemoryS3)

    def test_cli_failure_report(self):
        report = self.root/'reports/transfers/failure.json'
        code = main(['verify','--root',str(self.root),'--scope',self.scope,'--report',str(report)])
        self.assertEqual(code, 1); self.assertEqual(read_json(report)['status'], 'FAILED')

    def test_completed_job_handoff_only_on_drain(self):
        from econ_interp.shared.config import RunConfig
        # Use a validated synthetic run supplied by the existing schema tests below
        # via a mock: this test targets the handoff routing, not scientific acceptance.
        (self.root/self.scope/'complete.json').write_text('{}')
        (self.root/self.scope/'resolved_config.json').write_text('{}')
        from types import SimpleNamespace
        with patch.object(RunConfig, 'model_validate', return_value=SimpleNamespace(output_path=self.scope)), \
                patch('econ_interp.shared.storage_handoff.sync_job', return_value={'status':'JOB_HANDOFF_COMMITTED'}) as sync:
            value = self.call('drain')
            self.assertEqual(value['experiment_completion'], 'COMPLETED_JOB_HANDOFF_VERIFIED')
            sync.assert_called_once()
            self.call('verify'); sync.assert_called_once()

    def test_failed_upload_keeps_payload(self):
        from econ_interp.shared.config import UPLOAD_DEFAULTS
        MemoryS3.fail = True
        with patch('econ_interp.shared.config.UPLOAD_DEFAULTS', {**UPLOAD_DEFAULTS, 'attempts':1}):
            with self.assertRaises(OSError): self.call('drain')
        self.assertTrue(self.path.exists())
        self.assertEqual(self.call('status')['failed_objects'], 1)

    def test_metadata_cannot_be_marked_evictable(self):
        metadata = self.root/self.scope/'scores.json'; metadata.write_text('retain')
        with self.writer.ledger.db() as db:
            db.execute('UPDATE uploads SET path=?', (str(metadata),))
        with self.assertRaises(ValueError): self.call('drain')
        self.assertEqual(metadata.read_text(), 'retain')

    def test_report_validation_happens_before_drain(self):
        with self.assertRaises(SystemExit):
            main(['drain','--root',str(self.root),'--scope',self.scope,
                  '--report',str(self.root/'records.json')])
        self.assertTrue(self.path.exists())

    def test_cli_import_does_not_load_model_runtime(self):
        import subprocess
        import sys
        import platform
        prefix = ['arch', '-arm64'] if sys.platform == 'darwin' and platform.machine() == 'arm64' else []
        value = subprocess.run([*prefix, sys.executable, '-c',
            "import sys; import econ_interp.shared.storage_transfer; assert 'torch' not in sys.modules; assert 'transformers' not in sys.modules"],
            capture_output=True, text=True)
        self.assertEqual(value.returncode, 0, value.stderr)

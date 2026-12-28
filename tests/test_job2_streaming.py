from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import torch

from econ_interp.shared.io import file_hash, write_json
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.storage import StoragePolicy
from econ_interp.shared.storage_async import AsyncObjectWriter, UploadLedger, UploadService, options, reserve_capture
from econ_mechanistic.shared.fixture_drivers import Fixture
from econ_mechanistic.stage1 import archive_probe
from scripts.verify_job2_archive import verify
from test_v26_drivers import ROOT, config, row


def policy(destination):
    return StoragePolicy(backend="filesystem", filesystem_root=str(destination), prefix="fixture/residual",
                         transfer_interval_seconds=.001, chunk_tokens=4, max_object_bytes=16384,
                         spool_bytes=65536, reserve_bytes=0, reader_cache_bytes=16384, workers=1, queue_objects=2,
                         attempts=1, retry_seconds=0., timeout_seconds=5, remote_budget_bytes=10**8)


class Step6Streaming(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name).resolve()
        self.root = self.path/"study"
        self.root.mkdir()
        destination = self.path/"durable"
        destination.mkdir(mode=0o700)
        self.policy = policy(destination)
        self.ledger = UploadLedger(self.root/options()["ledger_path"])
        mounted = patch("econ_interp.shared.storage_filesystem.os.path.ismount", side_effect=lambda p: Path(p) == destination)
        mounted.start()
        self.addCleanup(mounted.stop)

    def test_source_is_retained_until_verification_and_spool_reservations_block(self):
        writer = AsyncObjectWriter(self.root/"archive", self.policy, "fixture", study_root=self.root)
        ref = writer.tensor(torch.zeros(4, 2), "residual")
        source = writer.root/ref["file"]
        service = UploadService(self.ledger)
        self.ledger.expedite()
        self.assertTrue(service.step("upload"))
        self.assertTrue(source.exists())
        self.assertTrue(service.step("verify"))
        self.assertFalse(source.exists())
        ready, released = threading.Event(), threading.Event()

        def wait_for_room():
            ready.set()
            with reserve_capture(self.ledger, self.policy, self.policy.spool_bytes//2):
                released.set()

        with ThreadPoolExecutor() as executor:
            with reserve_capture(self.ledger, self.policy, self.policy.spool_bytes):
                future = executor.submit(wait_for_room)
                self.assertTrue(ready.wait(2))
                self.assertFalse(released.wait(.1))
            future.result(timeout=5)
        self.assertTrue(released.is_set())

    def test_probe_reads_verified_shards_and_resumes_without_forwarding(self):
        fixture = Fixture(config(), self.root/"reports/fixtures/streaming", ROOT)
        rows = [{**row(i), "attention_mask": [1, 1, 1, 1], "model_revision": fixture.kernel.revision} for i in range(2)]
        layers = boundaries("llama", 2)
        storage = {"dtype": "float32", "shard_bytes": 4096, "metadata_bytes": 4096,
                   "temporary_bytes": 4096, "io_bytes_per_second": 10**6}
        output = self.root/"archive"
        stop = threading.Event()
        worker = threading.Thread(target=UploadService(self.ledger).run, args=(stop,), daemon=True)
        worker.start()
        try:
            records, _, first = archive_probe.archive(fixture.kernel, self.root, output, rows, layers, storage,
                                                       storage_policy=self.policy)
            self.assertFalse(list((output/"shards").glob("*.safetensors")))
            self.assertEqual(self.ledger.status(output)["status"], "REMOTE_VERIFIED")
            transfers = {"objects": 0, "bytes": 0}
            values = archive_probe.features(output, records, rows, "layer.0.output", "a_final", transfers=transfers)
            self.assertEqual(values.shape, (2, 8))
            self.assertEqual(transfers["objects"], 2)
            self.assertGreater(transfers["bytes"], 0)
            write_json(self.root/"archive-index.json", {
                "fixture": False, "model": "fixture", "revision": fixture.kernel.revision,
                "archive_directory": output.name, "records": first,
                "archive_identity_sha256": file_hash(output/"records/identity.json"),
                "storage_sha256": file_hash(output/"storage.json")})
            restore = verify(self.root, sample_download=1)
            self.assertEqual((restore["status"], restore["records"]), ("ARCHIVE_SAMPLE_VERIFIED", 1))
            self.assertEqual(restore["download"]["objects"], len(layers))
            with patch.object(fixture.kernel, "forward", side_effect=AssertionError("a verified row was recomputed")):
                _, _, second = archive_probe.archive(fixture.kernel, self.root, output, rows, layers, storage,
                                                      storage_policy=self.policy)
            self.assertEqual(first, second)
        finally:
            stop.set()
            worker.join(timeout=5)
        self.assertFalse(worker.is_alive())

    def test_upload_failure_blocks_new_capture_and_preserves_local_data(self):
        writer = AsyncObjectWriter(self.root/"archive", self.policy, "failure", study_root=self.root)
        ref = writer.tensor(torch.zeros(4, 2), "residual")
        service = UploadService(self.ledger)
        self.ledger.expedite()
        with patch.object(service, "client", side_effect=PermissionError("fixture denied")), \
                self.assertLogs("econ_interp.shared.storage_async", level="ERROR"):
            self.assertTrue(service.step("upload"))
        self.assertEqual(self.ledger.status(writer.root)["status"], "FAILED")
        self.assertTrue((writer.root/ref["file"]).exists())
        with self.assertRaisesRegex(OSError, "Upload failure"):
            with reserve_capture(self.ledger, self.policy, 4096):
                self.fail("capture proceeded after upload failure")

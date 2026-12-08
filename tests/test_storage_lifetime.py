"""Deterministic collector/evictor overlaps for both async transports."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
from test_storage import policy, MemoryS3
from econ_interp.shared.io import file_hash
from econ_interp.shared.storage import materialized_object
from econ_interp.shared.storage_async import AsyncObjectWriter, UploadService
from econ_interp.shared.storage_filesystem import Filesystem
from econ_interp.shared.storage_lifetime import object_lock


class LifetimeTests(unittest.TestCase):
    def test_process_lock_and_crash_release(self):
        import subprocess
        import sys
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'object'
            script = '''
import os, sys
from econ_interp.shared.storage_lifetime import object_lock
print('ready', flush=True)
with object_lock(sys.argv[1]):
    print('acquired', flush=True)
    os._exit(0)
'''
            with object_lock(path):
                child = subprocess.Popen([sys.executable, '-c', script, str(path)], stdout=subprocess.PIPE, text=True)
                self.assertEqual(child.stdout.readline().strip(), 'ready')
                self.assertIsNone(child.poll())
            out, _ = child.communicate(timeout=10)
            self.assertEqual(out.strip(), 'acquired')
            self.assertEqual(child.returncode, 0)
            with object_lock(path): pass

    def test_duplicate_enqueue_and_reader_overlap(self):
        for backend in ('s3', 'filesystem'):
            for boundary in ('reuse', 'enqueue', 'reader'):
                with self.subTest(backend=backend, boundary=boundary), tempfile.TemporaryDirectory() as d, ExitStack() as stack:
                    root = Path(d).resolve(); mount = root/'mount'; mount.mkdir()
                    stack.enter_context(patch('econ_interp.shared.storage_filesystem.os.path.ismount', return_value=True))
                    MemoryS3.objects = {}; MemoryS3.calls = []; MemoryS3.fail = False
                    p = policy(backend, **({'filesystem_root': str(mount), 'prefix': 'fixture/run', 'transfer_interval_seconds': 60.0} if backend == 'filesystem' else {}))
                    factory = Filesystem if backend == 'filesystem' else MemoryS3
                    stack.enter_context(patch('econ_interp.shared.storage_async.transport', side_effect=factory))
                    writer = AsyncObjectWriter(root/'local'/'archive', p, 'scope', study_root=root/'local')
                    tensor = torch.arange(8)
                    ref = writer.tensor(tensor)
                    for i in range(p.queue_objects+1): writer.tensor(tensor+i+1)
                    service = UploadService(writer.ledger, factory)
                    writer.ledger.expedite(); service.step('upload')
                    path = writer.root/ref['file']
                    started = threading.Event()
                    original_lock = object_lock
                    from contextlib import contextmanager
                    @contextmanager
                    def observed_lock(target):
                        if threading.current_thread() is not threading.main_thread(): started.set()
                        with original_lock(target): yield
                    stack.enter_context(patch('econ_interp.shared.storage_async.object_lock', observed_lock))
                    with ThreadPoolExecutor(max_workers=1) as pool:
                        if boundary == 'reader':
                            with materialized_object(writer.root, ref) as local:
                                future = pool.submit(service.step, 'verify')
                                self.assertTrue(started.wait(5)); self.assertFalse(future.done())
                                self.assertEqual(file_hash(local), ref['sha256'])
                        else:
                            # Pause at a real hash boundary while the verifier attempts eviction.
                            module = 'econ_interp.shared.storage' if boundary == 'reuse' else 'econ_interp.shared.storage_async'
                            futures = []
                            def checked_hash(target):
                                if Path(target) == path and not futures:
                                    futures.append(pool.submit(service.step, 'verify'))
                                    self.assertTrue(started.wait(5)); self.assertFalse(futures[0].done())
                                return file_hash(target)
                            with patch(module+'.file_hash', side_effect=checked_hash):
                                if boundary == 'reuse': self.assertEqual(writer.tensor(tensor), ref)
                                else: writer.ledger.enqueue(path, p, ref['object'], evict=True)
                            future = futures[0]
                        self.assertTrue(future.result(timeout=5))
                    self.assertFalse(path.exists())
                    writer.ledger.enqueue(path, p, ref['object'], evict=True)
                    with materialized_object(writer.root, ref) as restored:
                        self.assertEqual(file_hash(restored), ref['sha256'])
                    # Reuse after eviction and cache loss must remain idempotent.
                    writer.objects.clear()
                    self.assertEqual(writer.tensor(tensor), ref)
                    self.assertFalse(path.exists())
                    path.write_bytes(b'corrupt replacement')
                    with self.assertRaises(ValueError):
                        writer.ledger.enqueue(path, p, ref['object'], evict=True)
                    self.assertTrue(path.exists())

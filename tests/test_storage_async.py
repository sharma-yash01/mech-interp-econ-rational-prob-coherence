"""Persistent async upload verification and crash recovery without AWS access."""
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import torch
from test_storage import policy,MemoryS3
from econ_interp.shared.storage_async import AsyncObjectWriter,UploadService,UploadLedger,SDK
from econ_interp.shared.io import read_json,file_hash


class AsyncStorage(unittest.TestCase):
    def setUp(self): MemoryS3.objects={};MemoryS3.calls=[];MemoryS3.fail=False

    def test_pooled_transport_checks_private_access_before_any_export(self):
        from unittest.mock import MagicMock
        from econ_interp.shared.storage_async import transport,_CLIENTS
        with patch.dict(_CLIENTS,{},clear=True),patch('econ_interp.shared.storage_async.SDK') as factory:
            client=MagicMock();factory.return_value=client
            self.assertIs(transport(policy('s3')),client)
            self.assertIs(transport(policy('s3')),client)
            client.check_private.assert_called_once()

    def test_producer_has_no_network_calls_and_verifier_owns_eviction(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); archive=root/'archive';archive.mkdir()
            writer=AsyncObjectWriter(archive,policy('s3'),'fixture',study_root=root)
            ref=writer.tensor(torch.arange(8));writer.flush_local()
            self.assertFalse(MemoryS3.calls)
            self.assertTrue((archive/ref['file']).exists())
            self.assertEqual(writer.ledger.status()['status'],'UPLOADS_PENDING')
            service=UploadService(writer.ledger,MemoryS3)
            service.step('upload')
            self.assertTrue((archive/ref['file']).exists())
            self.assertEqual(writer.ledger.lookup(policy('s3'),ref['object'])['state'],'REMOTE_VERIFIED')
            service.step('verify')
            self.assertFalse((archive/ref['file']).exists())
            self.assertIn(ref['object']['receipt_key'],MemoryS3.objects)
            self.assertEqual(writer.ledger.wait(0)['status'],'REMOTE_VERIFIED')
            self.assertEqual(UploadLedger(writer.ledger.path).status()['pending_bytes'],0)

    def test_failure_retains_local_capture_and_retries_without_inference(self):
        import random
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'a';archive.mkdir()
            writer=AsyncObjectWriter(archive,policy('s3'),'scope',study_root=root)
            ref=writer.tensor(torch.arange(3));service=UploadService(writer.ledger,MemoryS3)
            MemoryS3.fail=True
            experimental_rng = random.getstate()
            with patch('econ_interp.shared.storage_async.random.SystemRandom.uniform',return_value=0):
                service.step('upload')
            self.assertEqual(random.getstate(), experimental_rng)
            self.assertTrue((archive/ref['file']).exists())
            MemoryS3.fail=False
            service=UploadService(UploadLedger(writer.ledger.path),MemoryS3)
            service.step('upload');service.step('verify')
            self.assertEqual(writer.ledger.wait(0)['status'],'REMOTE_VERIFIED')

    def test_wait_timeout_and_failed_state_are_distinct(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'a';archive.mkdir()
            writer=AsyncObjectWriter(archive,policy('s3'),'scope',study_root=root)
            ref=writer.tensor(torch.arange(3))
            with self.assertRaises(TimeoutError):writer.ledger.wait(0)
            row=writer.ledger.claim('upload');writer.ledger.failed(row,ValueError('checksum mismatch'))
            self.assertEqual(writer.ledger.status()['status'],'FAILED')
            with self.assertRaises(OSError):writer.ledger.wait(0)
            self.assertTrue((archive/ref['file']).exists())

    def test_duplicate_enqueue_and_atomic_aggregate_reservation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'a';archive.mkdir()
            writer=AsyncObjectWriter(archive,policy('s3'),'scope',study_root=root)
            first=writer.tensor(torch.arange(3));second=writer.tensor(torch.arange(3))
            self.assertEqual(first,second)
            self.assertEqual(writer.ledger.status()['states'],{'LOCAL_SEALED':1})
            self.assertTrue(writer.ledger.reserve('gpu1',30000,policy('s3')))
            self.assertFalse(writer.ledger.reserve('gpu2',40000,policy('s3')))
            writer.ledger.release('gpu1')
            self.assertTrue(writer.ledger.reserve('gpu2',40000,policy('s3')))

    def test_sdk_low_level_calls_and_conditional_checksum_contract(self):
        from unittest.mock import MagicMock
        import base64
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'object';path.write_bytes(b'abc');sha=file_hash(path)
            client=MagicMock();client.head_object.return_value={'ContentLength':3,'ChecksumSHA256':base64.b64encode(bytes.fromhex(sha)).decode(),'VersionId':'v'}
            api=SDK(policy('s3'),client)
            ref=api.put(path,'y1/private/object')
            self.assertEqual(ref['version_id'],'v')
            args=client.put_object.call_args.kwargs
            self.assertEqual(args['IfNoneMatch'],'*');self.assertEqual(args['ExpectedBucketOwner'],'123456789012')
            self.assertEqual(args['ChecksumSHA256'],base64.b64encode(bytes.fromhex(sha)).decode())

    def test_receipt_resolves_pinned_version_after_local_eviction_and_lost_put_response(self):
        import base64,hashlib,io
        class Conditional(Exception):
            response={'Error':{'Code':'PreconditionFailed'}}
        class Client:
            def __init__(self):self.objects={};self.lose=True
            def put_object(self,**kwargs):
                key=kwargs['Key'];data=kwargs['Body'].read()
                if key in self.objects:raise Conditional()
                self.objects[key]=data
                if self.lose:self.lose=False;raise TimeoutError('response lost after durable PUT')
                return {}
            def head_object(self,**kwargs):
                data=self.objects[kwargs['Key']]
                return {'ContentLength':len(data),'ChecksumSHA256':base64.b64encode(hashlib.sha256(data).digest()).decode(),'VersionId':'version-'+hashlib.sha256(data).hexdigest()}
            def get_object(self,**kwargs):return {'Body':io.BytesIO(self.objects[kwargs['Key']])}
            def get_public_access_block(self,**kwargs):return {'PublicAccessBlockConfiguration':{k:True for k in ('BlockPublicAcls','IgnorePublicAcls','BlockPublicPolicy','RestrictPublicBuckets')}}
            def get_bucket_location(self,**kwargs):return {'LocationConstraint':'us-west-2'}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);archive=root/'a';archive.mkdir()
            writer=AsyncObjectWriter(archive,policy('s3'),'scope',study_root=root)
            ref=writer.tensor(torch.arange(8));api=SDK(policy('s3'),Client())
            service=UploadService(writer.ledger,lambda _:api)
            service.step('upload');service.step('verify')
            self.assertEqual(writer.ledger.status()['status'],'REMOTE_VERIFIED')
            self.assertFalse((archive/ref['file']).exists())
            from econ_interp.shared.storage import materialized_object
            with patch('econ_interp.shared.storage_async.transport',return_value=api),materialized_object(archive,ref) as path:
                self.assertEqual(file_hash(path),ref['sha256'])

    def test_payload_requests_leave_capacity_for_completion(self):
        from econ_interp.shared.config import UPLOAD_DEFAULTS
        with tempfile.TemporaryDirectory() as d,patch.dict(UPLOAD_DEFAULTS,{'maximum_host_requests':2,'reserved_completion_requests':1}):
            ledger=UploadLedger(Path(d)/'uploads.sqlite')
            self.assertTrue(ledger.acquire_io('payload','payload'))
            self.assertFalse(ledger.acquire_io('extra-payload','payload'))
            self.assertTrue(ledger.acquire_io('head','completion'))
            self.assertFalse(ledger.acquire_io('extra-head','completion'))
            ledger.release_io('head');self.assertTrue(ledger.acquire_io('manifest','completion'))

    def test_remote_artifact_exchange_across_roots_and_concurrent_imports(self):
        from concurrent.futures import ThreadPoolExecutor
        from econ_interp.shared.fleet import export_files,import_files
        with tempfile.TemporaryDirectory() as a,tempfile.TemporaryDirectory() as b,patch('econ_interp.shared.storage_async.transport',side_effect=MemoryS3):
            root=Path(a);(root/'records').mkdir();(root/'records/index.json').write_text('{"fixture":true}')
            (root/'scores.bin').write_bytes(b'x'*40000)
            bundle=export_files(root,['records/index.json','scores.bin'],policy('s3'),'fixture')
            target=Path(b)
            with ThreadPoolExecutor(max_workers=4) as pool:
                results=list(pool.map(lambda _:import_files(target,bundle),range(4)))
            self.assertEqual((target/'scores.bin').read_bytes(),(root/'scores.bin').read_bytes())
            self.assertTrue(all(set(r)=={'records/index.json','scores.bin'} for r in results))

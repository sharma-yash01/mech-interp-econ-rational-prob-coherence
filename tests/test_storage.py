# Wiring: Exercises econ_interp.shared.io, econ_interp.shared.storage, econ_interp.shared.storage_estimate via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Exact-consolidation and durable-store fault tests; no AWS or study inference."""
import base64
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.storage import (StoragePolicy, ObjectWriter, S3, policy_from_env,
                        materialized_object, verify_object, single_writer, storage_budget)


def policy(backend='local', **overrides):
    return StoragePolicy(backend=backend,chunk_tokens=2,max_object_bytes=16384,
        spool_bytes=65536,reserve_bytes=0,reader_cache_bytes=16384,
        workers=1,queue_objects=2,attempts=2,retry_seconds=0.0,timeout_seconds=5,
        remote_budget_bytes=10**12,
        **({'bucket':'fixture-bucket','partition':'aws','region':'us-west-2',
            'owner':'123456789012','prefix':'y1/private','encryption':'AES256'} if backend=='s3' else {}),**overrides)


class MemoryS3:
    objects={}
    calls=[]
    fail=False
    def __init__(self,p): self.policy=p
    def check_private(self): pass
    def put(self,path,key):
        if self.fail: raise OSError('expired credentials')
        data=Path(path).read_bytes(); sha=file_hash(path)
        if key in self.objects and self.objects[key]!=data: raise ValueError('immutable collision')
        self.objects[key]=data; self.calls.append(key)
        return {'schema_version':1,'key':key,'sha256':sha,'size_bytes':len(data),'version_id':'fixture-v1'}
    def verify(self,ref):
        import hashlib
        data=self.objects.get(ref['key'])
        if data is None: raise FileNotFoundError('missing object')
        if len(data)!=ref['size_bytes'] or hashlib.sha256(data).hexdigest()!=ref['sha256']:
            raise ValueError('remote corruption')
    def get(self,ref,path):
        self.verify(ref); Path(path).write_bytes(self.objects[ref['key']])


class StorageTests(unittest.TestCase):
    def setUp(self): MemoryS3.objects={}; MemoryS3.calls=[]; MemoryS3.fail=False

    def test_environment_arn_and_validation(self):
        p=policy('s3')
        env={'Y1_STORAGE_'+k.upper():str(v) for k,v in p.model_dump().items() if k in ('backend','chunk_tokens','max_object_bytes','spool_bytes','reserve_bytes','reader_cache_bytes','workers','queue_objects','attempts','retry_seconds','timeout_seconds','remote_budget_bytes')}
        env.update({'Y1_S3_'+k.upper():str(v) for k,v in p.model_dump().items() if k in ('bucket','partition','region','owner','prefix','encryption')})
        self.assertEqual(policy_from_env(env).bucket_arn,'arn:aws:s3:::fixture-bucket')
        for name,value in [('Y1_S3_BUCKET','arn:aws:s3:::bucket'),('Y1_S3_PREFIX','../escape'),('Y1_S3_PARTITION','aws-cn'),('Y1_S3_OWNER','bad')]:
            with self.subTest(name=name),self.assertRaises(ValueError): policy_from_env({**env,name:value})
        with self.assertRaises(ValueError): policy_from_env({})
        with self.assertRaises(ValueError): StoragePolicy.model_validate({**p.model_dump(),'spool_bytes':1})

    def test_exact_dtype_shape_dedup_and_near_equal_retention(self):
        with tempfile.TemporaryDirectory() as d:
            writer=ObjectWriter(d,policy(),'scope')
            x=torch.arange(8,dtype=torch.float32)
            a=writer.tensor(x); b=writer.tensor(x.clone())
            self.assertEqual(a,b)
            y=x.clone(); y[-1]+=1
            c=writer.tensor(y); other=writer.tensor(x.reshape(2,4))
            self.assertNotEqual(a['sha256'],c['sha256']); self.assertNotEqual(a['sha256'],other['sha256'])
            self.assertEqual(len(list((Path(d)/'shards').iterdir())),3)
            self.assertEqual(writer.stats['objects_reused'],1)

    def test_eviction_remote_read_corruption_and_offline_copy(self):
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage.S3',MemoryS3):
            writer=ObjectWriter(d,policy('s3'),'scope'); writer.begin()
            ref=writer.tensor(torch.arange(8)); writer.drain()
            self.assertFalse((Path(d)/ref['file']).exists())
            state=read_json(next(p for p in (Path(d)/'journal').glob('*.json') if not p.name.endswith('.pending.json') and p.name!='local-partial.json'))
            self.assertEqual(state['state'],'LOCAL_EVICTABLE')
            with materialized_object(d,ref) as path:
                self.assertEqual(file_hash(path),ref['sha256'])
                offline=Path(d)/ref['file']; offline.write_bytes(path.read_bytes())
            self.assertFalse((Path(d)/'reader-cache/object.safetensors').exists())
            with patch.object(MemoryS3,'verify',side_effect=AssertionError('offline')):
                verify_object(d,ref)
            offline.unlink(); MemoryS3.objects[ref['object']['key']]=b'bad'
            with self.assertRaises(ValueError): verify_object(d,ref)

    def test_expired_credentials_retain_sealed_data_and_recover(self):
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage.S3',MemoryS3):
            p=policy('s3'); writer=ObjectWriter(d,p,'scope'); MemoryS3.fail=True
            ref=writer.tensor(torch.ones(5))
            with self.assertRaises(OSError): writer.drain()
            self.assertTrue((Path(d)/ref['file']).exists())
            MemoryS3.fail=False
            resumed=ObjectWriter(d,p,'scope'); resumed.begin(); resumed.drain()
            self.assertFalse((Path(d)/ref['file']).exists())
            verify_object(d,ref)

    def test_crash_at_each_commit_transition_is_recoverable(self):
        states=['LOCAL_SEALED','UPLOADING','REMOTE_VERIFIED','MANIFEST_COMMITTED','LOCAL_EVICTABLE']
        for stop in states:
            with self.subTest(stop=stop),tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage.S3',MemoryS3):
                p=policy('s3'); writer=ObjectWriter(d,p,'scope'); original=write_json
                def fail(path,value):
                    original(path,value)
                    if value.get('state')==stop: raise OSError('crash')
                with patch('econ_interp.shared.storage.write_json',side_effect=fail):
                    ref=writer.tensor(torch.ones(5))
                    with self.assertRaises(OSError): writer.drain()
                resumed=ObjectWriter(d,p,'scope'); resumed.begin(); resumed.drain()
                # Even a crash just after LOCAL_EVICTABLE preserves valid local
                # bytes until next reuse; it never invalidates the remote object.
                verify_object(d,ref)

    def test_duplicate_supervisor_and_budget_bounds(self):
        with tempfile.TemporaryDirectory() as d:
            with single_writer(Path(d)/'lock'):
                with self.assertRaises(ValueError):
                    with single_writer(Path(d)/'lock'): pass
            writer=ObjectWriter(d,policy(),'scope')
            with self.assertRaises(ValueError): writer.tensor(torch.zeros(20000))
        with self.assertRaises(OSError): storage_budget({'required_bytes':10**13},policy('s3'),metadata_bytes=0,temporary_bytes=0)

    def test_aws_calls_use_service_checksum_conditional_put_and_owner(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'object'; path.write_bytes(b'abc')
            p=policy('s3'); api=S3(p); sha=file_hash(path)
            h={'ContentLength':3,'ChecksumSHA256':base64.b64encode(bytes.fromhex(sha)).decode(),'VersionId':'v1'}
            with patch.object(api,'call',side_effect=[FileNotFoundError(),{},h]) as call:
                ref=api.put(path,p.prefix+'/object')
                put=call.call_args_list[1].args
                self.assertIn('--if-none-match',put); self.assertIn('--checksum-sha256',put)
                self.assertEqual(ref['version_id'],'v1')
            with patch.object(api,'head',return_value={'ContentLength':3,'ETag':'ignored','Metadata':{'sha256':sha}}):
                with self.assertRaises(ValueError): api.verify(ref)
            with self.assertRaises(ValueError): api.validate_key('elsewhere/object')

    def test_cumulative_budget_and_split_namespace_isolation(self):
        from econ_interp.shared.storage import reserve_remote
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/'_supervisor.lock').touch()
            p=policy('s3').model_copy(update={'remote_budget_bytes':100})
            reserve_remote(root/'a',{'raw_required_bytes':60},p)
            reserve_remote(root/'a',{'raw_required_bytes':60},p) # idempotent reservation
            with self.assertRaises(OSError): reserve_remote(root/'b',{'raw_required_bytes':60},p)
            writer=ObjectWriter(root,policy(),'train')
            a=writer.tensor(torch.ones(4)); writer.namespace='validation'; b=writer.tensor(torch.ones(4))
            self.assertEqual(a['sha256'],b['sha256']); self.assertNotEqual(a['file'],b['file'])

    def test_bounded_parallel_queue_pauses_until_upload_can_finish(self):
        import threading
        import time
        entered=threading.Event(); release=threading.Event()
        class Stalled(MemoryS3):
            def put(self,path,key):
                entered.set()
                if not release.wait(3): raise OSError('test upload timed out')
                return super().put(path,key)
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage.S3',Stalled):
            p=policy('s3').model_copy(update={'workers':2})
            writer=ObjectWriter(d,p,'scope')
            writer.tensor(torch.ones(4)); writer.tensor(torch.ones(5))
            self.assertTrue(entered.wait(1)); finished=threading.Event(); errors=[]
            def next_object():
                try: writer.tensor(torch.ones(6))
                except BaseException as exc: errors.append(exc)
                finally: finished.set()
            thread=threading.Thread(target=next_object); thread.start()
            try:
                self.assertFalse(finished.wait(.05))
                self.assertLessEqual(sum(p.stat().st_size for p in (Path(d)/'shards').glob('*')),writer.policy.spool_bytes)
            finally:
                release.set(); thread.join(3); writer.drain()
            self.assertTrue(finished.is_set()); self.assertFalse(errors)

    def test_local_joint_archives_share_physical_objects(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); pool=root/'objects'
            a=root/'turn-a'; b=root/'turn-b'; a.mkdir(); b.mkdir()
            first=ObjectWriter(a,policy(),'same-run-split',object_pool=pool)
            second=ObjectWriter(b,policy(),'same-run-split',object_pool=pool)
            x=first.tensor(torch.arange(8)); y=second.tensor(torch.arange(8))
            self.assertEqual((a/x['file']).stat().st_ino,(b/y['file']).stat().st_ino)

    def test_metadata_only_shape_model_matches_real_family_shapes(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM,LlamaConfig,LlamaForCausalLM,Gemma2Config,Gemma2ForCausalLM
        from types import SimpleNamespace
        from econ_interp.shared.storage_estimate import ShapeModel
        from econ_interp.shared.components import sites,shape
        from econ_interp.shared.storage import chunk_count
        for arch,C,M in [('qwen2',Qwen2Config,Qwen2ForCausalLM),('llama',LlamaConfig,LlamaForCausalLM),('gemma2',Gemma2Config,Gemma2ForCausalLM)]:
            hf=C(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
            c=SimpleNamespace(architecture=arch,n_layers=2,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj')
            model=M(hf); metadata=ShapeModel(c,hf)
            for site in sites(c,['residual','qkv','heads','attention','mlp','normalization'],True):
                self.assertEqual(shape(site,9,model,c),shape(site,9,metadata,c))
        self.assertEqual(chunk_count([1,5,16],1,1048576,2,policy()),3)

    def test_partial_is_never_uploaded(self):
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage.S3',MemoryS3):
            writer=ObjectWriter(d,policy('s3'),'scope')
            with patch('safetensors.torch.save_file',side_effect=OSError('disk full')):
                with self.assertRaises(OSError): writer.tensor(torch.ones(5))
            self.assertEqual(read_json(Path(d)/'journal/local-partial.json')['state'],'LOCAL_PARTIAL')
            self.assertFalse(MemoryS3.objects)
            resumed=ObjectWriter(d,policy('s3'),'scope'); resumed.begin(); resumed.drain()

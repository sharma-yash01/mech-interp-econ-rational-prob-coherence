"""Intact storage and controlled background-write faults; toy tensors only."""
from contextlib import ExitStack, nullcontext, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file
from support import TinyModel
from test_storage import policy, MemoryS3
from test_local_collection import run_settings
from econ_interp.shared.config import RunConfig, parallel_settings
from econ_interp.shared.recording import ResidualSession
from econ_interp.shared.batching import forward, overlap_batches, local_write_window, local_memory_budget, write_groups
from econ_interp.shared.capture_pipeline import CopyPipeline
from econ_interp.shared.intact import entries
from econ_interp.shared.storage import ObjectWriter, chunk_count
from econ_interp.shared.storage_transfer import transfer


def fake_cuda(stack):
    """Exercise the actual queue/commit code with CPU copies, not a CUDA claim."""
    stream=SimpleNamespace(device='cuda:0',wait_stream=lambda other:None)
    event=SimpleNamespace(record=lambda stream:None,synchronize=lambda:None)
    stack.enter_context(patch('torch.cuda.Stream',return_value=stream))
    stack.enter_context(patch('torch.cuda.current_stream',return_value=stream))
    stack.enter_context(patch('torch.cuda.stream',side_effect=lambda stream:nullcontext()))
    stack.enter_context(patch('torch.cuda.Event',return_value=event))
    original=torch.empty
    def empty(*args,**kwargs):
        kwargs.pop('pin_memory',None)
        return original(*args,**kwargs)
    stack.enter_context(patch('torch.empty',side_effect=empty))
    stack.enter_context(patch.object(torch.Tensor,'record_stream',lambda *args:None))


class IntactTests(unittest.TestCase):
    def setUp(self):
        self.stack=ExitStack();self.addCleanup(self.stack.close)
        self.root=Path(self.stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.stack.enter_context(redirect_stdout(StringIO()))
        self.model=TinyModel().eval().requires_grad_(False)
        self.model.config=SimpleNamespace(output_attentions=False)
        self.config=SimpleNamespace(architecture='qwen2',n_layers=2,d_model=8,layer_module_path='model.layers',revision='a'*40,tokenizer_revision='b'*40)

    def session(self, directory='archive', backend='local'):
        raw=run_settings();raw.update(parallel=parallel_settings(),storage=policy(backend,representation='intact_tensor_v1').model_dump())
        run=RunConfig.model_validate(raw)
        meta={f't{i}':dict(id=f't{i}',prompt_id=f'p{i}',problem_id=f'p{i}',ledger_id=f'p{i}',split='pilot',condition='independent',
            model_revision=self.config.revision,tokenizer_revision=self.config.tokenizer_revision,
            input_ids=list(range(1,n+1)),offsets=[],attention_mask=[1]*n,answer_position=n-1,body_start=0,prefill_start=None,
            run_id='c'*64,candidate_id=None,intervention_id=None) for i,n in enumerate((3,5))}
        return ResidualSession(self.root,self.root/directory,self.model,self.config,run,{},meta,{f'p{i}':{None:f't{i}'} for i in range(2)})

    def run_prompt(self,session,i):
        return forward(self.model,[{'input_ids':session.metadata[f't{i}']['input_ids']}],0,'cpu',[(session,f'p{i}',None)])

    def test_intact_residual_direct_files_and_replay(self):
        from econ_interp.shared.cache.cache import read_slice, verify_record
        s=self.session();self.run_prompt(s,0)
        record=s.archive.store.get('t0');self.assertNotIn('chunks',record)
        self.assertEqual(len(entries(record)),len(s.boundaries))
        for item in entries(record):
            self.assertNotIn('recipe',item)
            value=load_file(str(s.archive.root/item['file']))['residual']
            self.assertEqual(list(value.shape),[1,3,self.config.d_model])
            sliced=list(read_slice(s.archive.root,record,item['boundary']['name'],1,3))
            torch.testing.assert_close(sliced[0][1],value[0,1:3],atol=0,rtol=0)
        verify_record(s.archive.root,record)

    def test_background_writes_overlap_forward_and_preserve_bytes(self):
        fake_cuda(self.stack)
        synchronous=self.session('sync'); async_session=self.session('async')
        expected=[self.run_prompt(synchronous,i) for i in range(2)]
        pipeline=CopyPipeline('cuda:0',65536,1,workspace_copies=2,borrow_admission=True)
        async_session.local_write_pipeline=pipeline
        entered=threading.Event();release=threading.Event()
        original=ObjectWriter.tensor
        def slow(writer,*a,**kw):
            if writer.root==async_session.archive.root:
                entered.set()
                if not release.wait(10):raise TimeoutError('test release missing')
            return original(writer,*a,**kw)
        try:
            with patch.object(ObjectWriter,'tensor',slow):
                actual=self.run_prompt(async_session,0)
                self.assertTrue(entered.wait(5))
                second=self.run_prompt(async_session,1)
                self.assertIsNone(async_session.archive.store.get('t0'))
                self.assertIsNone(async_session.archive.store.get('t1'))
                release.set();pipeline.close()
            for i,logits in enumerate((actual,second)):
                torch.testing.assert_close(logits,expected[i],atol=0,rtol=0)
                a=entries(async_session.archive.store.get(f't{i}'))
                b=entries(synchronous.archive.store.get(f't{i}'))
                self.assertEqual([v['sha256'] for v in a],[v['sha256'] for v in b])
        finally:
            release.set()
            if not pipeline.closed:pipeline.close()
            del async_session.local_write_pipeline

    def test_background_failure_blocks_capture_commits(self):
        fake_cuda(self.stack);s=self.session()
        pipeline=CopyPipeline('cuda:0',65536,1,workspace_copies=2,borrow_admission=True)
        s.local_write_pipeline=pipeline
        try:
            with patch.object(ObjectWriter,'tensor',side_effect=OSError('disk full')):
                with self.assertRaises((OSError,RuntimeError)):
                    self.run_prompt(s,0);pipeline.close()
            self.assertIsNone(s.archive.store.get('t0'))
        finally:
            if not pipeline.closed:
                try:pipeline.close()
                except (OSError,RuntimeError):pass
            del s.local_write_pipeline

    def test_intact_upload_eviction_and_direct_remote_readback(self):
        MemoryS3.objects={};MemoryS3.fail=False
        s=self.session(backend='s3');self.run_prompt(s,0)
        record=s.archive.store.get('t0')
        transfer(self.root,'drain',scope='archive',factory=MemoryS3)
        for item in entries(record):
            self.assertFalse((s.archive.root/item['file']).exists())
            target=self.root/'direct.safetensors'
            MemoryS3(s.run.storage).get(item['object'],target)
            self.assertEqual(list(load_file(str(target))['residual'].shape),item['shape'])
        self.assertEqual(transfer(self.root,'verify',scope='archive',factory=MemoryS3)['destination_readback'],'VERIFIED')

    def test_intact_shape_limit_rejects_instead_of_chunking(self):
        p=policy(representation='intact_tensor_v1')
        self.assertEqual(chunk_count([1,3,8],1,4,4,p),1)
        with self.assertRaisesRegex(ValueError,'splitting is forbidden'):
            chunk_count([1,2000,8],1,4,4,p)

    def test_new_representation_cannot_resume_old_archive(self):
        ObjectWriter(self.root,policy(),'scope')
        with self.assertRaisesRegex(ValueError,'identity mismatch'):
            ObjectWriter(self.root,policy(representation='intact_tensor_v1'),'scope')

    def test_manifest_rejects_recipes_and_chunk_lists(self):
        for record in [{'representation':'intact_tensor_v1','chunks':[]},
                       {'representation':'intact_tensor_v1','tensors':[{'recipe':{}}]}]:
            with self.assertRaises(ValueError):entries(record)

    def test_async_settings_fail_closed(self):
        s=self.session();raw=s.run.model_dump()
        raw['parallel'].update(asynchronous_local_writes=True)
        with self.assertRaises(ValueError):RunConfig.model_validate(raw)
        raw['device']='cuda:0';raw['parallel']['local_write_buffer_bytes']=65536
        RunConfig.model_validate(raw)
        raw['recording']['storage_dtype']='bfloat16'
        with self.assertRaises(ValueError):RunConfig.model_validate(raw)

    def test_worker_memory_share_and_workspace(self):
        run=SimpleNamespace(parallel={**parallel_settings(),'local_write_buffer_bytes':300},device='cuda:0')
        with patch('psutil.virtual_memory',return_value=SimpleNamespace(available=1000)),patch.dict('os.environ',{'Y1_HOST_GPU_WORKERS':'2'}):
            with self.assertRaises(MemoryError):local_memory_budget(run)
        fake_cuda(self.stack)
        p=CopyPipeline('cuda:0',16,1,workspace_copies=2)
        try:
            with self.assertRaises(MemoryError):p.submit([torch.zeros(3)],lambda value:None)
        finally:p.close()

    def test_window_drains_on_exception_and_group_order(self):
        fake_cuda(self.stack);s=self.session()
        run=s.run.model_copy(update={'device':'cuda:0','parallel':{**s.run.parallel,'asynchronous_local_writes':True,'local_write_buffer_bytes':65536}})
        with self.assertRaisesRegex(ValueError,'stop'):
            with local_write_window(run,[s]) as pipeline:
                self.run_prompt(s,0)
                raise ValueError('stop')
        self.assertTrue(pipeline.closed)
        self.assertFalse(hasattr(s,'local_write_pipeline'))
        self.assertIsNotNone(s.archive.store.get('t0'))
        self.assertEqual(list(write_groups([1,2,3,4,5],2)),[[1,2],[3,4],[5]])

    def test_compute_ahead_and_ordered_exposure(self):
        from concurrent.futures import ThreadPoolExecutor
        events=[];pool=ThreadPoolExecutor(1)
        class Pipeline:
            computed_batches=durable_batches=peak_pending_batches=0
            def check(self):pass
            def submit_task(self,callback):return pool.submit(callback)
        try:
            out=overlap_batches([1,2],lambda batch:events.append(batch) or batch,Pipeline())
            self.assertEqual(next(out),(1,1));self.assertEqual(events,[1,2])
            self.assertEqual(next(out),(2,2))
        finally:pool.shutdown()

    def test_intact_components_have_no_reconstruction_for_dense_families(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM,LlamaConfig,LlamaForCausalLM,Gemma2Config,Gemma2ForCausalLM
        from econ_interp.shared.components import ComponentSession,read_component
        for arch,C,M in [('qwen2',Qwen2Config,Qwen2ForCausalLM),('llama',LlamaConfig,LlamaForCausalLM),('gemma2',Gemma2Config,Gemma2ForCausalLM)]:
            for dtype in ('float32','bfloat16'):
                with self.subTest(arch=arch,dtype=dtype):
                    cfg=C(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
                    cfg._attn_implementation='eager';model=M(cfg).to(getattr(torch,dtype)).eval().requires_grad_(False)
                    config=SimpleNamespace(architecture=arch,n_layers=1,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj',revision='a'*40,tokenizer_revision='b'*40)
                    raw=run_settings();raw.update(capture='components',precision=dtype,parallel=parallel_settings(),storage=policy(representation='intact_tensor_v1').model_dump())
                    raw['recording'].update(components=['residual','qkv','attention','heads','mlp','normalization'],storage_dtype=dtype)
                    run=RunConfig.model_validate(raw)
                    meta={'t':dict(id='t',prompt_id='p',problem_id='p',ledger_id='p',split='pilot',condition='independent',model_revision='a'*40,tokenizer_revision='b'*40,input_ids=[1,2,3],offsets=[],attention_mask=[1]*3,answer_position=2,body_start=0,prefill_start=None,run_id='c'*64,candidate_id=None,intervention_id=None)}
                    session=ComponentSession(self.root,self.root/(arch+dtype),model,config,run,{},meta,{'p':{None:'t'}})
                    logits=forward(model,[{'input_ids':[1,2,3]}],0,'cpu',[(session,'p',None)])
                    record=session.archive.store.get('t')
                    self.assertNotIn('chunks',record)
                    self.assertEqual(len(entries(record)),len(session.boundaries))
                    for item in entries(record):
                        direct=load_file(str(session.archive.root/item['file']))['activation']
                        self.assertEqual(list(direct.shape),session.archive.identity['shapes']['t'][item['boundary']['name']])
                        torch.testing.assert_close(read_component(session.archive.root,record,item['boundary']['name']),direct,atol=0,rtol=0)
                    normalized=read_component(session.archive.root,record,'readout.normalized')
                    with torch.inference_mode():replay=model.lm_head(normalized)
                    cap=getattr(cfg,'final_logit_softcapping',None)
                    if cap:replay=torch.tanh(replay/cap)*cap
                    torch.testing.assert_close(replay,logits,atol=0,rtol=0)

    def test_byte_backpressure_and_independent_worker_queues(self):
        from concurrent.futures import ThreadPoolExecutor
        fake_cuda(self.stack)
        a=CopyPipeline('cuda:0',16,1,workspace_copies=2)
        b=CopyPipeline('cuda:0',16,1,workspace_copies=2)
        blocked=threading.Event();release=threading.Event();second_submitted=threading.Event()
        def slow(values):
            blocked.set()
            if not release.wait(10):raise TimeoutError('fixture release missing')
        try:
            a.submit([torch.zeros(2)],slow);self.assertTrue(blocked.wait(3))
            # A blocked disk writer must not own the second worker's queue lock.
            b.submit_task(lambda:second_submitted.set()).result(timeout=3)
            self.assertTrue(second_submitted.is_set())
            with ThreadPoolExecutor(1) as pool:
                submitted=threading.Event()
                def second():
                    a.submit([torch.zeros(2)],lambda values:None);submitted.set()
                task=pool.submit(second)
                self.assertFalse(submitted.wait(0.05))
                release.set();task.result(timeout=3)
            a.close();b.close()
            self.assertLessEqual(a.peak_bytes,16)
            self.assertGreater(a.wait_seconds,0)
        finally:
            release.set()
            if not a.closed:a.close()
            if not b.closed:b.close()

    def test_partial_file_failure_can_be_recomputed(self):
        s=self.session()
        original=ObjectWriter._seal
        failed=False
        def fail_before_publish(writer,*args,**kwargs):
            nonlocal failed
            if not failed:
                failed=True
                raise OSError('simulated interruption before atomic publish')
            return original(writer,*args,**kwargs)
        with patch.object(ObjectWriter,'_seal',fail_before_publish):
            with self.assertRaises(OSError):self.run_prompt(s,0)
        self.assertIsNone(s.archive.store.get('t0'))
        self.run_prompt(s,0)
        self.assertIsNotNone(s.archive.store.get('t0'))

    def test_checkpoint_admission_covers_background_window(self):
        from econ_interp.shared.checkpoint import borrowed_admission,_local
        old=getattr(_local,'depth',0)
        with borrowed_admission():self.assertGreater(_local.depth,0)
        self.assertEqual(_local.depth,old)

    def test_handoff_materializes_full_tensor_files(self):
        from econ_interp.shared.io import file_hash
        from econ_interp.shared.storage_handoff import materialize_handoff
        MemoryS3.objects={};MemoryS3.fail=False
        s=self.session(backend='s3');self.run_prompt(s,0)
        transfer(self.root,'drain',scope='archive',factory=MemoryS3)
        remote=MemoryS3(s.run.storage)
        manifest={'schema_version':1,'kind':'y1.remote_job_handoff','policy':s.run.storage.resolved(),'files':{}}
        for path in [s.archive.store.path('t0'),s.archive.root/'storage.json']:
            key='y1/private/metadata/'+path.name
            ref=remote.put(path,key)
            manifest['files'][str(path.relative_to(self.root))]={'size_bytes':path.stat().st_size,'sha256':file_hash(path),'parts':[ref]}
        from econ_interp.shared.io import write_json
        location=self.root/'handoff.json';write_json(location,manifest)
        destination=self.root/'restored'
        with patch('econ_interp.shared.storage_handoff.S3',MemoryS3):
            self.assertEqual(materialize_handoff(location,destination)['status'],'MATERIALIZED')
        record=s.archive.store.get('t0')
        for item in entries(record):
            self.assertTrue((destination/'archive'/item['file']).is_file())
            self.assertEqual(list(load_file(str(destination/'archive'/item['file']))['residual'].shape),item['shape'])

    def test_checkpoint_exclusive_waits_for_background_writes(self):
        from concurrent.futures import ThreadPoolExecutor
        from econ_interp.shared.checkpoint import admission
        fake_cuda(self.stack);s=self.session()
        run=s.run.model_copy(update={'device':'cuda:0','parallel':{**s.run.parallel,'asynchronous_local_writes':True,'local_write_buffer_bytes':65536}})
        finished=threading.Event()
        with patch.dict('os.environ',{'Y1_CHECKPOINT_CONFIG':'fixture','Y1_ROOT':str(self.root)}),patch('econ_interp.shared.checkpoint.fence'):
            with ThreadPoolExecutor(1) as pool:
                with admission(self.root):
                    with local_write_window(run,[s]):
                        self.run_prompt(s,0)
                        def checkpoint():
                            with admission(self.root,exclusive=True,timeout=3):
                                self.assertIsNotNone(s.archive.store.get('t0'))
                                finished.set()
                        waiting=pool.submit(checkpoint)
                        self.assertFalse(finished.wait(0.05))
                waiting.result(timeout=3)
        self.assertTrue(finished.is_set())

    @unittest.skipUnless(torch.cuda.is_available(),'Native CUDA/EBS apparatus acceptance requires a GPU host')
    def test_native_cuda_intact_background_window(self):
        s=self.session();s.model.to('cuda:0')
        run=RunConfig.model_validate({**s.run.model_dump(),'device':'cuda:0',
            'parallel':{**s.run.parallel,'asynchronous_local_writes':True,'local_write_buffer_bytes':1024**2}})
        s.run=run
        with local_write_window(run,[s]):
            forward(s.model,[{'input_ids':[1,2,3]}],0,'cuda:0',[(s,'p0',None)])
        self.assertIsNotNone(s.archive.store.get('t0'))

"""Batched capture/readout and joint history acceptance on tiny local HF models."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import torch

from econ_interp.shared.config import RunConfig, parallel_settings
from econ_interp.shared.batching import batches,forward
from econ_interp.shared.components import ComponentSession,read_component
from test_local_collection import run_settings


class Parallel(unittest.TestCase):
    def test_independent_and_joint_collectors_execute_real_batches_and_resume(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM
        from test_joint import fixtures,ChatTokenizer
        from econ_interp.shared.collection import execute
        from econ_interp.shared.io import write_json,read_json
        from econ_interp.shared.response_protocol import PROTOCOL
        from econ_interp.shared.release import verify_joint_handoff
        records,schedule=fixtures()
        records += [{**records[0],'id':'p2','problem_id':'p2','ledger_id':'l2','body':'Question 2\nAnswer:'},
                    {**records[1],'id':'p3','problem_id':'p3','ledger_id':'l3','body':'Question 3\nAnswer:'}]
        schedule['sequences'].append({'id':'other','prompt_ids':['p2','p3']})
        tokenizer=ChatTokenizer()
        hf=Qwen2Config(vocab_size=256,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=512)
        hf._attn_implementation='eager';model=Qwen2ForCausalLM(hf).eval().requires_grad_(False)
        config=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40,
            architecture='qwen2',n_layers=2,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj',
            model_dump=lambda:{'revision':'a'*40,'name':'fixture'},label_sets={},verified_label_ids={})
        selection={'selected_prompt_ids':[r['id'] for r in records],'units':{r['id']:{'split':'pilot'} for r in records}}
        def inputs(root,run):return config,records,{'run':run.model_dump(exclude={'resume'}),'selection':selection,'stimuli_manifest':'c'*64}
        for capture in ('off','residual','components'):
            with self.subTest(capture=capture),tempfile.TemporaryDirectory() as d,redirect_stdout(StringIO()),patch('econ_interp.shared.collection.inputs',side_effect=inputs),patch('econ_interp.shared.collection.load_model',return_value=(model,tokenizer)),patch('econ_interp.shared.collection.load_tokenizer',return_value=tokenizer),patch('econ_interp.shared.collection.inspect_runtime',return_value={'fixture':'cpu'}):
                root=Path(d);raw=run_settings();raw.update(capture=capture,parallel=parallel_settings(),batch_size=2,candidate_batch_size=2,response_protocol=PROTOCOL,output_path='exploratory-baseline')
                if capture=='off':raw['recording']={}
                elif capture=='components':raw['recording']['components']=['residual','qkv','heads','attention','mlp','normalization']
                run=RunConfig.model_validate(raw)
                self.assertEqual(execute(root,run,preflight=True)['status'],'PASS')
                result=execute(root,run)
                self.assertEqual(result['prompt_count'],4);self.assertEqual(result['effective_choice_batch_size'],2)
                again=execute(root,run);self.assertEqual(again['reused_prompts'],4)
                write_json(root/'sequence.json',schedule)
                joint=RunConfig.model_validate({**raw,'context_mode':'joint','sequence_manifest':'sequence.json','output_path':'exploratory-joint'})
                self.assertEqual(execute(root,joint,preflight=True)['status'],'PASS')
                self.assertEqual(execute(root,joint)['prompt_count'],4)
                self.assertEqual(execute(root,joint)['prompt_count'],4)
                self.assertEqual(verify_joint_handoff(root/joint.output_path)['status'],'SEMANTICALLY_VERIFIED')

    def test_batched_component_rows_equal_unpadded_forwards(self):
        from transformers import Qwen2Config,Qwen2ForCausalLM,LlamaConfig,LlamaForCausalLM,Gemma2Config,Gemma2ForCausalLM
        for arch,C,M in [('qwen2',Qwen2Config,Qwen2ForCausalLM),('llama',LlamaConfig,LlamaForCausalLM),('gemma2',Gemma2Config,Gemma2ForCausalLM)]:
            with self.subTest(arch=arch),tempfile.TemporaryDirectory() as d,redirect_stdout(StringIO()):
                hf=C(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
                hf._attn_implementation='eager'; model=M(hf).eval().requires_grad_(False)
                config=SimpleNamespace(architecture=arch,n_layers=2,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj',revision='a'*40,tokenizer_revision='b'*40)
                raw=run_settings();raw.update(capture='components',batch_size=2,candidate_batch_size=2,parallel=parallel_settings())
                raw['recording']['components']=['residual','qkv','heads','attention','mlp','normalization']
                run=RunConfig.model_validate(raw)
                meta={f't{i}':dict(id=f't{i}',prompt_id=f'p{i}',problem_id=f'p{i}',ledger_id=f'p{i}',split='pilot',model_revision='a'*40,tokenizer_revision='b'*40,input_ids=list(range(1,n+1)),offsets=[],attention_mask=[1]*n,answer_position=n-1,body_start=0,prefill_start=None,run_id='c'*64,candidate_id=None,intervention_id=None) for i,n in enumerate((3,5))}
                mapping={f'p{i}':{None:f't{i}'} for i in range(2)}
                batched=ComponentSession(d,Path(d)/'batch',model,config,run,{},meta,mapping)
                single=ComponentSession(d,Path(d)/'single',model,config,run,{},meta,mapping)
                enc=[{'input_ids':meta[f't{i}']['input_ids']} for i in range(2)]
                actual=forward(model,enc,0,'cpu',[(batched,f'p{i}',None) for i in range(2)])
                for i,n in enumerate((3,5)):
                    expected=forward(model,[enc[i]],0,'cpu',[(single,f'p{i}',None)])
                    torch.testing.assert_close(actual[i,:n],expected[0],atol=1e-6,rtol=1e-5)
                    a=batched.archive.store.get(f't{i}');b=single.archive.store.get(f't{i}')
                    for site in batched.boundaries:
                        torch.testing.assert_close(read_component(batched.archive.root,a,site.name),read_component(single.archive.root,b,site.name),atol=1e-6,rtol=1e-5)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

    def test_boundaries_and_deterministic_partition(self):
        lengths={0:5,1:3,2:4,3:2}
        a=list(batches(list(lengths),lengths.get,2,token_limit=8))
        self.assertEqual(a,list(batches(list(reversed(lengths)),lengths.get,2,token_limit=8)))
        self.assertEqual(sorted(i for b in a for i in b),list(lengths))
        self.assertTrue(all(len(b)*max(lengths[i] for i in b)<=8 for b in a))
        with self.assertRaises(MemoryError): list(batches([0],lengths.get,2,token_limit=4))

    def test_parallel_joint_matches_serial_history_and_resume(self):
        from test_joint import fixtures,ChatTokenizer
        from econ_interp.shared.joint import validate_schedule,collect_sequences,collect_sequences_batched
        from econ_interp.shared.io import RecordStore
        records,raw=fixtures();raw['sequences'].append({'id':'other','prompt_ids':['p1','p0']})
        schedule=validate_schedule(raw,records)
        config=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40)
        run=SimpleNamespace(purpose='exploratory')
        calls=[]
        def evaluate(r,e,menu,key,old):
            if old: return
            return ({'label_logits':[1,0],'conditional_probabilities':[.7,.3],'valid_label_mass':1} if r['labels'] else {'summed_log_probabilities':[-2,-1],'probabilities':[.3,.7]}),[]
        def many(items):
            calls.append(len(items));return [evaluate(*item,None) for item in items]
        with tempfile.TemporaryDirectory() as d:
            serial=collect_sequences(records,schedule,ChatTokenizer(),config,run,RecordStore(Path(d)/'serial',{}),evaluate)
            store=RecordStore(Path(d)/'batch',{})
            actual=collect_sequences_batched(records,schedule,ChatTokenizer(),config,run,store,evaluate,many,plan_directory=Path(d)/'plan')
            self.assertEqual({r['id']:r for r in actual},{r['id']:r for r in serial})
            self.assertEqual(calls,[2,2])
            again=collect_sequences_batched(records,schedule,ChatTokenizer(),config,run,store,evaluate,many,plan_directory=Path(d)/'plan')
            self.assertEqual(actual,again);self.assertEqual(calls,[2,2])

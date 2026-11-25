import unittest
import tempfile
from types import SimpleNamespace
from pathlib import Path
from contextlib import redirect_stdout
from io import StringIO
import torch
from y1.components import ComponentSession,read_component
from y1.config import RunConfig
from test_local_collection import run_settings


class Components(unittest.TestCase):
    def test_dense_architectures_capture_fidelity_and_head_decomposition(self):
        from transformers import LlamaConfig,LlamaForCausalLM,Qwen2Config,Qwen2ForCausalLM,Gemma2Config,Gemma2ForCausalLM
        for arch,C,M in [('llama',LlamaConfig,LlamaForCausalLM),('qwen2',Qwen2Config,Qwen2ForCausalLM),('gemma2',Gemma2Config,Gemma2ForCausalLM)]:
            with self.subTest(arch=arch),tempfile.TemporaryDirectory() as d,redirect_stdout(StringIO()):
                cfg=C(vocab_size=32,hidden_size=16,intermediate_size=24,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
                cfg._attn_implementation='eager'; model=M(cfg).eval().requires_grad_(False)
                ids=torch.tensor([[1,2,3,4]])
                with torch.inference_mode(): baseline=model(ids,use_cache=False).logits
                config=SimpleNamespace(architecture=arch,n_layers=2,d_model=16,n_heads=2,head_dim=8,layer_module_path='model.layers',attn_module_path='self_attn',o_proj_path='self_attn.o_proj',revision='a'*40,tokenizer_revision='b'*40)
                settings=run_settings(); settings['capture']='components'; settings['recording']['components']=['residual','qkv','heads','attention','mlp','normalization']
                run=RunConfig.model_validate(settings)
                meta={'t':dict(id='t',prompt_id='p',problem_id='p',ledger_id='p',split='pilot',model_revision='a'*40,tokenizer_revision='b'*40,input_ids=[1,2,3,4],offsets=[],attention_mask=[1]*4,answer_position=3,body_start=0,prefill_start=None,run_id='c'*64,candidate_id=None,intervention_id=None)}
                session=ComponentSession(d,Path(d)/'archive',model,config,run,{},meta,{'p':{None:'t'}})
                projected=[]
                handle=model.model.layers[0].self_attn.o_proj.register_forward_hook(lambda mod,args,out:projected.append(out.detach().clone()))
                try:
                    with torch.inference_mode(),session.capture('p'): actual=model(ids,use_cache=False).logits
                finally: handle.remove()
                torch.testing.assert_close(actual,baseline,atol=0,rtol=0)
                record=session.archive.store.get('t')
                heads=read_component(session.archive.root,record,'layer.0.heads.contributions')
                self.assertEqual(list(heads.shape),[1,4,2,16])
                bias=model.model.layers[0].self_attn.o_proj.bias
                torch.testing.assert_close(heads.sum(2)+(bias if bias is not None else 0),projected[0],atol=1e-7,rtol=1e-5)
                query=read_component(session.archive.root,record,'layer.0.q.attention_input')
                key=read_component(session.archive.root,record,'layer.0.k.attention_input')
                self.assertEqual(list(query.shape),[1,2,4,8])
                self.assertEqual(list(key.shape),[1,1,4,8])
                raw_query=read_component(session.archive.root,record,'layer.0.q.pre_rope').reshape(1,4,2,8).transpose(1,2)
                torch.testing.assert_close(query.square().sum(-1),raw_query.square().sum(-1),atol=1e-6,rtol=1e-5)
                pattern=read_component(session.archive.root,record,'layer.0.attention.pattern')
                torch.testing.assert_close(pattern.sum(-1),torch.ones_like(pattern.sum(-1)))
                normalized=read_component(session.archive.root,record,'readout.normalized')
                with torch.inference_mode(): replay=model.lm_head(normalized)
                cap=getattr(cfg,'final_logit_softcapping',None)
                if cap: replay=torch.tanh(replay/cap)*cap
                torch.testing.assert_close(replay,baseline)
                session.verify_references('p',session.references('p'))
                self.assertFalse(model.config.output_attentions)
                self.assertTrue(all(not m._forward_hooks and not m._forward_pre_hooks for m in model.modules()))

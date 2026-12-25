# Wiring: Exercises econ_interp.shared.models.registry, econ_interp.shared.cache.cache, econ_interp.shared.cache.estimate via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""Real HF architecture tests; no network, checkpoints or study data needed."""
import tempfile
import unittest
import torch
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.cache.cache import Archive,Capture,read_slice
from econ_interp.shared.cache.estimate import estimate,authorize


class HuggingFaceIntegration(unittest.TestCase):
    def test_all_registered_decoders(self):
        try:
            from transformers import LlamaConfig,LlamaForCausalLM,Qwen2Config,Qwen2ForCausalLM,Qwen3Config,Qwen3ForCausalLM,Gemma2Config,Gemma2ForCausalLM
        except (ImportError,OSError,RuntimeError) as exc:
            self.skipTest(f"Local HF dependencies unavailable: {exc}")
        for arch,cfg_type,model_type in [("llama",LlamaConfig,LlamaForCausalLM),("qwen2",Qwen2Config,Qwen2ForCausalLM),("qwen3",Qwen3Config,Qwen3ForCausalLM),("gemma2",Gemma2Config,Gemma2ForCausalLM)]:
            with self.subTest(architecture=arch):
                cfg=cfg_type(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=8)
                cfg._attn_implementation="eager"
                model=model_type(cfg).to(torch.bfloat16).eval().requires_grad_(False)
                ids=torch.tensor([[1,2,3]])
                with torch.inference_mode():expected=model(ids,use_cache=False).logits
                bs=boundaries(arch,2)
                with tempfile.TemporaryDirectory() as d:
                    est=authorize(d,estimate([3],[b.name for b in bs],16,64,4096,4096,1e6))
                    writer=Archive(d,{"model":f"fixture-{arch}"},est,study_root=d,fixture=True)
                    writer.begin({"id":"fixture","split":"fixture","attention_mask":[1,1,1]})
                    with torch.inference_mode(),Capture(model,bs,writer):actual=model(ids,use_cache=False).logits
                    result=writer.finish({})
                    torch.testing.assert_close(expected,actual)
                    residual=torch.cat([v for _,v in read_slice(d,result,"readout.normalized",0,3)])
                    with torch.inference_mode():out=model.lm_head(residual)
                    cap=getattr(cfg,"final_logit_softcapping",None)
                    if cap is not None:out=torch.tanh(out/cap)*cap
                    torch.testing.assert_close(out.float(),actual[0].float(),rtol=.03,atol=.03)

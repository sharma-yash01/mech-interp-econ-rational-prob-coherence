# Wiring: Exercises econ_interp.shared.runtime, econ_interp.shared.cache.cache, econ_interp.shared.cache.estimate via scripts/validate_local.py
# and unittest discovery; checks this part of the experiment before target acceptance.
"""Opt-in user-run CPU/MPS acceptance on a tiny random Qwen decoder.

No model downloads or study observations. A skipped test is not MPS acceptance.
"""
import os
from pathlib import Path
import tempfile
import unittest
import torch

from econ_interp.shared.runtime import inspect_runtime, synchronize
from econ_interp.shared.cache.cache import Archive, Capture, read_slice
from econ_interp.shared.cache.estimate import estimate, authorize
from econ_interp.shared.models.registry import boundaries


@unittest.skipUnless(os.environ.get("Y1_TEST_MPS")=="1","Set Y1_TEST_MPS=1 for explicit local MPS acceptance")
class MPSAcceptance(unittest.TestCase):
    def test_cpu_mps_batch_capture_and_saved_readout(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        inspect_runtime("mps","float32")
        cfg=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,
                       num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1)
        cfg._attn_implementation="eager"
        with torch.random.fork_rng():
            torch.manual_seed(43)
            model=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        ids=torch.tensor([[1,2,3],[4,5,6]])
        with torch.inference_mode(): cpu=model(ids,use_cache=False).logits
        model.to("mps")
        with torch.inference_mode(): batched=model(ids.to("mps"),use_cache=False).logits.cpu()
        torch.testing.assert_close(cpu,batched,rtol=1e-4,atol=1e-4)
        self.assertTrue(torch.equal(cpu.argmax(-1),batched.argmax(-1)))
        bs=boundaries("qwen2",2)
        with tempfile.TemporaryDirectory() as directory:
            est=authorize(directory,estimate([3],[b.name for b in bs],16,128,4096,4096,1e6,dtype="float32"))
            archive=Archive(directory,{"fixture":"mps-qwen"},est,study_root=directory,fixture=True)
            archive.begin({"id":"fixture","split":"fixture","attention_mask":[1,1,1]})
            with torch.inference_mode(),Capture(model,bs,archive):
                actual=model(ids[:1].to("mps"),use_cache=False).logits
            record=archive.finish({})
            torch.testing.assert_close(batched[:1],actual.cpu(),rtol=1e-4,atol=1e-4)
            hidden=torch.cat([value for _,value in read_slice(directory,record,"readout.normalized",0,3)])
            with torch.inference_mode(): replay=model.lm_head(hidden.to("mps"))
            torch.testing.assert_close(actual[0],replay,rtol=1e-4,atol=1e-4)
            self.assertTrue(all(c["dtype"]=="float32" and c["compute_dtype"]=="float32" for c in record["chunks"]))
        synchronize("mps")

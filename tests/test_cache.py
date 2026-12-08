# Wiring: Exercises econ_interp.shared.cache.cache, econ_interp.shared.cache.estimate, econ_interp.shared.models.registry via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from pathlib import Path
import tempfile
import unittest
import torch
from support import TinyModel
from econ_interp.shared.cache.cache import Archive,Capture,read_slice
from econ_interp.shared.cache.estimate import estimate,authorize
from econ_interp.shared.models.registry import boundaries


class Cache(unittest.TestCase):
    def test_capture_scores_reconstruction_and_bounded_shards(self):
        model=TinyModel().to(torch.bfloat16)
        bs=boundaries("llama",2)
        ids=torch.tensor([[65,66,67,0]])
        mask=torch.tensor([[1,1,1,0]])
        with torch.inference_mode():before=model(ids,mask).logits.clone()
        with tempfile.TemporaryDirectory() as d:
            est=authorize(d,estimate([3],[b.name for b in bs],8,32,4096,4096,1000000))
            writer=Archive(d,{"model":"tiny-fixture"},est,study_root=d,fixture=True)
            writer.begin({"id":"fixture","split":"fixture","attention_mask":[1,1,1,0],"input_ids":[65,66,67,0]})
            with torch.inference_mode(),Capture(model,bs,writer):after=model(ids,mask).logits
            self.assertTrue(torch.equal(before,after))
            result=writer.finish({"answer_position":2})
            self.assertTrue(all(c["shape"][0]*c["shape"][1]*2<=32 for c in result["chunks"]))
            slices=list(read_slice(d,result,"readout.normalized",0,3))
            residual=torch.cat([v for _,v in slices])
            with torch.inference_mode(): logits=model.lm_head(residual)
            torch.testing.assert_close(logits,before[0,:3],rtol=.01,atol=.01)
            first=list(read_slice(d,result,"layer.0.input",0,3))
            with torch.inference_mode(): embeddings=model.model.embed_tokens(ids)[0,:3]
            self.assertTrue(torch.equal(torch.cat([v for _,v in first]),embeddings))
            self.assertEqual(len(writer.store.get("fixture")["chunks"]),len(result["chunks"]))
            with self.assertRaises(ValueError):writer.begin({"id":"fixture"})
            path=Path(d)/result["chunks"][-1]["file"];path.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):list(read_slice(d,result,"readout.normalized",0,3))

    def test_incomplete_forward_does_not_commit(self):
        bs=boundaries("llama",2)
        with tempfile.TemporaryDirectory() as d:
            est=authorize(d,estimate([3],[b.name for b in bs],8,32,4096,4096,1e6))
            writer=Archive(d,{"model":"tiny-fixture"},est,study_root=d,fixture=True)
            writer.begin({"id":"incomplete","split":"fixture","attention_mask":[1,1,1]})
            with self.assertRaises(ValueError):writer.finish({})
            self.assertIsNone(writer.store.get("incomplete"))

    def test_gemma_boundary_and_missing_estimate(self):
        bs=boundaries("gemma2",2)
        self.assertTrue(any(b.module.endswith("pre_feedforward_layernorm") for b in bs))
        self.assertEqual(len(bs),7)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):Archive(d,{}, {},study_root=d,fixture=True)

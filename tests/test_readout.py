# Wiring: Exercises econ_interp.shared.models.adapters, econ_interp.stage0.stimuli.generate, econ_interp.shared.templates via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from types import SimpleNamespace
from copy import deepcopy
import unittest
from unittest.mock import Mock
import torch
from support import TinyModel,ByteTokenizer,fixture_config,merging_label_tokenizer
from econ_interp.shared.models.adapters import tokenize
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.shared.templates import variants
from econ_interp.shared.readout.choice import batch_score,summarize
from econ_interp.shared.readout.teacher_forced import encode_candidates,score


class Readout(unittest.TestCase):
    def test_choice_mass_includes_full_vocabulary(self):
        result=summarize(torch.tensor([0.,1.,2.,3.]),[0,1])
        expected=torch.softmax(torch.tensor([0.,1.,2.,3.]),0)[:2].sum()
        self.assertAlmostEqual(result["valid_label_mass"],float(expected))
        self.assertEqual(result["logit_gap"],-1.)
        self.assertAlmostEqual(sum(result["conditional_probabilities"]),1.,places=6)

    def test_batched_choice_equals_single(self):
        cfg=fixture_config(); p=list(variants(generate(cfg)["problems"][0],cfg))
        es=[tokenize(ByteTokenizer(),r,SimpleNamespace(chat_template="base",leading_space=False)) for r in p if r["labels"]]
        model=TinyModel()
        batched=batch_score(model,es,0,"cpu")
        single=[batch_score(model,[e],0,"cpu")[0] for e in es]
        for a,b in zip(batched,single):
            self.assertAlmostEqual(a["logit_gap"],b["logit_gap"],places=5)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))

    def test_complete_candidate_sum_and_padding(self):
        model=TinyModel(); tok=merging_label_tokenizer()
        trajectories=encode_candidates(tok,"Answer:",["0","5","100","-10.5","1/2"],False)
        self.assertTrue(any(t["input_ids"]!=tok.encode(t["rendered_text"]) for t in trajectories))
        actual=score(model,trajectories,3,0,"cpu")
        single=score(model,trajectories,1,0,"cpu")
        for a,b in zip(actual["summed_log_probabilities"],single["summed_log_probabilities"]):self.assertAlmostEqual(a,b,places=5)
        for t,total,token_scores in zip(trajectories,actual["summed_log_probabilities"],actual["token_log_probabilities"]):
            ids=torch.tensor([t["input_ids"]])
            with torch.inference_mode(): lp=model(ids).logits.float().log_softmax(-1)
            expected=sum(float(lp[0,j-1,ids[0,j]]) for j in range(t["prefix_length"],ids.shape[1]))
            self.assertAlmostEqual(total,expected,places=5)
            self.assertEqual(len(token_scores),len(t["input_ids"])-t["prefix_length"])
            self.assertAlmostEqual(sum(token_scores),total,places=5)
        self.assertAlmostEqual(sum(actual["probabilities"]),1)

    def test_inexact_candidate_continuation_is_rejected(self):
        class ChangesBoundary(ByteTokenizer):
            def decode(self,ids,**kwargs):
                return super().decode(ids,**kwargs).replace(":10",": 10")
        with self.assertRaisesRegex(ValueError,"exact continuation"):
            encode_candidates(ChangesBoundary(),"Answer:",["10"],False)

    def test_bad_masks_or_changed_prefix_fail_before_forward(self):
        trajectories=encode_candidates(ByteTokenizer(),"Answer:",["0","10"],False)
        for change in ("mask","prefix"):
            bad=deepcopy(trajectories)
            if change=="mask":bad[0]["prefix_length"]=len(bad[0]["input_ids"])
            else:bad[1]["input_ids"][0]=ord("X")
            model=Mock()
            with self.subTest(change=change),self.assertRaises(ValueError):
                score(model,bad,2,0,"cpu")
            model.assert_not_called()

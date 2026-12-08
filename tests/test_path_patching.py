# Wiring: Exercises econ_mechanistic.shared.path_patching, econ_interp.shared.guards via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
import unittest
from contextlib import redirect_stdout
from io import StringIO
import torch
from transformers import Qwen2Config,Qwen2ForCausalLM
from econ_mechanistic.shared.path_patching import Endpoint,PathPolicy,path_patch
from econ_interp.shared.guards import Blocked


class PathPatching(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        cfg=Qwen2Config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=3,num_attention_heads=2,num_key_value_heads=1)
        cfg._attn_implementation='eager'
        self.model=Qwen2ForCausalLM(cfg).eval().requires_grad_(False)
        self.r={'split':'fixture','input_ids':[1,2,3,4]}; self.d={'split':'fixture','input_ids':[5,6,7,8]}
        sender='model.layers.0.mlp'; receiver='model.layers.2.self_attn.q_proj'
        frozen=tuple(n for n,_ in self.model.named_modules() if n.endswith(('.self_attn','.mlp')) and n not in {sender,receiver})
        self.policy=PathPolicy(Endpoint(sender,(3,)),Endpoint(receiver,(3,)),(3,),frozen,1.0,1000000)
    def test_self_donor_noop_and_live_effect(self):
        with redirect_stdout(StringIO()):
            noop=path_patch(self.model,self.r,self.r,self.policy,fixture=True)
            actual=path_patch(self.model,self.r,self.d,self.policy,fixture=True)
        torch.testing.assert_close(noop['baseline_logits'],noop['patched_logits'],atol=0,rtol=0)
        self.assertGreater(float((actual['patched_logits']-actual['baseline_logits']).abs().max()),0)
        self.assertTrue(all(not m._forward_hooks for m in self.model.modules()))
    def test_gates_positions_and_cache_refusal(self):
        from dataclasses import replace
        with self.assertRaises(Blocked): path_patch(self.model,self.r,self.d,self.policy)
        with self.assertRaises(Blocked): path_patch(self.model,{**self.r,'split':'test'},self.d,self.policy,fixture=True)
        with self.assertRaises(ValueError): path_patch(self.model,self.r,self.d,replace(self.policy,donor_positions=(99,)),fixture=True)
        with self.assertRaises(Blocked),redirect_stdout(StringIO()): path_patch(self.model,self.r,self.d,replace(self.policy,max_cache_bytes=1),fixture=True)
        with self.assertRaises(ValueError): path_patch(self.model,self.r,self.d,replace(self.policy,frozen_modules=()),fixture=True)

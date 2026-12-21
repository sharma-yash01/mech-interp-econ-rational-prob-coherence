from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
import torch
import yaml

from support import TinyModel
from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.interventions import LiveInterventions, Site
from econ_mechanistic.stage2a.das import train
from econ_mechanistic.stage1.probes import fit_probe
from econ_mechanistic.stage2b.sae import fit as fit_sae


class KernelTests(unittest.TestCase):
    def record(self, value):
        return {'split': 'fixture', 'model_revision': 'tiny', 'input_ids': [3, 4, value],
                'answer_position': 2, 'label_ids': [65, 66], 'sites': {'a': {'final': 2, 'span': [2]}}}

    def test_self_donor_noop_hook_cleanup_and_model_isolation(self):
        model = TinyModel(); kernel = LiveInterventions(model, 'tiny', fixture=True)
        row = self.record(9); site = Site('model.layers.0', 'a_final')
        before = kernel.baseline(row)['gap']
        patched = kernel.patch(row, row, site)['gap']
        torch.testing.assert_close(before, patched, rtol=0, atol=0)
        self.assertFalse(model.model.layers[0]._forward_hooks)
        with self.assertRaises(Blocked):
            kernel.patch(row, {**row, 'model_revision': 'other'}, site)
        with self.assertRaises(Blocked):
            kernel.baseline({**row, 'split': 'test'})

    def test_auxiliary_gradient_without_lm_gradients(self):
        class Instrument(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight = torch.nn.Parameter(torch.tensor(.2))
            def forward(self, base, source):
                return base+self.weight*(source-base)
        kernel = LiveInterventions(TinyModel(), 'tiny', fixture=True)
        pairs = [{'recipient': self.record(5), 'donor': self.record(8), 'target_p_a': .8}]
        settings = {'optimizer': {'name': 'Adam', 'lr': .01, 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0},
                    'epochs': 2, 'batch_size': 1, 'gradient_clip_norm': 1.}
        instrument, result = train(kernel, Site('model.layers.0', 'a_final'), pairs,
                                   width=8, rank=1, seed=4, batch_seed=4, settings=settings, fixture_factory=Instrument)
        self.assertNotEqual(float(instrument.weight.detach()), .2)
        self.assertTrue(all(p.grad is None for p in kernel.model.parameters()))
        self.assertEqual(len(result['losses']), 2)

    def test_nested_probe_rejects_cluster_leakage(self):
        rng = np.random.default_rng(2)
        x, vx = rng.normal(size=(40, 3)), rng.normal(size=(10, 3))
        y, vy = x[:, 0]*2, vx[:, 0]*2
        settings = {'outer_folds': 2, 'inner_folds': 2, 'alpha_grid': [.001, 1.]}
        _, report = fit_probe(x, y, list(range(40)), vx, vy, list(range(40, 50)), settings)
        self.assertGreater(report['validation_r2'], .99)
        with self.assertRaises(ValueError):
            fit_probe(x, y, list(range(40)), vx, vy, list(range(10)), settings)

    def test_pinned_pyvene_instrument_has_real_gradients_and_roundtrips(self):
        try:
            from pyvene import LowRankRotatedSpaceIntervention
        except ImportError:
            self.skipTest('Pinned pyvene is not installed in this environment')
        import io
        kernel = LiveInterventions(TinyModel(), 'tiny', fixture=True)
        pairs = [{'recipient': self.record(5), 'donor': self.record(8), 'target_p_a': .8}]
        settings = {'optimizer': {'name': 'Adam', 'lr': .01, 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0},
                    'epochs': 2, 'batch_size': 1, 'gradient_clip_norm': 1.}
        instrument, report = train(kernel, Site('model.layers.0', 'a_final'), pairs,
                                    width=8, rank=1, seed=4, batch_seed=4, settings=settings)
        self.assertTrue(any(v['gradient_norm'] > 0 for v in report['losses']))
        self.assertTrue(all(p.grad is None for p in kernel.model.parameters()))
        stream = io.BytesIO(); torch.save(instrument.state_dict(), stream); stream.seek(0)
        restored = LowRankRotatedSpaceIntervention(embed_dim=8, low_rank_dimension=1)
        restored.load_state_dict(torch.load(stream, weights_only=True))
        a, b = torch.randn(2, 8), torch.randn(2, 8)
        torch.testing.assert_close(instrument(a, b), restored(a, b), rtol=0, atol=0)

    def test_DAS_restart_matches_uninterrupted_optimizer_updates(self):
        class Instrument(torch.nn.Module):
            def __init__(self):
                super().__init__(); self.weight = torch.nn.Parameter(torch.tensor(.2))
            def forward(self, base, source): return base + self.weight * (source-base)
        kernel=LiveInterventions(TinyModel(),'tiny',fixture=True)
        pairs=[{'recipient':self.record(5),'donor':self.record(8),'target_p_a':.8}]
        settings={'optimizer':{'name':'Adam','lr':.01,'betas':[.9,.999],'eps':1e-8,'weight_decay':0},
                  'epochs':4,'batch_size':1,'gradient_clip_norm':1.}
        kwargs=dict(width=8,rank=1,seed=4,batch_seed=4,settings=settings,fixture_factory=Instrument)
        complete,expected=train(kernel,Site('model.layers.0','a_final'),pairs,**kwargs)
        saved=[]
        def interrupt(state):
            saved.append(state)
            if len(saved)==2:raise RuntimeError('fixture interruption')
        with self.assertRaisesRegex(RuntimeError,'fixture interruption'):
            train(kernel,Site('model.layers.0','a_final'),pairs,checkpoint=interrupt,**kwargs)
        resumed,actual=train(kernel,Site('model.layers.0','a_final'),pairs,resume=saved[-1],**kwargs)
        torch.testing.assert_close(complete.weight,resumed.weight,rtol=0,atol=0)
        self.assertEqual(expected['losses'],actual['losses'])

    def test_sae_train_only_normalization_and_no_causal_acceptance(self):
        settings = deepcopy(yaml.safe_load((Path(__file__).parents[1]/'config/scientific-spec.yaml').read_text())['analysis']['sae'])
        settings.update(epochs=2, batch_size=8, k=4, dictionary_width_multiplier=2)
        rng = torch.Generator().manual_seed(5)
        x, v = torch.randn(24, 8, generator=rng), torch.randn(8, 8, generator=rng)
        model, result = fit_sae(x, v, train_clusters=list(range(24)), validation_clusters=list(range(24, 32)), seed=2, settings=settings)
        torch.testing.assert_close(model.center, x.mean(dim=0))
        torch.testing.assert_close(model.decoder.weight.norm(dim=0), torch.ones(16))
        self.assertFalse(result['scientific_pass'])
        self.assertTrue(torch.all((model.encode(v) != 0).sum(dim=-1) <= 4))

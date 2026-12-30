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


    def test_pyvene_matches_reference_and_preserves_unrelated_hooks(self):
        from copy import deepcopy
        from pyvene import LowRankRotatedSpaceIntervention

        model = TinyModel()
        kernel = LiveInterventions(model, "tiny", fixture=True)
        site = Site("model.layers.0", "a_final")
        donor, recipient = self.record(8), self.record(5)
        module = model.get_submodule(site.module)
        source_values = []
        handle = module.register_forward_hook(lambda mod, args, value: source_values.append(value[:, [2]].detach()))
        source = kernel.capture(donor, site)
        self.assertEqual(len(source_values), 1)
        torch.testing.assert_close(source_values[0], source, atol=0, rtol=0)
        handle.remove()

        instrument = LowRankRotatedSpaceIntervention(embed_dim=8, low_rank_dimension=1)
        reference = deepcopy(instrument)

        def apply_reference(mod, args, value):
            replacement = value.clone()
            replacement[:, [2]] = reference(value[:, [2]], source)
            return replacement

        def swap_reference(mod, args, value):
            replacement = value.clone()
            replacement[:, [2]] = source
            return replacement

        for hook, active in ((swap_reference, None), (apply_reference, instrument)):
            handle = module.register_forward_hook(hook)
            try:
                expected = kernel.readout(kernel.forward(recipient), recipient)
            finally:
                handle.remove()
            actual = kernel.patch(recipient, donor, site, instrument=active, gradients=active is not None)
            for key in expected:
                torch.testing.assert_close(expected[key], actual[key], atol=0, rtol=0)
            if active is not None:
                expected["gap"].backward()
                actual["gap"].backward()
                for left, right in zip(reference.parameters(), instrument.parameters()):
                    torch.testing.assert_close(left.grad, right.grad, atol=1e-5, rtol=1e-5)
            self.assertFalse(module._forward_hooks)

    def test_pyvene_attention_knockout_recovers_untouched_model(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from econ_mechanistic.stage1.routing import knockout

        config = Qwen2Config(vocab_size=128, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=1)
        config._attn_implementation = "eager"
        model = Qwen2ForCausalLM(config).eval().requires_grad_(False)
        kernel = LiveInterventions(model, "tiny", fixture=True)
        row = self.record(8)
        baseline = kernel.baseline(row)["gap"]
        changed = knockout(kernel, row, ["model.layers.1.self_attn"], [0, 1])["gap"]
        self.assertNotEqual(float(baseline), float(changed))
        torch.testing.assert_close(kernel.baseline(row)["gap"], baseline, atol=0, rtol=0)
        self.assertFalse(hasattr(model.model.layers[1].self_attn, "y1_attention_mask"))
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))


class BoundlessFixtures(unittest.TestCase):
    def test_span_fit_cold_and_warm_use_the_same_donor_states(self):
        from econ_mechanistic.stage2a.boundless import benchmark

        kernel = LiveInterventions(TinyModel(), 'tiny', fixture=True)
        site = Site('model.layers.0', 'a_span')
        def row(i):
            return {'id': str(i), 'split': 'fixture', 'model_revision': 'tiny', 'input_ids': [3, i, i+1],
                    'answer_position': 2, 'label_ids': [65, 66], 'sites': {'a': {'final': 2, 'span': [1, 2]}}}

        pairs = [{'recipient': row(5), 'donor': row(8), 'target_p_a': .8},
                 {'recipient': row(8), 'donor': row(5), 'target_p_a': .2}]
        settings = {'optimizer': {'name': 'Adam', 'lr': .01, 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0},
                    'epochs': 2, 'batch_size': 2, 'gradient_clip_norm': 1.,
                    'boundless': {'temperature_start': 50., 'temperature_end': .1, 'boundary_penalty': .001}}
        def validate(instrument):
            pair = pairs[0]
            return float(kernel.patch(pair['recipient'], pair['donor'], site, instrument=instrument)['gap'])

        kwargs = dict(rank=1, seed=4, batch_seed=4, validate=validate)
        cold, cache = benchmark(kernel, site, pairs, 8, settings, **kwargs)
        warm, _ = benchmark(kernel, site, pairs, 8, settings, cached_sources=cache, **kwargs)
        self.assertEqual(cold['losses'], warm['losses'])
        self.assertEqual(cold['controls'], warm['controls'])
        self.assertEqual(cold['method'], 'boundless')
        self.assertTrue(warm['warm_cache'])
        fixed, _ = benchmark(kernel, site, pairs, 8, {k: v for k, v in settings.items() if k != 'boundless'},
                             cached_sources=cache, **kwargs)
        self.assertEqual((fixed['method'], fixed['learned_dimensions']), ('fixed_rank', 1))
        poisoned = [{**pairs[0], 'recipient': {**pairs[0]['recipient'], 'split': 'test'}}]
        with self.assertRaisesRegex(Blocked, 'study launch'):
            benchmark(kernel, site, poisoned, 8, settings, **kwargs)

    def test_deduplicated_center_first_band_grid_and_projection(self):
        from econ_mechanistic.stage2a.boundless import fit_grid, schedule, timing_projection

        bands = [{'threshold': .5, 'status': 'MEASURED', 'layers': [2, 3, 4]},
                 {'threshold': .7, 'status': 'MEASURED', 'layers': [1, 2, 3, 4, 5]}]
        layers = [f'model.layers.{i}' for i in range(6)]
        comparisons = [{'layer': 3, 'role': 'a_span'}, {'layer': 0, 'role': 'a_final'}]
        targets = ['ev', 'max_payoff']
        grid = fit_grid(bands, layers, comparisons, targets, center_first=True)
        self.assertEqual(len(grid), 22)
        self.assertEqual(len({fit['fit_id'] for fit in grid}), 22)
        self.assertEqual({fit['layer'] for fit in grid[:4]}, {3})
        self.assertEqual(grid[0]['bands'], [.5, .7])
        timings = {role: {'fit_seconds': 2., 'control_seconds': 1., 'cold_capture_seconds': .5}
                   for role in ('a_final', 'a_span', 'answer_position')}
        self.assertEqual(timing_projection(grid, timings)['serial_seconds'], 77.)
        plan = schedule(bands, layers, comparisons, targets, timings, window_seconds=60.,
                        receipts={grid[0]['fit_id']: 'COMPLETED', grid[-1]['fit_id']: 'BLOCKED'})
        self.assertTrue(plan['center_first'])
        self.assertEqual([fit['status'] for fit in plan['fits']].count('PENDING'), 20)
        self.assertEqual((plan['fits'][0]['status'], plan['fits'][-1]['status']), ('COMPLETED', 'BLOCKED'))

    def test_planted_span_direction_beats_permuted_targets_for_both_methods(self):
        class PoolOption(torch.nn.Module):
            def forward(self, x):
                answer = x[:, 3:4]+x[:, 1:3].sum(dim=1, keepdim=True)
                return torch.cat([x[:, :3], answer], dim=1)

        model = TinyModel(width=4)
        model.model.layers = torch.nn.ModuleList([torch.nn.Identity(), PoolOption()])
        model.model.norm = torch.nn.Identity()
        with torch.no_grad():
            model.model.embed_tokens.weight.zero_()
            model.lm_head.weight.zero_()
            model.lm_head.weight[65, 0] = 4.
            for token in range(1, 17):
                model.model.embed_tokens.weight[token, 0] = .5 if token % 2 else -.5
                model.model.embed_tokens.weight[token, 1] = (token % 7 - 3)/5
        kernel = LiveInterventions(model, 'tiny', fixture=True)
        site = Site('model.layers.0', 'a_span')

        def row(i):
            return {'id': str(i), 'split': 'fixture', 'model_revision': 'tiny', 'input_ids': [30, i, i, 31],
                    'answer_position': 3, 'label_ids': [65, 66], 'sites': {'a': {'span': [1, 2], 'final': 2}}}

        pairs = [{'recipient': row(i), 'donor': row(i^1), 'target_p_a': float((i^1) % 2)} for i in range(2, 10)]
        permuted = [{**pair, 'target_p_a': pairs[(index+1) % len(pairs)]['target_p_a']} for index, pair in enumerate(pairs)]
        held = [(row(i), row(i^1), (i^1) % 2) for i in range(10, 16)]
        settings = {'optimizer': {'name': 'Adam', 'lr': .05, 'betas': [.9, .999], 'eps': 1e-8, 'weight_decay': 0},
                    'epochs': 20, 'batch_size': 8, 'gradient_clip_norm': 1.}
        for extra in ({}, {'boundless': {'temperature_start': 5., 'temperature_end': .1, 'boundary_penalty': .001}}):
            with self.subTest(boundless=bool(extra)):
                def signed_gaps(training):
                    instrument, _ = train(kernel, site, training, width=4, rank=1, seed=4, batch_seed=5,
                                          settings={**settings, **extra})
                    return [(2*target-1)*float(kernel.patch(r, d, site, instrument=instrument)['gap'])
                            for r, d, target in held]
                fitted = signed_gaps(pairs)
                self.assertGreater(min(fitted), 0.)
                self.assertGreater(np.mean(fitted), np.mean(signed_gaps(permuted)))

"""Job 2 apparatus on tiny random decoders of every registered architecture.

Local CPU evidence only. It shows that the hook paths, the pyvene swap and
instrument, attention knockout, residual capture and the Step 4-6 fixture
handoff work for each architecture's module layout. It is not B300 acceptance.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import transformers

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.models.registry import ARCHITECTURES, boundaries
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.shared.fixture_drivers import Fixture, main
from econ_mechanistic.shared.fixture_job2 import FixtureTokenizer
from econ_mechanistic.shared.interventions import LiveInterventions, Site
from econ_mechanistic.shared.target_acceptance import fixture_readout, parity, tolerances
from econ_mechanistic.stage1 import screen
from test_job2_fixtures import TEMPLATE, bundle


ROOT = Path(__file__).resolve().parents[1]
CLASSES = {'qwen2': 'Qwen2', 'qwen3': 'Qwen3', 'gemma2': 'Gemma2', 'llama': 'Llama', 'olmo3': 'Olmo3'}
TINY = {'vocab_size': 128, 'hidden_size': 16, 'intermediate_size': 32, 'num_hidden_layers': 2,
        'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 8, 'initializer_range': 0.5}


def tiny(architecture, dtype=torch.float32, seed=1):
    config = getattr(transformers, CLASSES[architecture]+'Config')(**TINY)
    config._attn_implementation = 'eager'
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        return getattr(transformers, CLASSES[architecture]+'ForCausalLM')(config).to(dtype).eval().requires_grad_(False)


def architecture_bundle(architecture):
    cfg = bundle()
    cfg['architecture'] = architecture
    cfg['model'] = dict(TINY)
    cfg['job2']['freeze']['model_sha256'] = digest(cfg['model'])
    return cfg


class Architectures(unittest.TestCase):
    def test_registry_covers_every_job2_architecture(self):
        models = set()
        for path in (ROOT/'job2-config/target-acceptance').glob('*.yaml'):
            config = parse_data(path.read_bytes())
            self.assertEqual(parse_data((ROOT/config['model_config']).read_bytes())['architecture'], path.stem)
            models.add(path.stem)
        self.assertEqual(models, {'qwen2', 'qwen3', 'gemma2', 'olmo3'})
        self.assertLessEqual(models, ARCHITECTURES)
        self.assertEqual(set(CLASSES), set(ARCHITECTURES))

    def test_parity_passes_with_recorded_tolerances_and_moves_the_gap(self):
        recorded = tolerances(ROOT)
        for architecture in sorted(ARCHITECTURES):
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(architecture=architecture, dtype=dtype):
                    kernel = LiveInterventions(tiny(architecture, dtype), 'tiny-'+architecture, fixture=True)
                    result = parity(kernel, 'model.layers.0', 'model.layers.1.self_attn', seed=3, **recorded)
                    self.assertEqual(result['decision'], 'PASS', result)
                    self.assertTrue(result['informative'])
                    self.assertTrue(all(value > 0 for value in result['reference_effects'].values()))
                    self.assertFalse(any(p.grad is not None for p in kernel.model.parameters()))

    def test_qwen3_verified_binary_fixture_runs_all_checks_in_bf16(self):
        spec = load(ROOT/'config/models/exploratory-qwen3-8b.yaml', ModelConfig)
        labels = fixture_readout(spec)
        self.assertEqual(labels, [32, 33])
        kernel = LiveInterventions(tiny('qwen3', torch.bfloat16), 'tiny-qwen3', fixture=True)
        recorded = tolerances(ROOT)
        settings = dict(seed=3, label_ids=labels, **recorded)
        first_layer, attention = 'model.layers.0', 'model.layers.1.self_attn'
        result = parity(kernel, first_layer, attention, **settings)
        self.assertEqual(result, parity(kernel, first_layer, attention, **settings))
        self.assertEqual(result['fixture']['label_ids'], labels)
        self.assertEqual(result['decision'], 'PASS', result)
        self.assertTrue(all(x > recorded['gap_atol'] for x in result['reference_effects'].values()))
        self.assertGreater(result['gradient_reference_max_abs'], 0)
        self.assertLessEqual(result['gradient_relative'], recorded['gradient_rtol'])
        self.assertFalse(any(p.grad is not None for p in kernel.model.parameters()))

    def test_parity_fails_closed_on_disagreement_or_an_inert_reference(self):
        recorded = tolerances(ROOT)
        kernel = LiveInterventions(tiny('qwen2'), 'tiny-qwen2', fixture=True)
        honest = kernel.patch

        def shifted(*args, **kwargs):
            result = honest(*args, **kwargs)
            return {**result, 'gap': result['gap']+recorded['gap_atol']*2}

        with patch.object(kernel, 'patch', side_effect=shifted):
            self.assertEqual(parity(kernel, 'model.layers.0', 'model.layers.1.self_attn', seed=3, **recorded)['decision'], 'FAIL')
        with patch('econ_mechanistic.shared.target_acceptance.knockout',
                   side_effect=lambda k, row, modules, columns: k.baseline(row)):
            # An inert knockout matches a reference only if the reference is also inert; either way it fails.
            self.assertEqual(parity(kernel, 'model.layers.0', 'model.layers.1.self_attn', seed=3, **recorded)['decision'], 'FAIL')

    def test_localization_and_knockout_routing_run_on_every_architecture(self):
        inputs = bundle()['job2']['inputs']
        prompts = {p['id']: p for p in inputs['prompts']}
        templates = {'canonical': SimpleNamespace(**TEMPLATE)}
        render = SimpleNamespace(chat_template='instruct', leading_space=False)
        gates = parse_data((ROOT/'config/gates.yaml').read_bytes())
        for architecture in sorted(ARCHITECTURES):
            with self.subTest(architecture=architecture):
                kernel = LiveInterventions(tiny(architecture), 'tiny-'+architecture, fixture=True)
                pairs = [encode_pair(pair, prompts, templates, FixtureTokenizer(), render, revision=kernel.revision,
                                     assignments=inputs['assignments'], clusters=inputs['clusters'],
                                     allowed_splits={'fixture'}) for pair in inputs['pairs']]
                layers = ['model.layers.0', 'model.layers.1']
                # One donor pass must give exactly the values of one pass per site.
                for pair in pairs:
                    recipient, donor = pair['recipient'], pair['donor']
                    matched = len(recipient['sites']['a']['span']) == len(donor['sites']['a']['span'])
                    sites = [Site(module, role) for module in layers
                             for role in ('a_final', 'a_span', 'answer_position') if role != 'a_span' or matched]
                    sources = kernel.capture_sites(donor, sites)
                    self.assertEqual(set(sources), set(sites))
                    for site in sites:
                        self.assertTrue(torch.equal(sources[site], kernel.capture(donor, site)))
                        reused = kernel.patch(recipient, donor, site, source=sources[site])
                        for key, expected in kernel.patch(recipient, donor, site).items():
                            self.assertTrue(torch.equal(reused[key], expected))
                with patch.object(kernel, 'capture', side_effect=AssertionError('repeated donor pass')):
                    localized = screen.localize(kernel, pairs, layers=layers, primary=gates['primary_analysis'],
                                                repetitions=20, seed=4, npe_min=gates['localization']['npe_min'])
                self.assertIn(localized['decision'], {'PASS', 'FAIL', 'UNRESOLVED'})
                patched = {(m['layer'], m['role']) for m in localized['measurements']}
                self.assertEqual(patched, {(layer, role) for layer in (0, 1) for role in ('a_final', 'answer_position')} |
                                 {(layer, 'a_span') for layer in (0, 1) if any(m['role'] == 'a_span' for m in localized['measurements'])})
                # Patching the answer position at the last layer replaces the whole readout.
                last = [m for m in localized['measurements'] if (m['layer'], m['role']) == (1, 'answer_position')]
                for m in last:
                    self.assertAlmostEqual(m['patched_gap'], m['input_swap_gap'], places=4)
                site = next(s for s in localized['sites'] if (s['layer'], s['role'], s['screen'], s['order']) ==
                            (0, 'a_final', 'all', localized['order']))
                routed = screen.route(kernel, pairs, {**localized, 'candidates': [site]}, layers=layers,
                                      attention_path='self_attn', repetitions=20, seed=4,
                                      cost_max=gates['routing']['knockout_cost_max'],
                                      npe_min=gates['localization']['npe_min'], count=gates['das']['n_sites'])
                table = routed['knockouts'][0]
                self.assertEqual(table['layers'], ['model.layers.1.self_attn'])
                self.assertTrue(any(r['numbers'] != r['baseline'] for r in table['rows']))

    def test_capture_and_step4_to_6_handoff_on_every_architecture(self):
        site = {'layer': 0, 'role': 'a_final', 'screen': 'all', 'order': 1, 'estimate': .75}
        fake_screen = {'decision': 'PASS', 'branch_taken': 'candidates', 'candidates': [site]}
        fake_route = {'decision': 'PASS', 'sites': [site], 'knockouts': []}
        for architecture in sorted(ARCHITECTURES):
            with self.subTest(architecture=architecture), TemporaryDirectory() as directory:
                root = Path(directory)
                output, cfg_file = root/'out', root/'input.json'
                settings = architecture_bundle(architecture)
                write_json(cfg_file, settings)
                state = Fixture(settings, output, ROOT)
                self.assertEqual(state.architecture, architecture)
                with patch('sys.argv', ['driver', '--config', str(cfg_file), '--output', str(output)]), \
                        patch.object(screen, 'localize', return_value=fake_screen), \
                        patch.object(screen, 'route', return_value=fake_route):
                    for step in (4, 5, 6):
                        self.assertEqual(main(step), 0)
                routed = read_json(output/'fixture-step05.json')['result']
                self.assertEqual(routed['fixture_HUMAN_3']['branch'], 'sites_frozen')
                self.assertEqual([g['gate_id'] for g in routed['gate_shapes']], ['C2.localization', 'C2.routing'])
                probed = read_json(output/'fixture-step06.json')['result']
                self.assertEqual(probed['record_count'], 24)
                self.assertEqual(probed['sites'][0]['interpretation'], 'correlational')
                estimate = read_json(output/'archive/cache_estimate.json')
                self.assertEqual(estimate['boundaries'], [b.name for b in boundaries(architecture, 2)])
                records = sorted(p for p in (output/'archive/records').rglob('*.json') if p.name != 'identity.json')
                self.assertEqual(len(records), 24)
                record = read_json(records[0])
                fired = {chunk['boundary']['name'] for chunk in record['record']['chunks']}
                self.assertEqual(fired, set(estimate['boundaries']))


if __name__ == '__main__':
    unittest.main()

"""Configuration/interface acceptance, not synthetic-agent or scientific gates."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import yaml
from scipy.special import roots_hermitenorm

from econ_interp.shared.config import validate_gates
from econ_interp.shared.guards import Blocked, decision, verify_sources
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.fit import check_spec
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.profile.adapter import Scorer


ROOT = Path(__file__).resolve().parents[1]


class ScientificSpecification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.policy = yaml.safe_load((ROOT/'config/scientific-spec.yaml').read_text())
        cls.gates = yaml.safe_load((ROOT/'config/gates.yaml').read_text())
        cls.specs = json.loads((ROOT/cls.policy['fit_specs']).read_text())

    def test_sources_and_gate_references_resolve(self):
        verify_sources(ROOT)
        validate_gates(self.gates, ROOT/'config/gates.schema.json')
        def visit(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key.endswith('_ref') and isinstance(item, str):
                        node = self.gates
                        for part in item.split('.'):
                            node = node[part]
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
        visit(self.policy)

    def test_roster_and_applicable_noise_families(self):
        roster = yaml.safe_load((ROOT/self.policy['coverage']['roster_source']).read_text())
        self.assertEqual(self.policy['coverage']['models'], [m['id'] for m in roster['models']])
        observed = {(s['family'], s['noise']['kind']) for s in self.specs}
        for family in ('crra', 'rdu', 'cpt'):
            for kind in ('contextual', 'random_parameter'):
                self.assertIn((family, kind), observed)
        self.assertEqual(len(self.specs), len({s['id'] for s in self.specs}))
        for spec in self.specs:
            check_spec(spec)
            self.assertEqual(len(spec['initial_points']), self.policy['behavior']['fit_starts']['count'])
            self.assertEqual(spec['domains'], ['mixed_loss'] if spec['family']=='cpt' else ['gain'])
            for initial in spec['initial_points']:
                for name, val in initial.items():
                    low, high = spec['bounds'][name]
                    self.assertLessEqual(low, val)
                    self.assertLessEqual(val, high)

    def test_job2_roster_and_freeze_recipes_follow_the_recorded_amendments(self):
        coverage = self.policy["coverage"]
        authority = yaml.safe_load((ROOT/coverage["roster_authority"]).read_text())
        self.assertEqual(coverage["models"], authority["instructions"]["D28_job2_roster"])
        self.assertEqual(coverage["main_primary_candidate"], "exploratory-qwen2.5-72b-instruct")
        self.assertEqual(coverage["cross_family_replication_candidates"], ["gemma-2-9b-it"])
        for name in ("cohort-freeze.yaml", "shared/freeze-selections.yaml"):
            recipe = yaml.safe_load((ROOT/"job1-config"/name).read_text())
            self.assertEqual(list(recipe["models"]), coverage["models"])
        methods = self.policy["analysis"]["job2"]
        self.assertEqual(methods["close_call_repair_rule"]["minimum_primary_problems"], 85)
        self.assertEqual(methods["target_batching_tolerance"], {"cpu_float32": 1.0e-5, "bfloat16_logits": 0.01})

    def test_quadrature_nodes_match_declared_standard_normal_rule(self):
        x, w = roots_hermitenorm(self.policy['behavior']['random_parameter']['quadrature']['nodes'])
        w = w/w.sum()
        for spec in self.specs:
            if spec['noise']['kind'] == 'random_parameter':
                np.testing.assert_allclose(spec['noise']['standard_nodes'], x, atol=1e-14)
                np.testing.assert_allclose(spec['noise']['weights'], w, atol=1e-14)
                self.assertAlmostEqual(np.dot(w, x), 0.)
                self.assertAlmostEqual(np.dot(w, x*x), 1.)

    def test_prediction_finiteness_and_swap_symmetry_at_starts_and_bounds(self):
        for spec in self.specs:
            starts = list(spec['initial_points']) + [
                {k: bounds[side] for k, bounds in spec['bounds'].items()} for side in (0, 1)]
            a = Lottery.two('1/5', 250, -50 if spec['family']=='cpt' else 0).as_dict()
            b = Lottery.sure(40).as_dict()
            row = {'a': a, 'b': b, 'a_first_sign': 1, 'a_label_sign': 1}
            swapped = {'a': b, 'b': a, 'a_first_sign': -1, 'a_label_sign': -1}
            for params in starts:
                p = probability(row, spec, params, self.gates)
                q = probability(swapped, spec, params, self.gates)
                self.assertTrue(np.isfinite(p), spec['id'])
                self.assertGreaterEqual(p, 0.)
                self.assertLessEqual(p, 1.)
                self.assertAlmostEqual(p+q, 1., places=7, msg=spec['id'])

    def test_profile_binding_options_match_config_and_scoring_interface(self):
        bindings = json.loads((ROOT/self.policy['profile_bindings']).read_text())
        scorer = Scorer(ROOT, bindings)
        payload = {'bundles': [[1., 2.], [2., 1.], [1.5, 1.5], [1., 2.]], 'prices': [[1., 1.]]*4}
        self.assertTrue(scorer('garp', payload))
        self.assertEqual(scorer('ccei', payload), 1.)
        self.assertEqual(scorer('mpi', payload), 0.)
        self.assertEqual(bindings['mpi']['options']['max_cycle_length'], self.policy['profile']['mpi']['max_cycle_length'])

    def test_authority_is_not_an_evidence_free_runtime_pass(self):
        authority = yaml.safe_load((ROOT/self.policy['authority']).read_text())
        self.assertFalse(authority['checkpoint_approval'])
        self.assertFalse(self.policy['automation']['runtime_implemented'])
        self.assertFalse(self.policy['resources']['cloud_launch_authorized'])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'decisions').mkdir()
            (root/self.policy['authority']).write_text(yaml.safe_dump(authority))
            for gate in self.policy['automation']['authorized_checkpoints']:
                with self.assertRaises(Blocked):
                    decision(root, gate)

    def test_new_gate_fields_do_not_replace_existing_thresholds(self):
        self.assertGreater(self.gates['cell2_filter']['pair_tail_limit'], 0.)
        self.assertLessEqual(self.gates['cell2_filter']['pair_tail_limit'], self.gates['cell2_filter']['equivalence_bound'])
        self.assertEqual(self.policy['analysis']['confirmation']['early_test_access'], 'forbidden')
        self.assertEqual(self.policy['mixture']['fit_splits'], ['pilot'])
        self.assertEqual(self.policy['mixture']['evaluate_split'], 'validation')
        self.assertTrue(self.policy['mixture']['preserve_unrestricted_primary_confirmation'])
        self.assertEqual(self.policy['profile']['mpi']['analysis'], 'exploratory')


if __name__ == '__main__':
    unittest.main()

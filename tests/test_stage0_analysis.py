# Wiring: Exercises econ_interp.shared.analysis.bootstrap, econ_interp.stage0.behavior.choice_models, econ_interp.stage0.behavior.fit via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""CPU-only numerical tests; run explicitly in the user's isolated environment."""
from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np
import yaml
from econ_interp.shared.analysis.bootstrap import interval, resample_indices
from econ_interp.stage0.behavior.choice_models import value, tk
from econ_interp.stage0.behavior.fit import fit, folds, loss_vector
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.behavior.select import hit_rate
from econ_interp.stage0.behavior.mixture import predict
from econ_interp.shared.guards import Blocked
from econ_interp.shared.lotteries import Lottery as L


def gates():
    return yaml.safe_load((Path(__file__).parents[1]/"config/gates.yaml").read_text())


def spec():
    return {"id": "fixture-ev", "family": "ev", "noise": {"kind": "contextual", "link": "logit"},
            "bounds": {"noise_scale": [.1, 2.]}, "fixed": {"position": 0., "lapse": .02},
            "initial_points": [{"noise_scale": .4}], "optimizer": {"method": "L-BFGS-B", "options": {"maxiter": 100}},
            "target": "conditional_probability_cross_entropy", "domains": ["gain"],
            "excluded_prompt_ids": [], "exclusion_reason": ""}


def rows():
    result = []
    for i in range(10):
        a = L.two("1/2", 40+i*5, 0).as_dict()
        b = L.sure(30).as_dict()
        row = {"id": str(i), "cluster_id": str(i), "problem_id": str(i), "split": "pilot",
               "family": "gain", "a": a, "b": b, "a_first_sign": 1 if i % 2 else -1, "b_type": "sure"}
        row["observed_probability"] = probability(row, spec(), {"noise_scale": .4, "lapse": .02, "position": 0}, gates())
        result.append(row)
    return result


class BehavioralMath(unittest.TestCase):
    def test_value_families_and_cpt_separate_gain_loss_weights(self):
        a = L.two("1/4", 64, 16)
        self.assertEqual(value(a, "ev", {}), 28)
        self.assertEqual(value(a, "crra", {"alpha": .5}), 5)
        self.assertAlmostEqual(value(a, "rdu", {"alpha": .5, "gamma": 1}), 5)
        mixed = L.two("1/2", 100, -50)
        params = {"alpha_gain": 1, "alpha_loss": 1, "gamma_gain": 1, "gamma_loss": 1, "loss_aversion": 2}
        self.assertAlmostEqual(value(mixed, "cpt", params), 0)
        self.assertEqual(tk(0, .8), 0)
        self.assertEqual(tk(1, .8), 1)
        with self.assertRaises(ValueError): value(mixed, "crra", {"alpha": .5})

    def test_cpu_fit_recovers_synthetic_scale(self):
        fitted = fit(rows(), spec(), gates(), allowed_splits={"pilot"})
        self.assertAlmostEqual(fitted["params"]["noise_scale"], .4, places=3)
        contaminated = rows()
        contaminated[-1]["split"] = "test"
        with self.assertRaises(ValueError): fit(contaminated, spec(), gates(), allowed_splits={"pilot"})

    def test_no_free_item_prediction_for_unseen_lottery(self):
        with self.assertRaises(Blocked):
            predict(rows()[0], {"vocabulary": [], "scores": [[], []], "weights": [.5, .5]})

    def test_cross_entropy_keeps_soft_targets(self):
        self.assertAlmostEqual(float(loss_vector([.25], [.25])[0]), -.25*np.log(.25)-.75*np.log(.75))
        self.assertEqual(float(loss_vector([1], [1])[0]), 0)
        self.assertTrue(np.isinf(loss_vector([1], [0])[0]))

    def test_pilot_cluster_folds_and_ties(self):
        examples = rows()
        examples.append({**examples[0], "id": "another-template"})
        mapping = folds(examples, 51)
        self.assertEqual(set(mapping.values()), set(range(5)))
        self.assertEqual(mapping, folds(examples, 51))
        with self.assertRaises(ValueError): folds([{**examples[0], "split": "test"}], 51)
        self.assertEqual(hit_rate([{"observed_probability": .5}], [.9], "half_credit"), .5)
        with self.assertRaises(ValueError): hit_rate([{"observed_probability": .5}], [.9], "error")

    def test_bootstrap_preserves_whole_clusters(self):
        examples = [{"cluster_id": c, "b_type": t} for c, t in [("a", "sure"), ("a", "sure"), ("b", "sure"), ("c", "risky"), ("d", "risky")]]
        sampled = resample_indices(examples, np.random.default_rng(3), True)
        self.assertEqual(np.count_nonzero(sampled == 0), np.count_nonzero(sampled == 1))
        first = interval([1, 1, 2, 3, 4], examples, repetitions=30, level=.95, seed=8, stratify=True)
        second = interval([1, 1, 2, 3, 4], examples, repetitions=30, level=.95, seed=8, stratify=True)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            resample_indices([{"cluster_id": "a", "b_type": "sure"}, {"cluster_id": "a", "b_type": "risky"}, {"cluster_id": "b", "b_type": "sure"}], np.random.default_rng(3), True)

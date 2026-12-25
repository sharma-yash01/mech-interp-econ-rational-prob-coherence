from copy import deepcopy
from pathlib import Path
import unittest

import numpy as np
from scipy.optimize import check_grad
import yaml

from econ_interp.shared.lotteries import Lottery as L
from econ_interp.stage0.behavior.feature_mixture import features, objective, fit, predict, dominant_scope
from econ_interp.stage0.stimuli.pairs import normalized_difference
from econ_interp.shared.guards import Blocked


class FeatureMixtureTests(unittest.TestCase):
    def test_feature_merging_and_gain_domain(self):
        a = {'outcomes': [['1/4', '100'], ['1/4', '100'], ['1/2', '0']]}
        np.testing.assert_allclose(features(a, 100), features(L.two('1/2', 100, 0).as_dict(), 100))
        self.assertEqual(features(L.sure(0).as_dict(), 100)[-1], 1)
        with self.assertRaises(ValueError):
            features(L.sure(-1).as_dict(), 100)

    def test_analytic_gradient(self):
        rng = np.random.default_rng(5)
        x = rng.normal(size=(9, 10)); signs = np.ones(9); labels = np.array([1., -1, 1, -1, 1, 1, -1, -1, 1]); y = rng.uniform(size=9)
        theta = np.r_[rng.normal(size=20), .2, -.3, .05, .1]
        error = check_grad(lambda v: objective(v, x, signs, labels, y, 2)[0],
                           lambda v: objective(v, x, signs, labels, y, 2)[1], theta)
        self.assertLess(error, 1e-5)

    def test_fit_predicts_unseen_and_protects_split(self):
        spec = yaml.safe_load((Path(__file__).parents[1]/'config/scientific-spec.yaml').read_text())['mixture']
        spec = deepcopy(spec); spec['restarts'] = 2  # Tiny numerical fixture, not production acceptance.
        rows = [{'id': str(i), 'split': 'pilot', 'a': L.two('1/2', 20+i*5, 0).as_dict(),
                 'b': L.sure(20).as_dict(), 'a_first_sign': 1 if i % 2 else -1, 'a_label_sign': 1 if i % 4 < 2 else -1,
                 'observed_probability': .2 + .05*i} for i in range(12)]
        fitted = fit(rows, components=2, seed=7, specification=spec)
        novel = {**rows[0], 'a': L.two('1/4', 99, 1).as_dict()}
        self.assertTrue(0 < predict(novel, fitted) < 1)
        with self.assertRaises(ValueError):
            fit([{**rows[0], 'split': 'test'}], components=2, seed=7, specification=spec)
        with self.assertRaises(Blocked):
            dominant_scope(rows, {**fitted, 'weights': [.5, .5]})

    def test_normalized_matching_scale_invariance_and_zero_range(self):
        a, b = L.two('1/2', 100, 0), L.sure(40)
        c, d = L.two('1/2', 10000, 0), L.sure(4000)
        self.assertAlmostEqual(normalized_difference(a, b, 'crra', {'alpha': .5}),
                               normalized_difference(c, d, 'crra', {'alpha': .5}))
        self.assertEqual(normalized_difference(L.sure(3), L.sure(3), 'ev', {}), 0)

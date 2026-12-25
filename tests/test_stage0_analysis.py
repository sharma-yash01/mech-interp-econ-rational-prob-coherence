# Wiring: Exercises econ_interp.shared.analysis.bootstrap, econ_interp.stage0.behavior.choice_models, econ_interp.stage0.behavior.fit via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""CPU-only numerical tests; run explicitly in the user's isolated environment."""
from copy import deepcopy
import json
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import numpy as np
import yaml
from econ_interp.shared.analysis.bootstrap import interval, resample_indices
from econ_interp.stage0.behavior.choice_models import value, tk
from econ_interp.stage0.behavior.fit import fit, folds, joint_bootstrap, loss_vector
from econ_interp.stage0.behavior.likelihood import GroupedLikelihood
from econ_interp.shared.io import RecordStore
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.behavior.select import hit_rate
from econ_interp.stage0.behavior.mixture import predict
from econ_interp.shared.guards import Blocked
from econ_interp.shared.lotteries import Lottery as L


def gates():
    return yaml.safe_load((Path(__file__).parents[1]/"config/gates.yaml").read_text())


def spec():
    return {"id": "fixture-ev", "family": "ev", "noise": {"kind": "contextual", "link": "logit"},
            "bounds": {"noise_scale": [.1, 2.]}, "fixed": {"position": 0., "label": 0., "lapse": .02},
            "initial_points": [{"noise_scale": .4}], "optimizer": {"method": "L-BFGS-B", "options": {"maxiter": 100}},
            "target": "conditional_probability_cross_entropy", "domains": ["gain"],
            "excluded_prompt_ids": [], "exclusion_reason": ""}


def rows():
    result = []
    for i in range(10):
        a = L.two("1/2", 40+i*5, 0).as_dict()
        b = L.sure(30).as_dict()
        row = {"id": str(i), "cluster_id": str(i), "problem_id": str(i), "split": "pilot",
               "family": "gain", "a": a, "b": b, "a_first_sign": 1 if i % 2 else -1, "a_label_sign": 1 if i % 4 < 2 else -1, "b_type": "sure"}
        row["observed_probability"] = probability(row, spec(), {"noise_scale": .4, "lapse": .02, "position": 0, "label": 0}, gates())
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


    def test_grouped_predictions_and_weighted_loss_match_reference(self):
        settings = gates()
        path = Path(__file__).parents[1]/"config/analysis/behavior-fit-specs.json"
        for candidate in json.loads(path.read_text()):
            for start in candidate["initial_points"]:
                params = {**candidate["fixed"], **start}
                selected = rows()
                if candidate["family"] == "cpt":
                    selected = [{**r, "family": "mixed_loss", "a": L.two("3/7", 50+i, -20-i).as_dict(),
                                 "b": L.two("6/7", 40+i, -7-i).as_dict()} for i, r in enumerate(selected)]
                selected += [{**selected[0], "observed_probability": .23}, selected[1]]
                grouped = GroupedLikelihood(selected, candidate, settings)
                expected = [probability(r, candidate, params, settings) for r in selected]
                with self.subTest(candidate=candidate["id"], params=params):
                    np.testing.assert_allclose(grouped.predictions(params)[grouped.indices], expected,
                                               rtol=0, atol=1e-12)
                    desired = loss_vector([r["observed_probability"] for r in selected], expected).mean()
                    self.assertAlmostEqual(grouped.loss(params, grouped.counts()), desired, delta=1e-12)

    def test_bootstrap_draws_match_workers_and_resume(self):
        settings = gates()
        settings["bootstrap"]["gate_B"] = 6
        serial = joint_bootstrap(rows(), spec(), settings, seed=42)
        with TemporaryDirectory() as temporary:
            store = RecordStore(Path(temporary), {"fixture": "optimizer"})
            store.put(serial[0]["id"], serial[0])
            parallel = joint_bootstrap(rows(), spec(), settings, seed=42, workers=2, store=store)
            self.assertEqual(parallel, serial)
            resumed = joint_bootstrap(rows(), spec(), settings, seed=42, store=store)
            self.assertEqual(resumed, serial)


    def test_certainty_candidate_preserves_value_and_payoff_support(self):
        from fractions import Fraction
        from econ_interp.stage0.stimuli.pair_inputs import certainty_lottery
        from econ_interp.stage0.stimuli.pairs import normalized_difference
        settings = gates()
        cutoff = settings["cell2_filter"]["iso_utility_range_tolerance"]
        fitted = {"spec": {"family": "crra"}, "params": {"alpha": .65}}
        sure = L.sure(40)
        risky = certainty_lottery(sure.as_dict(), fitted, probability=Fraction(19, 20),
                                  maximum=100, iso_tolerance=cutoff)
        candidate = L.from_dict(risky)
        self.assertEqual(candidate.outcomes[0][0], Fraction(19, 20))
        self.assertLessEqual(max(x for _, x in candidate.outcomes), 100)
        self.assertLessEqual(normalized_difference(sure, candidate, "crra", fitted["params"]), cutoff)
        self.assertIsNone(certainty_lottery(L.sure(0).as_dict(), fitted, probability=Fraction(19, 20),
                                           maximum=100, iso_tolerance=cutoff))

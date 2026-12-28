# Wiring: Exercises econ_interp.stage0.profile.datasets, econ_interp.stage0.profile.choice_indices, econ_interp.stage0.stimuli.profile_items via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
import unittest
import numpy as np
from econ_interp.stage0.profile.datasets import payload, distribution
from econ_interp.stage0.profile.choice_indices import weak_transitivity, regularity, sampled_index
from econ_interp.shared.profile_grid import grid
from econ_interp.shared.templates import render
from econ_interp.shared.config import Template
from econ_interp.shared.lotteries import Lottery as L


class ProfileContracts(unittest.TestCase):
    def test_rendered_budget_conversion(self):
        row = {"formal": {"kind": "afriat", "rounded": ["1.73", "0.84"]}, "candidates": grid("afriat")}
        converted = payload([row], [7])
        self.assertAlmostEqual(float(np.sum(converted["prices"]*converted["bundles"])), 100)
        self.assertAlmostEqual(converted["bundles"][0, 0], 1.73*35)

    def test_seu_grid_and_probability_incidence(self):
        row = {"formal": {"kind": "seu", "rounded": ["1.42", "0.57", "2.10"], "state_probabilities": ["1/2", "1/4", "1/4"]}, "candidates": grid("seu")}
        data = payload([row], [row["candidates"].index("30, 20")])
        self.assertAlmostEqual(float(np.sum(data["prices"]*data["bundles"])), 100)
        belief = {"formal": {"kind": "belief", "atoms": ["a", "b", "c"], "members": [0, 2]}, "candidates": grid("belief")}
        data = payload([belief], [5])
        np.testing.assert_array_equal(data["incidence"], [[1, 0, 1]])
        self.assertEqual(data["probabilities"][0], .25)

    def test_incomplete_grid_is_rejected(self):
        row = {"candidates": ["0", "5", "10"], "readout": {"candidates": ["0", "5"], "probabilities": [.5, .5]}}
        with self.assertRaises(ValueError): distribution(row)

    def test_decoy_position_keeps_target_label(self):
        a, b, c = [L.two("1/2", v, 0).as_dict() for v in (100, 80, 60)]
        template = Template(id="fixture", prefix="", instruction="Answer {labels}.", few_shot="")
        before = render({"kind": "choice", "options": [a, c, b], "roles": ["a", "c", "b"]}, template, "canonical", "forward")
        self.assertIn("Option C: 50% chance of $60", before["body"])
        self.assertIn("Option B: 50% chance of $80", before["body"])
        self.assertEqual(before["label_roles"], ["a", "c", "b"])

    def test_transitivity_uses_all_three_orientations(self):
        def row(i, probability):
            return {"item_index": i, "label_roles": ["a", "b"], "readout": {"conditional_probabilities": [probability, 1-probability]}}
        result = weak_transitivity([row(0, .8), row(1, .8), row(2, .2)])
        self.assertFalse(result["weak_stochastic_transitivity"])
        with self.assertRaises(ValueError): weak_transitivity([row(0, .8)])

    def test_choice_control_sample_counts_and_reproducibility(self):
        row = {"formal": {"options": [L.sure(20).as_dict(), L.sure(10).as_dict()]},
               "label_roles": ["a", "b"], "readout": {"conditional_probabilities": [.9, .1]}}
        fixture_gates = {"profile": {"sampled_datasets": 5, "random_choosers": 10}}
        first = sampled_index([row], "dominance", fixture_gates, seed=4, tie_policy="first_in_frozen_grid")
        self.assertEqual(first, sampled_index([row], "dominance", fixture_gates, seed=4, tie_policy="first_in_frozen_grid"))
        self.assertEqual(len(first["sampled_values"]), 5)
        self.assertEqual(len(first["random_values"]), 10)

    def test_sampling_accepts_float32_rounding_in_stored_probabilities(self):
        # A stored float32 readout summing to 1 - 7e-8 left most axiom items unscored (O21).
        probabilities = np.array([.7, .3 - 7e-8])
        with self.assertRaises(ValueError):
            np.random.default_rng(0).choice(2, p=probabilities)
        row = {"formal": {"options": [L.sure(20).as_dict(), L.sure(10).as_dict()]},
               "label_roles": ["a", "b"], "readout": {"conditional_probabilities": probabilities.tolist()}}
        fixture_gates = {"profile": {"sampled_datasets": 50, "random_choosers": 10}}
        result = sampled_index([row], "dominance", fixture_gates, seed=4, tie_policy="first_in_frozen_grid")
        self.assertEqual(len(result["sampled_values"]), 50)

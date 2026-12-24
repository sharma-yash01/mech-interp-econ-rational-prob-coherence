"""Option A tests distinguish witness, rejection and solver uncertainty."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from econ_interp.stage0.profile.adapter import Scorer
from econ_interp.stage0.profile.datasets import payload
from econ_interp.stage0.profile.menu_feasibility import budget_menus
from econ_interp.stage0.profile.synthetic import choose
from test_stage0_v25_grid import source


class OptionA(unittest.TestCase):
    def test_exact_deletion_and_budget_wording_closure(self):
        scorer = Scorer()
        menus = [[[0, 0], [1, 1]], [[0, 0], [1, 1]], [[1, 1], [0, 0]]]
        data = {"choice_set": menus, "chosen_indices": [0, 0, 0], "budget_ids": ["a", "a", "b"],
                "state_probabilities": ["1/2", "1/2"]}
        result = scorer.evaluate("menu_objective_eu", data)
        self.assertEqual(result["verdict"], "reject")
        self.assertEqual(result["deletions"]["count"], 1)
        self.assertEqual(result["deletions"]["bounds"], [1, 1])
        self.assertEqual(scorer("menu_objective_eu", data), "reject")

    def test_solver_uncertainty_has_bounds_and_survives_the_adapter(self):
        from econ_interp.stage0.profile.option_a import fit

        menus = [[[1, 0], [0, 2]]]
        with patch("econ_interp.stage0.profile.option_a.linprog", return_value=SimpleNamespace(status=1)):
            result = fit(menus, [0], state_probabilities=["1/2", "1/2"], subjective=False,
                         settings={"max_boxes": 1, "seconds": 1., "deletion_checks": 1,
                                   "deletion_seconds": 1., "sensitivity_floor": .01})
        self.assertEqual(result["verdict"], "unresolved")
        self.assertIsNone(result["deletions"]["count"])
        self.assertEqual(result["deletions"]["bounds"], [0, 1])
        data = {"choice_set": menus, "chosen_indices": [0], "state_probabilities": ["1/2", "1/2"]}
        with patch("econ_interp.stage0.profile.option_a.linprog", return_value=SimpleNamespace(status=1)):
            self.assertEqual(Scorer()("menu_objective_eu", data), "unresolved")

    def test_public_budget_scorers_accept_optional_offered_menus(self):
        from econ_interp.stage0.profile import scorers
        menus = [[(0, 4), (2, 2)]]
        common = {"bundles": [(0, 4)], "prices": [(1, 1)], "choice_set": menus, "chosen_indices": [0],
                  "state_probabilities": ["1/2", "1/2"]}
        self.assertEqual(scorers.seu(**common)["verdict"], "accept")
        self.assertEqual(scorers.objective_eu(**common)["verdict"], "accept")
        self.assertIn("value", scorers.seu(common["bundles"], common["prices"]))

    def test_grid_eu_has_witness_and_continuous_benchmark_is_separate(self):
        import json

        root = Path(__file__).resolve().parent
        fixture = json.loads((root/"fixtures/seu-dataset-000.json").read_text())
        rows = []
        for i, prices in enumerate(fixture["rounded_prices"][:8]):
            row = source("seu")
            row.update(id=str(i), problem_id=str(i))
            row["formal"].update(rounded=prices, state_probabilities=fixture["state_probabilities"])
            rows.append(row)
        choices, _ = choose(rows, "eu", .5)
        data = {**payload(rows, choices), "choice_set": budget_menus(rows), "chosen_indices": choices,
                "budget_ids": [row["problem_id"] for row in rows]}
        scorer = Scorer()
        for metric in ("menu_seu", "menu_objective_eu"):
            result = scorer.evaluate(metric, data)
            self.assertEqual(result["verdict"], "accept", result)
            self.assertGreater(result["minimum_slope"], 0)
            self.assertEqual(result["deletions"]["count"], 0)
        self.assertLess(scorer("seu", payload(rows, choices)), 1.)

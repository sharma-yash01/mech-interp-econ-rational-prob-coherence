"""CPU-only comparisons of the finite-menu and continuous-budget scorers."""
import json
import unittest

import numpy as np
import yaml

from econ_interp.stage0.profile import menu_feasibility as menu
from econ_interp.stage0.profile import scorers
from econ_interp.stage0.profile.datasets import payload
from econ_interp.stage0.profile.synthetic import choose
from test_economic_agent_controls import ROOT, budget_rows


class MenuFeasibilityTests(unittest.TestCase):
    def test_seu_and_objective_eu_accept_historical_menu_optimizers(self):
        snapshot = json.loads((ROOT / "tests/fixtures/seu-dataset-000.json").read_text())
        rows = budget_rows("seu", snapshot["rounded_prices"], snapshot["state_probabilities"])
        rows = [{**row, "split": "fixture"} for row in rows]
        policy = yaml.safe_load((ROOT / "config/scientific-spec.yaml").read_text())["synthetic_agents"]
        offered = menu.budget_menus(rows)
        for alpha in policy["eu"]["alpha_grid"]:
            choices, _ = choose(rows, "eu", alpha, tolerance=policy["equality_tolerance"])
            legacy = payload(rows, choices)
            with self.subTest(alpha=alpha):
                original_e = scorers.seu(legacy["bundles"], legacy["prices"])["value"]
                original_oeu = scorers.objective_eu(**legacy)["feasible"]
                subjective = menu.seu(offered, choices, max_boxes=31)
                objective = menu.objective_eu(offered, choices, snapshot["state_probabilities"])
                for fit in (subjective, objective):
                    self.assertIs(fit["feasible"], True,
                                  f"Continuous-budget E={original_e:.6g}, objective EU={original_oeu}. "
                                  f"Menu scorer reason={fit['reason']}.")
                    self.assertEqual(fit["comparisons"], 40 * 65)

                    # Check the witness by rebuilding scores from the payouts,
                    # independently of the LP constraint construction.
                    utility = dict(zip(fit["utility_knots"], fit["utility"]))
                    for alternatives, selected in zip(offered, choices):
                        scores = np.array([[utility[str(x)] for x in bundle]
                                           for bundle in alternatives]) @ fit["beliefs"]
                        self.assertGreaterEqual(scores[selected] + scorers.SOLVER_TOL, scores.max())
                self.assertEqual(original_oeu, alpha == 1.)
                self.assertEqual(original_e == 1., alpha == 1.)

    def test_menu_garp_does_not_create_edges_to_absent_bundles(self):
        for step, returns in ((5, [["1.85", "2.38"], ["1.64", "2.86"]]),
                              (1, [["0.30", "1.71"], ["0.48", "0.55"]])):
            with self.subTest(grid_step=step):
                rows = budget_rows("afriat", returns, ["1/2"] * 2)
                bounds = [str(amount) for amount in range(0, 101, step)]
                rows = [{**row, "split": "fixture", "candidates": bounds} for row in rows]
                offered = menu.budget_menus(rows)
                choices = []
                for alternatives in offered:
                    bundles = np.asarray(alternatives, float)
                    choices.append(int((bundles.min(axis=1) + .001 * bundles.sum(axis=1)).argmax()))
                original = payload(rows, choices)
                self.assertFalse(scorers.garp(**original))
                self.assertEqual(menu.garp(offered, choices), {"feasible": True, "cycle": None})

    def test_menu_garp_accepts_ties_but_reports_strict_cycles(self):
        ties = [[(2, 0), (0, 2)], [(0, 2), (2, 0)]]
        self.assertTrue(menu.garp(ties, [0, 0])["feasible"])
        strict = [[(2, 0), (0, 3)], ties[1]]
        self.assertEqual(menu.garp(strict, [0, 0]),
                         {"feasible": False, "cycle": [0, 1, 0], "strict_edge": [0, 1]})
        self.assertIs(menu.seu(strict, [0, 0], max_boxes=1)["feasible"], False)
        self.assertIs(menu.objective_eu(strict, [0, 0], [.5, .5])["feasible"], False)

    def test_seu_can_find_a_nonuniform_belief_and_preserves_unresolved_status(self):
        offered = [[(0, 1), (2, 0)]]
        objective = menu.objective_eu(offered, [0], [.75, .25])
        self.assertIs(objective["feasible"], False)
        limited = menu.seu(offered, [0], max_boxes=1)
        self.assertIsNone(limited["feasible"])
        self.assertEqual(limited["reason"], "belief_search_unresolved")
        fit = menu.seu(offered, [0], max_boxes=8)
        self.assertIs(fit["feasible"], True)
        self.assertGreater(fit["beliefs"][1], fit["beliefs"][0])

    def test_seu_rejects_incompatible_beliefs_without_a_garp_cycle(self):
        # With u(0)=0 and u(4)=1, concavity gives u(3)>=.75. Each
        # chosen gamble requires at least .75 belief in its paying state.
        offered = [[(0, 4), (3, 3)], [(4, 0), (3, 3)]]
        self.assertIs(menu.garp(offered, [0, 0])["feasible"], True)
        fit = menu.seu(offered, [0, 0], max_boxes=31)
        self.assertIs(fit["feasible"], False)
        self.assertEqual(fit["reason"], "belief_region_infeasible")

    def test_utility_witness_respects_concavity_on_unequal_knots(self):
        # At equal beliefs the midpoint lottery beats the sure option only
        # at equality of three collinear utility ordinates.
        offered = [[(0, 4), (2, 2)], [(2, 2), (0, 4), (1, 1)]]
        fit = menu.objective_eu(offered, [0, 0], [.5, .5])
        self.assertIs(fit["feasible"], True)
        self.assertEqual(fit["utility"], [0., .25, .5, 1.])
        contrary = [[(0, 4), (3, 3)]]
        self.assertIs(menu.garp(contrary, [0])["feasible"], True)
        fixed = menu.objective_eu(contrary, [0], [.5, .5])
        self.assertIs(fixed["feasible"], False)
        self.assertEqual(fixed["reason"], "infeasible_lp")

    def test_bad_menu_or_protected_rows_are_refused(self):
        with self.assertRaisesRegex(ValueError, "offered"):
            menu.garp([[(1, 0), (0, 1)]], [2])
        with self.assertRaisesRegex(ValueError, "profile designs or fixtures"):
            menu.budget_menus([{"split": "test"}])
        with self.assertRaisesRegex(ValueError, "full support"):
            menu.objective_eu([[(1, 0), (0, 1)]], [0], [1., 0.])

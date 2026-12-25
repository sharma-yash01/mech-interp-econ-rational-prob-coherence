"""CPU fixtures for §§1–19 of the Y1 economic test plan.

Positive controls fail when an instrument rejects or obscures known behavior.
Some fixtures test robustness beyond the configured scientific gates.
These fixtures use no model inference and do not provide full study acceptance.
"""
from fractions import Fraction
import json
from pathlib import Path
import unittest

import numpy as np
import yaml

from econ_interp.shared.config import Template
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.profile_grid import grid
from econ_interp.shared.response_protocol import PROTOCOL, annotate_ce_readout, transform_prompt
from econ_interp.shared.templates import render
from econ_interp.stage0.behavior.choice_models import priority_cue, value
from econ_interp.stage0.behavior.fit import loss_vector
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.behavior.select import utility_gate
from econ_interp.stage0.profile import choice_indices, scorers
from econ_interp.stage0.profile.datasets import payload
from econ_interp.stage0.profile.synthetic import choose
from econ_interp.stage0.stimuli.pairs import certainty_pairs
from econ_interp.stage0.stimuli.profile_items import construct, menu

ROOT = Path(__file__).resolve().parents[1]
GATES = yaml.safe_load((ROOT / "config/gates.yaml").read_text())
TEMPLATE = Template(id="fixture", prefix="", instruction="Answer {labels}.", few_shot="")


def budget_rows(kind, prices, probabilities):
    return [
        {"formal": {"kind": kind, "rounded": price, "state_probabilities": probabilities},
         "candidates": grid(kind)}
        for price in prices
    ]


def response(item, index, weights):
    roles = item.get("roles", list("abc")[:len(item["options"])])
    return {"formal": item, "item_index": index, "label_roles": roles,
            "readout": {"conditional_probabilities": [weights.get(role, 0.) for role in roles]}}


def best_role(item, score):
    roles = item.get("roles", list("abc")[:len(item["options"])])
    return max(zip(roles, item["options"]), key=lambda pair: score(Lottery.from_dict(pair[1])))[0]


def programmed_choices(items, score):
    return [response(item, i, {best_role(item, score): 1.}) for i, item in enumerate(items)]


def choice_probability(a, b, family, params, *, position=0., sign=1):
    row = {"a": a.as_dict(), "b": b.as_dict(), "a_first_sign": sign, "a_label_sign": 1}
    spec = {"family": family, "noise": {"kind": "contextual", "link": "logit"}}
    controls = {"noise_scale": .15, "position": position, "label": 0., "lapse": 0.}
    return probability(row, spec, {**controls, **params}, GATES)


def ce_readout(lottery, alpha, *, reported_amount=None):
    item = {"kind": "ce", "lottery": lottery.as_dict()}
    row = render(item, TEMPLATE, "canonical", "forward")
    row.update(formal=item, id="ce-fixture", split="pilot", analysis="primary")
    row = transform_prompt(row, PROTOCOL)
    true_ce = lottery.utility(alpha) ** (1 / alpha)
    amounts = np.array([m["amount_dollars"] for m in row["ce_amount_mapping"]])
    if reported_amount is None:
        reported_amount = amounts[np.abs(amounts - true_ce).argmin()]
    selected = np.flatnonzero(amounts == reported_amount).item()
    probabilities = np.zeros(len(amounts))
    probabilities[selected] = 1.
    logs = np.full(len(amounts), -1000.)
    logs[selected] = 0.
    return true_ce, annotate_ce_readout({
        "candidates": row["candidates"],
        "probabilities": probabilities.tolist(),
        "summed_log_probabilities": logs.tolist(),
        "token_log_probabilities": [[score] for score in logs],
    }, row)["conditional_mean_dollars"]


class BudgetAgentControls(unittest.TestCase):
    def test_garp_ccei_and_mpi_accept_consistent_budget_agents(self):
        """§§1–3. Check both the implemented grid and the guide's whole-dollar grid."""
        cases = (
            (grid("afriat"), [["1.85", "2.38"], ["1.64", "2.86"]]),
            ([str(i) for i in range(101)], [["0.30", "1.71"], ["0.48", "0.55"]]),
        )
        for candidates, returns in cases:
            with self.subTest(menu_size=len(candidates)):
                self.assert_budget_agent_consistency(candidates, returns)

    def assert_budget_agent_consistency(self, candidates, returns):
        rows = budget_rows("afriat", returns, ["1/2"] * 2)
        for row in rows:
            row["candidates"] = candidates
        allocations = np.array([int(a) for a in candidates])
        # u(x,y) = min(x,y) + .001(x+y), with the continuous optimum at x=y.
        def utility(bundles):
            return bundles.min(axis=-1) + .001 * bundles.sum(axis=-1)

        menu_bundles = [np.asarray(payload([row] * len(allocations), range(len(allocations)))["bundles"], float)
                        for row in rows]
        indices = [int(utility(bundles).argmax()) for bundles in menu_bundles]
        discrete = payload(rows, indices)
        prices = discrete["prices"]
        optimum = 100 / (1 / np.asarray(returns, float)).sum(axis=1)
        continuous = np.column_stack([optimum, optimum])

        mpi_options = {"max_cycle_length": 2, "max_cycles": 10,
                       "aggregation": "mean", "normalization": "expenditure_fraction"}
        for domain, bundles in (("continuous", continuous), ("menu", discrete["bundles"])):
            quantities = np.asarray(bundles, float)
            expenditures = np.asarray(prices, float) * quantities
            cross_costs = (np.asarray(prices, float) * quantities[::-1]).sum(axis=1)
            cross_offered = [
                bool(np.any(np.all(np.isclose(offered, other), axis=1)))
                for other, offered in zip(quantities[::-1], menu_bundles)
            ]
            details = (
                f"Returns by budget={returns}; chosen spends={expenditures.round(3).tolist()}; "
                f"cross-costs against budget 100={cross_costs.round(4).tolist()}; "
                f"other bundle on menu={cross_offered}."
            )
            with self.subTest(domain=domain, metric="GARP"):
                if domain == "menu":
                    self.assertTrue(scorers.garp(bundles, prices, choice_set=menu_bundles, chosen_indices=indices), details)
                    self.assertFalse(scorers.garp(bundles, prices), details)
                else:
                    self.assertTrue(scorers.garp(bundles, prices), details)
            with self.subTest(domain=domain, metric="CCEI"):
                value = scorers.ccei(bundles, prices)["value"]
                if domain == "menu":
                    self.assertGreaterEqual(value, GATES["profile"]["coherence_precondition"]["ccei_min"], details)
                    self.assertLess(value, 1., details)
                else:
                    self.assertEqual(value, 1., details)
            with self.subTest(domain=domain, metric="MPI"):
                pump = scorers.mpi(bundles, prices, **mpi_options)
                if domain == "menu":
                    self.assertGreater(pump["value"], 0., details)
                else:
                    self.assertEqual(pump["value"], 0., details)

    def test_seu_and_objective_eu_accept_programmed_expected_utility_agents(self):
        """§§4–5. Both scorers should accept a programmed EU optimizer."""
        snapshot = json.loads((ROOT / "tests/fixtures/seu-dataset-000.json").read_text())
        rows = budget_rows("seu", snapshot["rounded_prices"], snapshot["state_probabilities"])
        expected_e = GATES["profile"]["seu"]["eu_agent_E"]
        self.assertEqual(len(rows), 40)
        self.assertEqual(len(rows[0]["candidates"]), 66)
        policy = yaml.safe_load((ROOT / "config/scientific-spec.yaml").read_text())
        for alpha in policy["synthetic_agents"]["eu"]["alpha_grid"]:
            choices, _ = choose(rows, "eu", alpha, tolerance=policy["synthetic_agents"]["equality_tolerance"])
            data = payload(rows, choices)
            beliefs = data["state_probabilities"]
            prices = np.asarray(data["prices"], float)
            if alpha == 1.:
                optimum = np.zeros_like(prices)
                best = (beliefs / prices).argmax(axis=1)[:, None]
                np.put_along_axis(optimum, best, 100 / np.take_along_axis(prices, best, axis=1), axis=1)
            else:
                optimum = (beliefs / prices) ** (1 / (1 - alpha))
                optimum *= 100 / (prices * optimum).sum(axis=1, keepdims=True)
            menu_bundles = np.asarray(data["bundles"], float)
            off_menu = np.any(~np.isclose(optimum * prices / 10,
                                          np.rint(optimum * prices / 10)), axis=1)
            example = int(np.argmax((optimum ** alpha - menu_bundles ** alpha) @ beliefs))
            details = (
                f"Dataset={snapshot['source_dataset'][1]}; beliefs={snapshot['state_probabilities']}; "
                f"continuous optima off the grid={off_menu.sum()}/{len(rows)}. "
                f"Example budget {example + 1} prices={prices[example].tolist()}, "
                f"menu spend={(menu_bundles[example] * prices[example]).round(3).tolist()}, "
                f"continuous spend={(optimum[example] * prices[example]).round(3).tolist()}."
            )
            for domain, bundles in (("continuous", optimum), ("menu", data["bundles"])):
                with self.subTest(alpha=alpha, domain=domain, metric="SEU"):
                    report = scorers.seu(bundles, data["prices"])
                    violation = report["diagnostics"]["violation"]
                    if domain == "continuous" or alpha == 1.:
                        self.assertEqual(report["value"], expected_e, details)
                    else:
                        self.assertLess(report["value"], expected_e, details)
                with self.subTest(alpha=alpha, domain=domain, metric="objective EU"):
                    report = scorers.objective_eu(bundles, data["prices"], beliefs)
                    if domain == "continuous":
                        self.assertTrue(report["feasible"], details)
                    else:
                        from econ_interp.stage0.profile.menu_feasibility import budget_menus
                        menus = budget_menus([{**row, "split": "fixture"} for row in rows])
                        arguments = dict(choice_set=menus, chosen_indices=choices, state_probabilities=beliefs)
                        self.assertEqual(scorers.menu_seu(**arguments)["verdict"], "accept", details)
                        self.assertEqual(scorers.menu_objective_eu(**arguments)["verdict"], "accept", details)

    def test_exploratory_dutch_book_preserves_coherence_through_grid_rounding(self):
        """§11. Include exact grid reports and an off-grid robustness check."""
        members = [[0], [1], [0, 1]]
        rows = [{"formal": {"kind": "belief", "atoms": list("abc"), "members": event},
                 "candidates": grid("belief")} for event in members]
        candidates = [int(a) for a in grid("belief")]
        for atom_percent in ((5, 5, 90), (3, 3, 94)):
            with self.subTest(atom_percent=atom_percent):
                masses = [Fraction(p, 100) for p in atom_percent]
                exact = [sum(masses[i] for i in event) for event in members]
                indices = [min(range(len(candidates)), key=lambda i: abs(candidates[i] - 100 * p))
                           for p in exact]
                rounded = payload(rows, indices)
                self.assertEqual(scorers.dutch_book(exact, rounded["incidence"])["value"], 0.)
                scores = scorers.dutch_book_interval(**rounded)
                self.assertEqual(scores["value"], 0.,
                                 f"Events A, B, A∪B (A and B disjoint): "
                                 f"exact={[float(p) for p in exact]}, "
                                 f"rounded={rounded['probabilities'].tolist()}.")


class LinkedChoiceAgentControls(unittest.TestCase):
    def test_common_ratio_and_common_consequence_detect_linked_reversal(self):
        """§§6–7. Stable EU preserves the ranking under either shared mixture."""
        params = {"a_p": "1/2", "a_hi": 100, "a_lo": 0,
                  "b_p": 1, "b_hi": 30, "b_lo": 30, "weight": "1/2"}
        for family, extra in (("independence_ratio", {}),
                              ("independence_consequence", {"common_amount": 11})):
            with self.subTest(family=family):
                items, _ = construct(family, {**params, **extra})
                rows = programmed_choices(items, lambda lottery: lottery.utility(.5))
                self.assertTrue(choice_indices.independence(rows)["consistent_weak_ranking"])
                second_role = best_role(items[1], lambda lottery: lottery.utility(.5))
                rows[1] = response(items[1], 1, {"b" if second_role == "a" else "a": 1.})
                self.assertFalse(choice_indices.independence(rows)["consistent_weak_ranking"])

    def test_transitivity_detects_cycle(self):
        """§8. The third comparison reverses the implied ranking."""
        a, b, c = map(Lottery.sure, (30, 20, 10))
        items = [menu(a, b), menu(b, c), menu(a, c)]
        rows = programmed_choices(items, lambda lottery: lottery.ev)
        coherent = choice_indices.weak_transitivity(rows)
        self.assertTrue(coherent["weak_stochastic_transitivity"])
        self.assertTrue(coherent["ordering_mixture_comparison"]["compatible"])
        rows[2] = response(items[2], 2, {"b": 1.})
        result = choice_indices.weak_transitivity(rows)
        self.assertFalse(result["weak_stochastic_transitivity"])
        self.assertFalse(result["ordering_mixture_comparison"]["compatible"])

    def test_dominance_detects_inferior_choice(self):
        """§9. A maximum-probability cue can choose the inferior option."""
        a, b = Lottery.two("1/2", 30, 20), Lottery.sure(10)
        item = menu(a, b)
        good = programmed_choices([item], lambda lottery: lottery.utility(.5))[0]
        cue = programmed_choices([item], lambda lottery: max(p for p, _ in lottery.outcomes))[0]
        self.assertFalse(choice_indices.dominance(good)["modal_violation"])
        self.assertTrue(choice_indices.dominance(cue)["modal_violation"])

    def test_exploratory_regularity_detects_target_increase_in_either_decoy_position(self):
        """§10. An EU agent is stable while a context-dependent agent shifts."""
        params = {"a_p": 1, "a_hi": 30, "a_lo": 30, "b_p": "1/2", "b_hi": 80, "b_lo": 0,
                  "c_p": "1/2", "c_hi": 60, "c_lo": 0}
        items, _ = construct("decoy", params)
        rows = programmed_choices(items, lambda lottery: lottery.ev)
        self.assertFalse(choice_indices.regularity(rows)["violation"])
        rows = [response(items[0], 0, {"a": .6, "b": .4})] + [
            response(item, i, {"a": .3, "b": .6, "c": .1})
            for i, item in enumerate(items[1:], 1)
        ]
        failed = choice_indices.regularity(rows)
        self.assertTrue(failed["violation"])
        for shift in failed["probability_increases"]:
            self.assertAlmostEqual(shift["b"], .2)

    def test_presentation_invariance_detects_position_agent(self):
        """§19. Choice follows the lottery or the first position across renderings."""
        a, b = Lottery.two("1/2", 80, 0), Lottery.sure(20)
        item = menu(a, b)
        unbiased = choice_probability(a, b, "ev", {})
        for frame, frame_text in (("canonical", "50%"), ("units", "8000 cents"),
                                  ("fraction", "1/2"), ("labels", "Option 1:")):
            for order in ("forward", "reverse"):
                for prefix in ("", "Choose a lottery."):
                    with self.subTest(frame=frame, order=order, prefix=prefix):
                        template = TEMPLATE.model_copy(update={"prefix": prefix})
                        rendered = render(item, template, frame, order)
                        self.assertIn(frame_text, rendered["body"])
                        for role, span in rendered["spans"].items():
                            start, end = span["line"]
                            role_label = rendered["labels"][rendered["label_roles"].index(role)]
                            self.assertTrue(rendered["body"][start:end].startswith(f"Option {role_label}:"))
                        sign = 1 if rendered["listing_order"][0] == "a" else -1
                        self.assertEqual(sign, 1 if order == "forward" else -1)
                        self.assertEqual(choice_probability(a, b, "ev", {}, sign=sign), unbiased)
                        biased = choice_probability(a, b, "ev", {}, position=4., sign=sign)
                        self.assertEqual(biased > .5, order == "forward")


class ValuationAgentControls(unittest.TestCase):
    def assert_agent_beats_rival(self, observed, rival):
        self.assertGreater(loss_vector([observed], [rival])[0],
                           loss_vector([observed], [observed])[0])

    def test_risk_curvature_distinguishes_eu_from_ev(self):
        """§12. Concave utility prefers the sure option while EV prefers the gamble."""
        a, b = Lottery.sure(30), Lottery.two("1/2", 80, 0)
        eu = choice_probability(a, b, "crra", {"alpha": .5})
        ev = choice_probability(a, b, "ev", {})
        self.assertGreater(eu, .5)
        self.assertLess(ev, .5)
        self.assert_agent_beats_rival(eu, ev)

    def test_risk_curvature_gate_rejects_ev_indistinguishable_parameter_interval(self):
        """§12. A fixture enters the EV branch when uncertainty includes linear utility."""
        predictions, ev_predictions, cue_predictions, rows = [], [], [], []
        for i, sure in enumerate((27, 28, 29, 30)):
            a, b = Lottery.sure(sure), Lottery.two("1/2", 80, 0)
            eu = choice_probability(a, b, "crra", {"alpha": .5})
            predictions.append(eu)
            ev_predictions.append(choice_probability(a, b, "ev", {}))
            cue_predictions.append(.1)  # A maximum-payoff agent with 10% choice noise.
            rows.append({"split": "validation", "cluster_id": str(i), "b_type": "risky",
                         "observed_probability": eu})
        for interval, branch in (([.45, .55], "utility"), ([.45, 1.05], "ev")):
            with self.subTest(interval=interval):
                result = utility_gate(
                    rows, predictions, ev_predictions, cue_predictions, {"alpha": interval},
                    list(zip(predictions, ev_predictions)), 0., "crra", GATES, 12,
                    tie_policy="half_credit",
                )
                self.assertEqual(result["branch"], branch,
                                 f"EV and priority comparisons={result['comparisons']}; "
                                 f"ranking disagreement={result['disagreement']:.3g}.")

    def test_probability_weighting_distinguishes_rdu_from_linear_probability(self):
        """§13. A rare gain has opposite rankings under the two probability laws."""
        a, b = Lottery.two("1/20", 100, 0), Lottery.sure(8)
        weighted = choice_probability(a, b, "rdu", {"alpha": 1., "gamma": .65})
        linear = choice_probability(a, b, "rdu", {"alpha": 1., "gamma": 1.})
        self.assertGreater(weighted, .5)
        self.assertLess(linear, .5)
        self.assert_agent_beats_rival(weighted, linear)

    def test_mixed_loss_distinguishes_cpt_from_loss_neutral_valuation(self):
        """§14. Loss weighting turns acceptance into rejection at positive EV."""
        a, b = Lottery.two("1/2", 30, -20), Lottery.sure(0)
        params = {"alpha_gain": 1., "alpha_loss": 1., "gamma_gain": 1., "gamma_loss": 1.}
        loss_averse = choice_probability(a, b, "cpt", {**params, "loss_aversion": 2.})
        neutral = choice_probability(a, b, "cpt", {**params, "loss_aversion": 1.})
        self.assertLess(loss_averse, .5)
        self.assertGreater(neutral, .5)
        self.assert_agent_beats_rival(loss_averse, neutral)

    def test_utility_cues_and_priority_can_disagree_on_offered_options(self):
        """§15. A comparison agent and a utility agent can predict opposite choices."""
        a, b = Lottery.sure(20), Lottery.two("1/2", 100, 0)
        eu = choice_probability(a, b, "crra", {"alpha": .5})
        self.assertLess(eu, .5)
        self.assertLess(value(a, "max_payoff", {}), value(b, "max_payoff", {}))
        self.assertGreater(value(a, "min_payoff", {}), value(b, "min_payoff", {}))
        self.assertGreater(value(a, "max_probability", {}), value(b, "max_probability", {}))
        self.assertGreater(value(a, "probability_of_minimum", {}), value(b, "probability_of_minimum", {}))
        self.assertEqual(priority_cue(a.as_dict(), b.as_dict(), GATES), 1.)
        # Mix a>b>c (40%), b>c>a (30%), and c>a>b (30%).
        mixture = scorers.ordering_mixture([.7, .7, .4])
        self.assertTrue(mixture["compatible"])
        self.assertFalse(scorers.ordering_mixture([.7, .7, .3])["compatible"])

    def test_certainty_effect_requires_value_matched_offered_options(self):
        """§16. An EV agent stays indifferent across a matched sure/risky B pair."""
        a, sure_b = Lottery.two("1/2", 76, 0), Lottery.sure(38)
        risky_b = Lottery.two("19/20", 40, 0)
        wrong_b = Lottery.two("19/20", 41, 0)
        row = {"id": "certainty-fixture", "a": a.as_dict(), "b": sure_b.as_dict()}
        fitted = {"fit_splits": ["pilot"], "spec": {"family": "ev"}, "params": {}}
        pairs = certainty_pairs([row], [risky_b.as_dict(), wrong_b.as_dict()],
                                fitted, GATES, iso_tolerance=0.)
        self.assertEqual([p["risky"]["b"] for p in pairs], [risky_b.as_dict()])
        sure = choice_probability(a, sure_b, "ev", {})
        risky = choice_probability(a, risky_b, "ev", {})
        self.assertEqual(sure, risky)
        def certainty_premium(lottery):
            return lottery.ev + int(len(lottery.outcomes) == 1)

        self.assertEqual(best_role(menu(a, sure_b), certainty_premium), "b")
        self.assertEqual(best_role(menu(a, risky_b), certainty_premium), "a")

    def test_ce_grid_preserves_distinct_indifference_rankings(self):
        """§17. A strict rank can be recovered only if the reports remain distinct."""
        for low_payoff, high_payoff in ((60, 100), (76, 84)):
            with self.subTest(payoffs=(low_payoff, high_payoff)):
                low, low_report = ce_readout(Lottery.two("1/2", low_payoff, 0), .5)
                high, high_report = ce_readout(Lottery.two("1/2", high_payoff, 0), .5)
                self.assertLess(low, high)
                if (low_payoff, high_payoff) == (76, 84):
                    self.assertEqual(low_report, high_report)
                else:
                    self.assertLess(low_report, high_report)

    def test_preference_reversal_distinguishes_grid_tie_from_conflicting_reports(self):
        """§18. A deliberate reversal should differ from a stable strict EU ranking."""
        for common_ev in (24, 4, 2):
            with self.subTest(ev=common_ev):
                high_p, low_p = ("4/5", "3/10") if common_ev == 24 else ("1", "1/2")
                items, _ = construct("preference_reversal", {
                    "high_probability": high_p, "low_probability": low_p, "ev": common_ev,
                })
                choice = best_role(items[0], lambda lottery: lottery.utility(.5))
                a, b = [Lottery.from_dict(item["lottery"]) for item in items[1:]]
                exact_a, report_a = ce_readout(a, .5)
                exact_b, report_b = ce_readout(b, .5)
                self.assertEqual(choice, "a")
                self.assertGreater(exact_a, exact_b)
                _, biased_report_b = ce_readout(b, .5, reported_amount=30)
                self.assertLess(report_a, biased_report_b)
                if common_ev == 2:
                    self.assertEqual(report_a, report_b)
                else:
                    self.assertGreater(report_a, report_b)

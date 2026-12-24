"""Fixture checks for split Stage 0 instruments and grouped controls."""
from pathlib import Path
import unittest

import yaml

from econ_interp.shared.guards import Blocked
from econ_interp.stage0.profile.synthetic import choose
from test_stage0_v25_grid import source, V2

ROOT = Path(__file__).resolve().parents[1]


class Stage0Power(unittest.TestCase):
    def test_shared_grouping_aligns_orders_and_pools_wordings_by_probability_form(self):
        from econ_interp.shared.response_protocol import prompt_variants
        from econ_interp.stage0.profile.datasets import profile_groups

        forms = {"0": "stated", "1": "stated", "2": "omitted", "3": "omitted"}
        variants = [r for i in range(4) for r in prompt_variants(source("seu", i), V2)]
        for row in variants:
            options = row["option_ids"]
            vector = [0.] * len(options)
            vector[0 if row["order"] == "forward" else -1] = 1.
            row["readout"] = {"option_ids": options, "probabilities": vector}
        grouped = profile_groups(variants, forms)
        self.assertEqual(len(grouped), 2)
        self.assertEqual({g[-1] for g in grouped}, {"stated", "omitted"})
        self.assertTrue(all(len(items) == 2 for items in grouped.values()))
        self.assertTrue(all(row["readout"]["probabilities"][0] == row["readout"]["probabilities"][-1] == .5
                            for items in grouped.values() for row in items))
        with self.assertRaisesRegex(ValueError, "both orders"):
            profile_groups(variants[:-1], forms)
        belief, = profile_groups([source("belief")], forms).values()
        self.assertEqual(belief[0]["wording_id"], 0)

    def test_zero_payout_has_negative_infinite_value_for_nonpositive_alpha(self):
        row = source("afriat")
        for alpha in (0, -1, -3):
            with self.subTest(alpha=alpha):
                indexes, ties = choose([row], "eu", alpha)
                self.assertTrue(all(0 < int(row["candidates"][index]) < 100 for index in ties[0]))
                self.assertIn(indexes[0], ties[0])

    def test_seu_or_belief_failure_leaves_afriat_available(self):
        from econ_interp.stage0.profile.power import family_admission
        records = {"afriat": {"decision": "PASS"}, "seu": {"decision": "FAIL"},
                   "belief": {"decision": "UNRESOLVED"}}
        self.assertEqual(family_admission(records), {"afriat": True, "seu": False, "belief": False})

    def test_belief_solver_failure_keeps_afriat_evidence_available(self):
        from econ_interp.stage0.profile.adapter import Scorer
        from econ_interp.stage0.profile.synthetic import option_a_evidence

        class IsolatedFailure(Scorer):
            def evaluate(self, name, data):
                if name == "dutch_book_interval":
                    raise RuntimeError("fixture belief LP numerical failure")
                if name == "garp":
                    return data["chosen_indices"][0] == 10
                return super().evaluate(name, data)

        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        policy["synthetic_agents"]["afriat_eu_alpha_grid"] = [.5]
        gates = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
        gates["profile"]["random_choosers"] = 2
        gates["profile"]["garp_power_random_fail_min"] = 0.0
        budget = source("afriat")
        budget["formal"]["rounded"] = ["1", "1"]
        result = option_a_evidence([budget, source("belief")], policy, gates, IsolatedFailure(),
                                   design_sha256="fixture", scorer_sha256="fixture", fixture=True)
        self.assertEqual(result["families"]["afriat"]["decision"], "PASS")
        self.assertEqual(result["families"]["belief"]["decision"], "UNRESOLVED")
        self.assertIn("fixture belief LP numerical failure",
                      str(result["families"]["belief"]["checks"]))

    def test_fixture_acceptance_cannot_unlock_cohort_even_if_afriat_passes(self):
        from econ_interp.shared.io import digest
        from econ_interp.stage0.profile.power import require_afriat
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        evidence = {"kind": "profile_power_family", "family": "afriat", "fixture": True, "decision": "PASS"}
        report = {"gate_id": "profile.power.afriat", "decision": "PASS", "model": None,
                  "inputs_sha256": digest(evidence)}
        with self.assertRaisesRegex(Blocked, "fixture|Fixture"):
            require_afriat([report], policy, [evidence])

    def test_an_unbound_affirmative_report_cannot_unlock_cohort(self):
        from econ_interp.shared.io import digest
        from econ_interp.stage0.profile.power import require_afriat
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        evidence = {"kind": "profile_power_family", "family": "afriat", "fixture": False,
                    "policy_sha256": digest(policy), "decision": "PASS"}
        report = {"gate_id": "profile.power.afriat", "decision": "PASS", "model": None,
                  "inputs_sha256": digest(evidence)}
        with self.assertRaisesRegex(Blocked, "evidence"):
            require_afriat([report], policy, [evidence])

    def test_unresolved_includes_all_cases_in_option_a_acceptance_rates(self):
        from econ_interp.stage0.profile.power import verdict_rates
        self.assertEqual(verdict_rates(["accept", "reject", "unresolved"]),
                         {"accept": 1/3, "reject": 1/3, "unresolved": 1/3})

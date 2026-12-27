"""Measurement fixtures for offered budgets, rounded beliefs and CE rules."""
import unittest

import numpy as np

from econ_interp.stage0.profile import scorers
from test_stage0_v25_grid import source


class ChoiceSetMeasurements(unittest.TestCase):
    def test_rounded_events_and_degenerate_intervals(self):
        incidence = [[1, 0, 0], [0, 1, 0], [1, 1, 0]]
        p = [.05, .05, .05]
        grid = [list(range(0, 101, 5))] * 3
        result = scorers.dutch_book(p, incidence, choice_set=grid)
        self.assertGreater(result["value"], 0)
        self.assertTrue(result["interval"]["coherent"])
        self.assertEqual(result["interval"]["value"], 0)
        violated = scorers.dutch_book_interval([.65, .65, .2], incidence, choice_set=grid)
        self.assertFalse(violated["coherent"])
        self.assertGreater(violated["value"], 0)
        self.assertAlmostEqual(min(violated["atom_gains"]), violated["value"])
        self.assertLessEqual(violated["stake_l1"], 1.)
        point = scorers.dutch_book_interval(p, incidence, half_width=0)
        self.assertAlmostEqual(point["value"], result["value"])
        self.assertEqual(scorers.dutch_book_interval([0, 1], [[0, 0], [1, 1]])["intervals"],
                         [[0., .025], [.975, 1.]])

    def test_required_coherence_is_written_without_optional_solver_success(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from econ_interp.shared.io import read_parquet, write_json
        from econ_interp.shared.response_protocol import GRID_PROTOCOL
        from econ_interp.stage0.runner import profiles

        row = {"id": "a", "family": "afriat", "split": "profile", "model_revision": "fixture",
               "response_protocol": GRID_PROTOCOL, "formal": {"kind": "afriat"}}
        measure_group = {("afriat", "budget", "primary", "N", "combined"): [row]}
        config = {"stimuli": "stimuli", "scores": ["scores"], "bindings": "bindings.json",
                  "output": "results", "model": "fixture", "seed": 1, "equality_tolerance": 0.,
                  "tie_policy": "first_in_frozen_grid", "coherence_dataset": "afriat:budget:N:combined:ccei",
                  "seu_forms": {"0": "stated", "1": "omitted"}}
        gates = {"profile": {"coherence_precondition": {"ccei_min": .95}}}

        def measure(items, scorer, metric, gates, **kwargs):
            if metric != "ccei":
                raise RuntimeError("optional measurement did not converge")
            return {"metric": metric, "modal": .97, "random_p95": .3}

        for acceptance, expected in [("PASS", "PASS"), ("FAIL", "UNRESOLVED")]:
            with self.subTest(acceptance=acceptance), TemporaryDirectory() as folder:
                root = Path(folder)
                write_json(root/"stimuli/design_manifest.json", {})
                write_json(root/"scores/complete.json", {"model": {"name": "fixture"}})
                write_json(root/"bindings.json", {})
                write_json(root/"config/scientific-spec.yaml",
                           {"profile": {"seu_forms": config["seu_forms"], "budget_utility_fits": {}}})
                with patch("econ_interp.stage0.behavior.data.join", return_value=[row]), \
                     patch("econ_interp.stage0.profile.adapter.Scorer"), \
                     patch("econ_interp.stage0.profile.synthetic.option_a_evidence", return_value={}), \
                     patch("econ_interp.stage0.profile.power.check", return_value={"afriat": {"decision": acceptance}}), \
                     patch("econ_interp.stage0.profile.vendor.verify", return_value={"sha256": "fixture"}), \
                     patch("econ_interp.stage0.profile.datasets.profile_groups", return_value=measure_group), \
                     patch("econ_interp.stage0.profile.datasets.option_a_distribution", side_effect=measure), \
                     patch("econ_interp.stage0.profile.budget_fits.fit_budget_utilities", side_effect=RuntimeError("advisory fit failed")), \
                     patch("econ_interp.stage0.runner.emit") as emit:
                    result = profiles(root, config, gates)
                self.assertEqual(result["coherence_decision"], expected)
                self.assertEqual(emit.call_args.args[3], expected)
                primary = list(read_parquet(root/"results/profile.parquet"))
                self.assertEqual(primary[0]["modal"], .97)
                self.assertFalse(primary[0]["advisory"])
                if acceptance == "PASS":
                    advisory = list(read_parquet(root/"results/profile_exploratory.parquet"))
                    self.assertTrue(any(row["reason"] == "advisory fit failed" for row in advisory))
                    self.assertTrue(all(row["advisory"] for row in advisory))

    def test_deferred_budget_fits_preserve_profile_and_resume_separately(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from econ_interp.shared.io import read_parquet, write_json
        from econ_interp.shared.response_protocol import GRID_PROTOCOL
        from econ_interp.stage0.runner import profiles

        rows = [{"id": arm, "family": "afriat", "split": "profile", "model_revision": "fixture",
                 "response_protocol": GRID_PROTOCOL, "formal": {"kind": "afriat"}} for arm in ("N", "P")]
        groups = {("afriat", "budget", "primary", row["id"], "combined"): [row] for row in rows}
        config = {"stimuli": "stimuli", "scores": ["scores"], "bindings": "bindings.json",
                  "output": "inline", "model": "fixture", "seed": 1, "equality_tolerance": 0.,
                  "tie_policy": "first_in_frozen_grid", "coherence_dataset": "afriat:budget:N:combined:ccei",
                  "seu_forms": {"0": "stated", "1": "omitted"}}
        gates = {"profile": {"coherence_precondition": {"ccei_min": .95}}}

        def measure(items, scorer, metric, gates, **kwargs):
            return {"metric": metric, "modal": .97, "random_p95": .3}

        def fit(items, settings, *, seed, stated):
            return {"arm": items[0]["id"], "seed": seed, "stated": stated}

        with TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root/"stimuli/design_manifest.json", {})
            write_json(root/"scores/complete.json", {"model": {"name": "fixture"}})
            write_json(root/"bindings.json", {})
            write_json(root/"config/scientific-spec.yaml",
                       {"profile": {"seu_forms": config["seu_forms"], "budget_utility_fits": {}}})
            with patch("econ_interp.stage0.behavior.data.join", return_value=rows), \
                 patch("econ_interp.stage0.profile.adapter.Scorer"), \
                 patch("econ_interp.stage0.profile.synthetic.option_a_evidence", return_value={}), \
                 patch("econ_interp.stage0.profile.power.check", return_value={"afriat": {"decision": "PASS"}}), \
                 patch("econ_interp.stage0.profile.vendor.verify", return_value={"sha256": "fixture"}), \
                 patch("econ_interp.stage0.profile.datasets.profile_groups", return_value=groups), \
                 patch("econ_interp.stage0.profile.datasets.option_a_distribution", side_effect=measure), \
                 patch("econ_interp.stage0.profile.budget_fits.fit_budget_utilities", side_effect=fit) as fitter, \
                 patch("econ_interp.stage0.runner.emit") as emit:
                profiles(root, config, gates)
                inline_gate = emit.call_args
                self.assertEqual(fitter.call_count, 2)

                fitter.side_effect = AssertionError("deferred evaluation executed the fitter")
                deferred = {**config, "output": "deferred", "budget_fits": "defer"}
                self.assertEqual(profiles(root, deferred, gates)["budget_fits"], "DEFERRED")
                self.assertEqual(emit.call_args, inline_gate)
                self.assertEqual(fitter.call_count, 2)
                self.assertEqual(list(read_parquet(root/"inline/profile.parquet")),
                                 list(read_parquet(root/"deferred/profile.parquet")))
                exploratory = list(read_parquet(root/"inline/profile_exploratory.parquet"))
                budget_rows = [item for item in exploratory if "fits" in item]
                self.assertEqual([item for item in exploratory if "fits" not in item],
                                 list(read_parquet(root/"deferred/profile_exploratory.parquet")))
                self.assertEqual(len(budget_rows), 2)
                before = {path: path.read_bytes() for path in (root/"deferred").iterdir()}

                only = {**deferred, "budget_fits": "only"}
                fitter.side_effect = [budget_rows[0]["fits"], KeyboardInterrupt()]
                with self.assertRaises(KeyboardInterrupt):
                    profiles(root, only, gates)
                records = root/"deferred/exploratory-budget-fits/records"
                self.assertEqual(len(list(records.glob("exploratory-*.json"))), 1)

                fitter.reset_mock(side_effect=True)
                fitter.side_effect = RuntimeError("advisory solver failed")
                self.assertEqual(profiles(root, only, gates)["incomplete"], 1)
                self.assertEqual(len(list(records.glob("exploratory-*.json"))), 1)
                fitter.reset_mock(side_effect=True)
                fitter.side_effect = fit
                self.assertEqual(profiles(root, only, gates)["incomplete"], 0)
                self.assertEqual(fitter.call_count, 1)
                self.assertEqual(fitter.call_args.args[0][0]["id"], "P")
                table = root/"deferred/exploratory-budget-fits/profile_budget_fits_exploratory.parquet"
                self.assertEqual(list(read_parquet(table)), budget_rows)
                self.assertEqual(emit.call_count, 2)
                self.assertTrue(all(path.read_bytes() == content for path, content in before.items()))
                with self.assertRaisesRegex(ValueError, "Resume identity mismatch"):
                    profiles(root, {**only, "seed": 2}, gates)

    def test_dominance_belief_resolutions_and_higher_mean(self):
        from econ_interp.stage0.profile.menu_statistics import objective_dominance, seu_dominance

        menus = [[[0, 0, 0], [1, 1, 1], [1, 0, 2]], [[0, 2, 1], [1, 1, 1]]]
        self.assertEqual(objective_dominance(menus, [0, 0], [1/3]*3)["flags"], [True, False])
        one = seu_dominance(menus, [0, 0], resolution=.01, device="cpu")
        five = seu_dominance(menus, [0, 0], resolution=.05, device="cpu")
        self.assertEqual(one["flags"], five["flags"])
        self.assertEqual(five["unflagged_share"], .5)
        self.assertEqual(five["resolution"], .05)
        self.assertAlmostEqual(sum(five["belief"]), 1.)

    def test_float32_grid_distributions_can_be_sampled_without_precision_errors(self):
        from econ_interp.stage0.profile.datasets import distribution

        candidates = ["0", "5", "10"]
        saved = [float(np.float32(1/3))] * 3
        vector = distribution({"candidates": candidates,
                               "readout": {"candidates": candidates, "probabilities": saved}})
        self.assertAlmostEqual(vector.sum(), 1., places=14)
        self.assertEqual(len(np.random.default_rng(7).choice(3, size=32, p=vector)), 32)

    def test_continuous_garp_benchmark_uses_bundles_and_prices(self):
        from unittest.mock import Mock

        from econ_interp.stage0.profile.datasets import option_a_distribution

        row = source("afriat")
        row["split"] = "fixture"
        row["readout"] = {"candidates": row["candidates"], "probabilities": [1.] + [0.] * 20}
        scorer = Mock()
        scorer.evaluate.return_value = True
        gates = {"profile": {"sampled_datasets": 1, "random_choosers": 1}}
        result = option_a_distribution([row], scorer, "continuous_garp", gates,
                                       seed=42, tie_policy="first_in_frozen_grid")
        self.assertEqual(result["metric"], "continuous_garp")
        self.assertEqual(result["modal"], 1.)
        self.assertEqual(scorer.evaluate.call_count, 3)
        for call in scorer.evaluate.call_args_list:
            metric, data = call.args
            self.assertEqual(metric, "garp")
            self.assertEqual(set(data), {"bundles", "prices"})

    def test_primary_ce_uses_mean_and_both_ties_stay_unresolved(self):
        from econ_interp.stage0.profile.ce import compare

        def record(vector):
            return {"probabilities": vector, "amount_mapping": [{"amount_dollars": i * 5} for i in range(21)]}

        for index in (0, 4):
            vec = [float(i == index) for i in range(21)]
            report = compare(record(vec), record(vec), "a")
            self.assertEqual(report["mean"], "unresolved")
            self.assertEqual(report["interval"], "unresolved")
        left, right = [0.] * 21, [0.] * 21
        left[4], left[5] = .6, .4
        right[3], right[4] = .4, .6
        report = compare(record(left), record(right), "a")
        self.assertEqual(report["mean"], "agreement")
        self.assertEqual(report["mode"], "unresolved")
        self.assertEqual(report["interval"], "unresolved")

    def test_descriptive_budget_fit_returns_out_of_fold_predictions(self):
        from econ_interp.stage0.profile.budget_fits import fit_budget_utilities
        from econ_interp.stage0.profile.synthetic import choose

        rows = []
        for i, r1 in enumerate(("0.6", "0.9", "1.2", "1.5", "1.9")):
            row = source("afriat")
            row.update(id=str(i), problem_id=str(i))
            row["formal"]["rounded"] = [r1, "1.3"]
            index, _ = choose([row], "eu", .5)
            row["readout"] = {"candidates": row["candidates"],
                              "probabilities": [float(j == index[0]) for j in range(21)]}
            rows.append(row)
        settings = {"folds": 5, "starts": 1, "maxiter": 12, "inner_maxiter": 40, "tolerance": 1e-7,
                    "bounds": {"alpha": [0.1, 1.], "cara": [0., 5.], "beta": [0., 5.], "gamma": [.3, 2.]}}
        result = fit_budget_utilities(rows, settings, seed=47, stated=True)
        self.assertEqual(set(result), {"crra", "cara", "expo_power", "gul", "rdu"})
        for family, evidence in result.items():
            self.assertEqual(len(evidence["folds"]), 5, family)
            self.assertEqual({v["id"] for v in evidence["predictions"]}, {str(i) for i in range(5)})
        predicted = result["crra"]["predictions"]
        self.assertTrue(all(r["chosen"] and r["continuous_optimum"] and r["best_offered"] for r in predicted))
        self.assertLess(np.mean([r["expenditure_shortfall"] for r in predicted]), .05)

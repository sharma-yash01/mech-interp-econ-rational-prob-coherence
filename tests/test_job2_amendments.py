"""Fixtures for the December 28 behavioral and Step 4 decisions."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import file_hash, read_json, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery, priority
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.behavior.gate_eval import HEURISTICS, evaluate, fit_development, option_value_disagreements
from econ_interp.stage0.behavior.select import utility_gate
from econ_interp.stage0.behavior.study_reports import cue_agreement, gate_table
from econ_interp.stage0.runner import emit
from econ_mechanistic.stage1 import screen


ROOT = Path(__file__).resolve().parents[1]
MODEL = "exploratory-qwen2.5-72b-instruct"
GATES = parse_data((ROOT/"config/gates.yaml").read_bytes())
GATES["bootstrap"].update(gate_B=12, descriptive_B=12)


def crossed(agent):
    result = []
    for split in ("train", "validation"):
        for i in range(24):
            sure = i >= 12
            a = Lottery.two("4/5", 10+i, 0).as_dict()
            b = (Lottery.sure(23+i) if sure else Lottery.two("1/5", 85+i*4, 0)).as_dict()
            differences = {name: value(a, name, {})-value(b, name, {}) for name in ("ev", "chance_of_winning")}
            gap = agent(differences, sure)
            for order in (-1, 1):
                for letter in (-1, 1):
                    result.append({"split": split, "id": f"{split}-{i}-{order}-{letter}", "problem_id": f"{split}-{i}",
                                   "item_index": 0, "family": "gain", "b_type": "sure" if sure else "risky",
                                   "a": a, "b": b, "a_first_sign": order, "a_label_sign": letter, "cluster_id": f"{split}-{i}",
                                   "template": "canonical", "frame": "canonical", "observed_gap": gap+.05*letter})
    return result


class BehaviorAmendments(unittest.TestCase):
    def test_cue_agreement_distinguishes_chance_from_certainty_and_seals_test(self):
        chance = crossed(lambda features, _: features["chance_of_winning"]*10)
        sure = crossed(lambda features, sure: -2. if sure else features["ev"])
        def reported(rows):
            return cue_agreement(rows, GATES, seed=3, consistency_min=.1)["by_B_type"]["risky"][
                "agree_with_cue_over_ev"]["chance_of_winning"]
        self.assertGreater(reported(chance)["count"], 0)
        self.assertEqual(reported(chance)["share"], 1.)
        self.assertEqual(reported(sure)["share"], 0.)
        with self.assertRaisesRegex(RuntimeError, "train and validation"):
            reported([*chance, {"split": "test"}])

    def test_value_disagreement_ignores_letter_and_uses_the_priority_probability_direction(self):
        options = crossed(lambda features, _: 0.)
        model = {"spec": {"family": "crra"}, "params": {"alpha": .6, "label": 0, "position": 0}}
        self.assertEqual(option_value_disagreements(options, model),
                         option_value_disagreements(options, {**model, "params": {"alpha": .6, "label": 99, "position": -99}}))
        a, b = Lottery.two(".8", 80, 0), Lottery.two(".2", 80, 0)
        self.assertEqual(priority(a, b, .1, .1), "A")
        self.assertGreater(value(a, "probability_of_minimum", {}), value(b, "probability_of_minimum", {}))
        self.assertLess(value(a, "probability_of_minimum_legacy", {}), value(b, "probability_of_minimum_legacy", {}))

    def test_risk_neutral_is_reported_only_when_preference_intervals_include_one(self):
        rows = [dict(split="validation", cluster_id=str(i), b_type="risky", observed_probability=.8) for i in range(4)]
        for alpha, neutral in (([.9, 1.1], True), ([1.3, 1.9], False)):
            result = utility_gate(rows, [.8]*4, [.5]*4, [.5]*4, {"alpha": alpha}, [(1., -1.)]*4, 0.,
                                  "crra", GATES, 2, tie_policy="half_credit", disagreement_kind="values")
            self.assertEqual(result["risk_neutral"], neutral)
            self.assertEqual(result["branch"], "ev" if neutral else "utility")

    def test_deciding_fit_is_risky_if_certainty_fires_and_historical_fit_is_retained(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            shutil.copytree(ROOT/"config", root/"config")
            emit(root, "C2.certainty", MODEL, "PASS", "risky_only", {"decision": "PASS", "risky_only": True}, {}, step=2)
            specs = {s["id"]: s for s in read_json(ROOT/"config/analysis/behavior-fit-specs.json")}
            best = {s["family"]: s["id"] for s in specs.values() if s["noise"]["kind"] == "contextual" and s["family"] != "cpt"}
            selection = {"best_by_family": best, "selected_id": best["crra"], "parameter_intervals": {"alpha": [.4, .8]}}
            items = [dict(split=split, id=f"{split}-{i}", b_type=b, family="gain")
                     for split in ("pilot", "train") for i, b in enumerate(("sure", "risky"))]
            def stub(rows, spec, gates, **kwargs):
                return {"id": spec["id"], "spec": spec, "fit_splits": sorted({r["split"] for r in rows}),
                        "row_ids": [row["id"] for row in rows]}
            with patch("econ_interp.stage0.behavior.fit.fit", side_effect=stub), patch(
                    "econ_interp.stage0.behavior.fit.joint_bootstrap", return_value=[
                        {"id": "draw", "params": {"alpha": .6}}]) as bootstrap:
                fit_development(root, {"output": "fits", "model": MODEL}, items, selection, specs, GATES)
            self.assertEqual(set(read_json(root/"fits/selected.fit.json")["row_ids"]), {"pilot-1", "train-1"})
            self.assertEqual({r["b_type"] for r in bootstrap.call_args.args[0]}, {"risky"})
            from econ_interp.shared.io import read_parquet
            self.assertTrue(all("train-0" in r["row_ids"] for r in read_parquet(root/"fits/fits-legacy-rule.parquet")))
            self.assertTrue((root/"fits/probability-of-minimum-pilot-refit.json").exists())

    def test_old_rule_cannot_choose_the_published_branch(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copytree(ROOT/"config", root/"config")
            certainty = emit(root, "C2.certainty", MODEL, "PASS", "risky_only",
                             {"decision": "PASS", "risky_only": True}, {}, step=2)
            observations = [dict(row, observed_probability=.8) for row in crossed(lambda _, __: 1.)]
            best = {key: key for key in (*HEURISTICS, "ev")}
            families = [*best, "crra", "chance_of_winning-contextual"]
            fits = {key: {"id": key, "fit_splits": ["pilot", "train"], "params": {"alpha": .6},
                          "spec": {"family": key, "excluded_prompt_ids": []}} for key in families}
            trained = root/"fits"
            write_json(trained/"selected.fit.json", fits["crra"])
            write_json(trained/"selection.json",
                       {"selected_id": "crra", "best_by_family": best, "parameter_intervals": {"alpha": [.4, .8]}})
            write_parquet(trained/"fits.parquet", [fits[key] for key in families[:-1]])
            write_parquet(trained/"descriptive-fits.parquet", [fits[families[-1]]])
            write_parquet(trained/"fits-legacy-rule.parquet", [fits[key] for key in families[:-1]])
            write_json(trained/"fit-scope.json", {
                "model": MODEL, "risky_only": True, "certainty_sha256": certainty["inputs_sha256"],
                "parameter_intervals": {"alpha": [.4, .8]}, "parameter_interval_scope": "risky_B_pilot",
                "files": {path.name: file_hash(path) for path in trained.iterdir()}})
            inputs = root/"pairs"
            for name in ("dissociation.json", "dissociation-candidates.json", "dissociation-legacy.json"):
                write_json(inputs/name, observations)
            write_json(inputs/"inputs.json",
                       {"model": MODEL, "files": {path.name: file_hash(path) for path in inputs.iterdir()}})

            with (patch("econ_interp.stage0.runner.observations", return_value=observations),
                  patch("econ_interp.stage0.behavior.gate_eval.probability", return_value=.6),
                  patch("econ_interp.stage0.behavior.study_reports.write_cue_report"),
                  patch("econ_interp.stage0.behavior.select.utility_gate",
                        side_effect=[{"decision": "FAIL", "branch": "ev", "hit_rate": 1.,
                                      "failed_conditions": ["dissociation_disagreement"]},
                                     {"decision": "PASS", "branch": "utility", "hit_rate": 1.,
                                      "failed_conditions": []}]) as rules):
                result = evaluate(root, {"model": MODEL, "trained_output": "fits", "output": "evaluation",
                                         "dissociation_rows": "pairs/dissociation.json", "seed": 3,
                                         "hit_tie_policy": "half_credit", "calibration_bins": [0., .5, 1.]}, GATES)
            self.assertEqual([call.kwargs["disagreement_kind"] for call in rules.call_args_list], ["values", "probabilities"])
            self.assertEqual(result["branch"], "ev")
            self.assertEqual(read_json(root/"evaluation/utility_gate_legacy.json")["branch"], "utility")
            self.assertEqual(read_json(root/f"reports/gates/{MODEL}.C2.utility_gate.json")["branch_taken"], "ev")

    def test_gate_table_keeps_missing_and_partial_outcomes_visible(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("config", "decisions"):
                shutil.copytree(ROOT/name, root/name)
            emit(root, "C2.valid_mass", MODEL, "PASS", "eligible", {"decision": "PASS"}, {}, step=2)
            emit(root, "C2.utility_gate", MODEL, "FAIL", "ev",
                 {"decision": "FAIL", "failed_conditions": ["dissociation_disagreement"]}, {}, step=2)
            rows = gate_table(root, {"output": "table"})["models"]
            entry = next(row for row in rows if row["model"] == MODEL)
            self.assertEqual(len(rows), 14)
            self.assertTrue(entry["partial"])
            self.assertEqual(entry["gates"]["C2.utility_gate"]["failed_conditions"], ["dissociation_disagreement"])
            self.assertEqual(entry["gates"]["C7"]["status"], "not run")

    def test_gate_table_names_the_unresolved_causal_headline_after_c7(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            for name in ("config", "decisions"):
                shutil.copytree(ROOT/name, root/name)
            for gate in ("C2.valid_mass", "C2.coherence", "C3", "C3.confounds"):
                emit(root, gate, MODEL, "PASS", "accept", {"decision": "PASS"}, {}, step=2)
            emit(root, "C2.utility_gate", MODEL, "FAIL", "ev", {"decision": "FAIL"}, {}, step=2)
            for branch, expected in (("causal_headline_unresolved", "causal headline is unresolved because C7 failed"),
                                     ("redesign_before_freeze", "pending or blocked")):
                emit(root, "C7", MODEL, "FAIL", branch, {"decision": "FAIL"}, {}, step=3)
                entry = next(r for r in gate_table(root, {"output": "table"})["models"] if r["model"] == MODEL)
                self.assertEqual(entry["gates"]["C7"]["status"], "fail")
                self.assertIn(expected, entry["support"])

    def test_gate_table_reads_completed_development_collections_for_behavior_only_models(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("config", "decisions"):
                shutil.copytree(ROOT/name, root/name)
            model = "exploratory-qwen3-14b"
            original = f"artifacts/job1-train-validation/{model}/independent"
            swapped = f"artifacts/label-swap/{model}/train-validation-independent"
            for directory in (original, swapped):
                write_json(root/directory/"complete.json", {"status": "PASS"})
            write_json(root/f"artifacts/full-sweep-grid-v2/{model}/pairs/splits.json", {"assignments": {}})
            rows = crossed(lambda features, _: features["chance_of_winning"]*10)
            with patch("econ_interp.stage0.runner.observations", return_value=rows) as load:
                table = gate_table(root, {"output": "table", "build_cue_reports": True})
            load.assert_called_once()
            self.assertEqual(load.call_args.kwargs["allowed_splits"], {"train", "validation"})
            self.assertEqual(load.call_args.args[1]["scores"], [original])
            self.assertEqual(load.call_args.args[1]["swapped_scores"], [swapped])
            results = {row["model"]: row for row in table["models"]}
            self.assertEqual(results[model]["cue_agreement"]["resampling_unit"], "problem")
            self.assertEqual(results["exploratory-llama-3.1-70b-instruct"]["cue_agreement"]["status"], "not run")


class ScreenAmendments(unittest.TestCase):
    def test_site_transition_binds_exploratory_evidence_as_well_as_the_routing_gate(self):
        from econ_mechanistic.shared.study_job2_reports import publish

        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root/"job2"
            extra = output/"step04-exploratory-sites.json"
            write_json(extra, {"analysis": "exploratory"})
            site = {"layer": 4, "role": "a_final"}
            steps = {
                4: {"decision": "PASS", "candidates": [{"estimate": .8}], "exploratory_sites_sha256": file_hash(extra)},
                5: {"decision": "PASS", "sites": [site], "knockouts": [{"candidate": site, "numbers": {"estimate": .1}}]},
            }
            config = {"expansion_freeze": None, "target_receipt": "receipt.json"}
            evidence = {"model": MODEL, "identity_sha256": "a"*64, "localization_sha256": "b"*64}
            with patch("econ_mechanistic.shared.study_job2_reports.produce_transition") as transition:
                for step, result in steps.items():
                    value = {**evidence, "step": step, "result": result}
                    write_json(output/f"step{step:02d}.json", value)
                    publish(root, output, config, value, GATES)
            inputs = transition.call_args.kwargs
            self.assertIn("job2/step04-exploratory-sites.json", inputs["inputs"])
            self.assertEqual(inputs["gate_reports"], [f"reports/gates/{MODEL}.C2.{name}.json"
                                                       for name in ("localization", "routing")])
            path = root/f"reports/{MODEL}./C2.routing.evidence.json"
            self.assertEqual(read_json(path)["result"], steps[5])

    def test_all_cells_measured_exploratory_sites_cannot_rank_and_zero_control_is_verified(self):
        pairs = []
        for cell in range(1, 5):
            for cluster in range(3):
                tag = f"{cell}/{cluster}"
                row = {"sites": {"a": {"final": 2, "span": [1, 2], "numbers": [1]}}, "split": "fixture",
                       "exploratory_sites": {"b_final": 3, "a_last_number": 1, "answer_instruction_end": 4, "before_a": 0},
                       "input_ids": [1, 2, 3, 4, 5]}
                pairs.append({"id": tag, "cell": cell, "b_type": "risky", "cluster_id": str(cluster), "a_first_sign": 1,
                              "predicted_change": 1., "template": "canonical", "frame": "canonical",
                              "recipient": {**row, "id": tag+"a", "gap": 1.},
                              "donor": {**row, "id": tag+"b", "gap": 3. if cell in (1, 3) else 1.}})
        def patch_at(recipient, donor, site, source=None):
            effect = 0. if site.role == "before_a" else .8*(donor["gap"]-1.)+.5
            return {"gap": recipient["gap"]+effect, "valid_mass": .99}
        kernel = SimpleNamespace(fixture=True, revision="fixture", check=lambda _: None, patch=patch_at,
                                 capture_sites=lambda row, sites: dict.fromkeys(sites),
                                 baseline=lambda row: {"gap": row["gap"]})
        condition = GATES["primary_analysis"]
        kwargs = dict(layers=["layer.0"], repetitions=12, seed=2, npe_min=.5)
        result = screen.localize(kernel, pairs, primary=condition, ranking_cells=(1,), screen_cells=(1, 2, 3, 4),
                                 exploratory_roles=("b_final", "a_last_number", "answer_instruction_end"),
                                 zero_layers=(0,), zero_atol=.01, **kwargs)
        self.assertEqual(result["decision"], "PASS")
        self.assertEqual({row["cell"] for row in result["measurements"]}, {1})
        self.assertEqual({row["cell"] for row in result["supplementary_cells"]}, {2, 3, 4})
        self.assertEqual(set(result["candidates"][0]["cells_with_patch_swap_difference"]), {2, 3, 4})
        self.assertTrue(all(row["analysis"] == "exploratory" for row in result["exploratory_sites"]["sites"]))
        self.assertTrue(all(row["pass"] for row in result["exploratory_sites"]["zero_effect_controls"]))
        routed = screen.route(kernel, pairs, result, attention_path="attention", cost_max=.20, count=3,
                              report_cells=(1, 2, 3, 4), **kwargs)
        self.assertEqual({r["cell"] for r in routed["knockout_costs_by_cell"]}, {1, 2, 3, 4})

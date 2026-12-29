from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from econ_interp.shared.config import StimuliConfig, load
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.templates import variants
from econ_interp.stage0.runner import emit, measure_certainty
from econ_interp.stage0.stimuli import close_call, label_swap
from econ_interp.stage0.stimuli.pair_inputs import check_primary_recipient_supply, design_row, gain_rows
from econ_interp.stage0.stimuli.pairs import predicted_gap
from econ_interp.stage0.stimuli.profile_items import construct


ROOT = Path(__file__).resolve().parents[1]
MODEL = "exploratory-qwen2.5-72b-instruct"
GATES = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
SPEC = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
RULE = SPEC["analysis"]["job2"]["close_call_repair_rule"]
FIT = {"id": "ev", "fit_splits": ["pilot"], "spec": {"family": "ev", "noise": {"kind": "contextual", "link": "logit"}},
       "params": {"noise_scale": .15, "lapse": .01, "position": .1, "label": .2}}
COEFFICIENTS = [1.1, .8, .3, -1.6, .1]


def development():
    rows = []
    for split in ("train", "validation"):
        for i in range(40):
            a = Lottery.two(".5", 40+i, 6).as_dict()
            sure = i % 2 == 0
            b = (Lottery.sure(9+i) if sure else Lottery.two(".5", 25+2*i, 8)).as_dict()
            for sign in (1, -1):
                row = {"family": "gain", "split": split, "problem_id": f"{split}-{i}", "a": a, "b": b,
                       "template": "canonical", "frame": "canonical", "a_first_sign": 1, "a_label_sign": sign,
                       "b_type": "sure" if sure else "risky"}
                raw = predicted_gap(row, FIT, GATES)
                rows.append({**row, "observed_gap": close_call.corrected_gap(row, raw, COEFFICIENTS)})
    return rows


def problems():
    result = []
    for i in range(134):
        parameters = {"a_p": "1/2", "a_hi": 52+(i//2)%35, "a_lo": 4+2*(i//70),
                      "b_p": "1/2" if i % 2 else "1", "b_hi": 30+i//2, "b_lo": 1}
        items, relations = construct("gain", parameters)
        result.append({"id": f"p{i:03d}", "ledger_id": f"l{i:03d}", "family": "gain", "params": parameters,
                       "relations": relations, "split": "unassigned" if i != 133 else "pilot", "items": items})
    # Give the development fixtures distinct option A so they do not duplicate the test design.
    for offset, problem in enumerate(result[120:]):
        problem["params"].update(a_hi=78+offset)
        problem["items"], problem["relations"] = construct("gain", problem["params"])
    return result


class CloseCall(unittest.TestCase):
    def test_planted_correction_and_safe_fallback(self):
        rows = development()
        result = close_call.calibrate(rows, FIT, GATES, RULE, risky_only=False)
        self.assertEqual(result["repair"], "R1")
        np.testing.assert_allclose(result["coefficients"], COEFFICIENTS, atol=1e-10)
        for row in rows:
            if row["split"] == "validation":
                row["observed_gap"] = predicted_gap(row, FIT, GATES)
        self.assertEqual(close_call.calibrate(rows, FIT, GATES, RULE, risky_only=False)["repair"], "R3")
        with self.assertRaisesRegex(Blocked, "outside train and validation"):
            close_call.calibrate([*rows, {"split": "test"}], FIT, GATES, RULE, risky_only=False)

    def test_no_effect_preserves_b_type_and_r3_uses_untitrated_references(self):
        formal = problems()[:120]
        split = {p["id"]: "test" for p in formal}
        calibration = close_call.calibrate(development(), FIT, GATES, RULE, risky_only=False)
        revised, counts, edges = close_call.plan_split(formal, split, FIT, GATES, RULE, calibration, 100)
        self.assertEqual((counts["added_two_gamble_problems"], edges), (0, []))
        self.assertTrue(any(r["original"] != r["primary"] for r in revised.values()))
        self.assertTrue(all(len(r["original"]["outcomes"]) == len(r["primary"]["outcomes"]) for r in revised.values()))
        fallback = {**calibration, "repair": "R3", "coefficients": None, "risky_only": True}
        revised, counts, edges = close_call.plan_split(formal, split, FIT, GATES, RULE, fallback, 100)
        self.assertEqual(counts["added_two_gamble_problems"], 60)
        self.assertTrue(all(r["reference"] == r["primary"] for r in revised.values()))
        self.assertEqual(len(edges), 60)

    def test_either_certainty_direction_adds_sixty_and_preserves_development_prompts(self):
        gates = deepcopy(GATES)
        gates["stimuli"]["splits"] = {"train": 1, "validation": 12, "test": 120}
        gates["bootstrap"]["gate_B"] = 10
        for direction in (-1, 1):
            with self.subTest(direction=direction), TemporaryDirectory() as directory:
                root = Path(directory)
                shutil.copytree(ROOT/"config", root/"config")
                shutil.copytree(ROOT/"decisions", root/"decisions")
                formal = problems()
                assignments = {p["id"]: "test" for p in formal[:120]} | {p["id"]: "validation" for p in formal[120:132]}
                assignments["p132"] = "train"
                write_json(root/"splits.json", {"assignments": assignments, "sha256": digest(assignments)})
                stimuli = load(root/"config/stimuli.yaml", StimuliConfig)
                before = [row for problem in formal for row in variants(problem, stimuli)]
                source = root/"original"
                write_json(source/"problems.json", formal)
                write_json(source/"prompts.json", before)
                write_json(source/"design_manifest.json", {"purpose": "study", "prompt_files": ["prompts.json"],
                           "files": {n: file_hash(source/n) for n in ("problems.json", "prompts.json")}})
                label_swap.build(source, root/"swapped")
                before_swapped = read_json(root/"swapped/prompts.json")
                write_json(root/"pilot/selection.json", {"selected_id": "ev"})
                write_json(root/"pilot/ev.fit.json", FIT)
                certainty = measure_certainty([{"id": str(i), "split": "pilot", "cluster_id": str(i),
                                               "sure_gap": 0, "risky_gap": direction} for i in range(8)], gates, seed=1)
                emit(root, "C2.certainty", MODEL, "PASS", "risky_only", certainty,
                     gates["behavior"]["certainty_effect"], step=2)
                config = {"stimuli": "original", "swapped_stimuli": "swapped", "scores": [], "swapped_scores": [],
                          "split_manifest": "splits.json", "cluster_manifest": "clusters.json", "model": MODEL,
                          "stimuli_config": "config/stimuli.yaml", "pilot_output": "pilot", "output": "repair",
                          "certainty_report": f"reports/gates/{MODEL}.C2.certainty.json",
                          "certainty_evidence": f"reports/{MODEL}./C2.certainty.evidence.json"}
                with patch("econ_interp.stage0.runner.observations", return_value=development()) as observed:
                    report = close_call.run(root, config, gates)
                    self.assertEqual(observed.call_args.kwargs["allowed_splits"], {"train", "validation"})
                self.assertEqual(report["counts"]["added_two_gamble_problems"], 60)
                primary = root/report["stimuli"]
                alternate = root/report["swapped_stimuli"]
                label_swap.verify_supplement(primary, alternate)
                eligible = lambda rows: [canonical(r) for r in rows if assignments.get(r["problem_id"]) != "test"
                                         and not r.get("pair_only")]
                self.assertEqual(eligible(read_json(primary/"prompts.json")), eligible(before))
                self.assertEqual(eligible(read_json(alternate/"prompts.json")), eligible(before_swapped))
                added = [design_row(r, 1) for r in gain_rows(primary, assignments) if r.get("pair_only")]
                self.assertEqual({(r["split"], r["b_type"], r["analysis"]) for r in added}, {("validation", "risky", "primary")})
                sure = {p["id"] for p in formal[120:132] if len(p["items"][0]["options"][1]["outcomes"]) == 1}
                self.assertLessEqual(sure, {r["problem_id"] for r in added})
                self.assertEqual(report["validation_counts"]["added_two_gamble_problems"], 6)
                menus = [(canonical(r["a"]), canonical(r["b"])) for r in
                         {(d["problem_id"], d["item_index"]): d for d in map(lambda x: design_row(x, 1), gain_rows(primary, assignments))
                          if d["analysis"] == "primary"}.values()]
                self.assertEqual(len(menus), len(set(menus)))
                self.assertEqual(sum(bool(r.get("pair_only")) for r in read_json(alternate/"prompts.json")), len(added))
                rows = [design_row(r, 1) for r in gain_rows(primary, assignments)
                        if r["analysis"] == "primary" and r["split"] == "test"]
                self.assertEqual({r["b_type"] for r in rows}, {"risky"})
                with self.assertRaisesRegex(Blocked, "Formal primary test count does not match"):
                    check_primary_recipient_supply(root, config, gates,
                                                   [r for r in rows if r["problem_id"] < "p060"], report)
                supply_path = root/config["output"]/"primary-recipient-supply.json"
                for expected in (74.27, 85., 113.34):
                    saved = {**report, "counts": {**report["counts"], "expected_close": expected}}
                    output = StringIO()
                    with redirect_stdout(output):
                        check_primary_recipient_supply(root, config, gates, rows, saved)
                    supply = read_json(supply_path)
                    self.assertEqual(supply["status"], "PAIR_ASSEMBLY_ALLOWED")
                    self.assertEqual(supply["expected_close"], expected)
                    self.assertEqual(supply["planning_reference"], 85)
                    self.assertAlmostEqual(supply["shortfall"], max(0, 85 - expected))
                    if expected < 85:
                        self.assertIn("74.27", supply["warning"])
                        self.assertIn("WARNING:", output.getvalue())
                    else:
                        self.assertIsNone(supply["warning"])
                        self.assertEqual(output.getvalue(), "")
                saved["counts"]["expected_close"] = 121.
                with self.assertRaisesRegex(Blocked, "Expected close-call count is invalid"):
                    check_primary_recipient_supply(root, config, gates, rows, saved)

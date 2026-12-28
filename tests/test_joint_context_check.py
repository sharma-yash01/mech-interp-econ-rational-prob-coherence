# Wiring: Exercises scripts/check_joint_context.py on a small budget schedule and checks its saved record.
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

import check_joint_context as check
from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.io import file_hash, read_json
from econ_interp.shared.response_protocol import GRID_PROTOCOL, prompt_variants
from test_stage0_v25_grid import TranscriptTokenizer, source

POLICY = yaml.safe_load((ROOT/check.POLICY).read_text())
RECORD = ROOT/"reports/validation/2026-12-25-d15-joint-context.json"


def prompts(count=10):
    rows = [{**source("afriat"), "id": f"budget-{i}", "item_index": i, "problem_id": f"p{i}"} for i in range(count)]
    return [v for row in rows for v in prompt_variants(row, GRID_PROTOCOL)]


class ContextCheck(unittest.TestCase):
    def test_blocks_reset_and_the_last_turn_is_longest(self):
        items = prompts()
        schedule = check.build_schedule(items, POLICY)
        lengths = {len(s["prompt_ids"]) for s in schedule["sequences"]}
        self.assertEqual(lengths, {8, 2})
        self.assertEqual(sum(len(s["prompt_ids"]) for s in schedule["sequences"]), 2*len(items))
        config = load(ROOT/"config/models/qwen2.5-7b-instruct.yaml", ModelConfig)
        by_id = {p["id"]: p for p in items}
        rows = [by_id[i] for i in max(schedule["sequences"], key=lambda s: len(s["prompt_ids"]))["prompt_ids"]]
        tokens = [check.longest_prefix(TranscriptTokenizer(), config, rows[:n], ["A"]*n) for n in range(1, 9)]
        self.assertEqual(tokens, sorted(set(tokens)))

    def test_modal_letters_use_the_displayed_order_and_need_every_prompt(self):
        items = prompts(1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"profile.jsonl.gz"
            def export(rows):
                with gzip.open(path, "wt") as stream:
                    stream.writelines(json.dumps({"id": r["id"], "option_ids": r["option_ids"],
                                                  "probabilities": [0.]*20+[1.]})+"\n" for r in rows)
            export(items)
            letters = check.measured_letters(path, items)
            for row in items:
                self.assertEqual(letters[row["id"]], "U" if row["order"] == "forward" else "A")
            export(items[1:])
            with self.assertRaisesRegex(ValueError, "covers 3 of 4"):
                check.measured_letters(path, items)

    def test_saved_record_covers_the_original_behavior_roster_and_current_inputs(self):
        record, spec = read_json(RECORD), yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        self.assertEqual(spec["joint"]["profile"]["tokenizer_validation"], str(RECORD.relative_to(ROOT)))
        roster = yaml.safe_load((ROOT/spec["coverage"]["original_behavior_roster_source"]).read_text())
        self.assertEqual((record["status"], set(record["models"])), ("PASS", {m["id"] for m in roster["models"]}))
        self.assertFalse(record["scientific_gate_evidence"])
        self.assertEqual(record["policy_sha256"], file_hash(ROOT/check.POLICY))
        for name, result in record["models"].items():
            self.assertLessEqual(result["maximum_tokens"], POLICY["maximum_context_tokens"], name)
            self.assertEqual(result["model_config_sha256"], file_hash(ROOT/f"config/models/{name}.yaml"))


if __name__ == "__main__":
    unittest.main()

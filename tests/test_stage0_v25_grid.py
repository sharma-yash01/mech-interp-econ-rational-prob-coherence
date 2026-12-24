"""Offline regression fixtures for the Stage 0 letter menus."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import yaml

from econ_interp.shared import response_protocol as protocol
from econ_interp.shared.collection import execute, selected_response
from econ_interp.shared.config import Template, load, ModelConfig
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, file_hash, read_json, read_parquet, write_json
from econ_interp.shared.profile_grid import grid
from econ_interp.shared.templates import render
from econ_interp.shared.readout.choice import summarize
from econ_interp.shared.readout.teacher_forced import score
from support import ByteTokenizer, TinyModel
from test_response_protocol import fixture as collection_fixture


V2 = "empty_assistant_grid_letters_v2"
CONFIG = SimpleNamespace(chat_template="instruct", leading_space=False, revision="fixture",
                         tokenizer_revision="fixture")
ROOT = Path(__file__).resolve().parents[1]


class TranscriptTokenizer(ByteTokenizer):
    def apply_chat_template(self, messages, *, add_generation_prompt=False, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")


def item(kind):
    return {
        "afriat": {"kind": kind, "role": "Allocate for yourself.", "dataset_id": "budget-fixture",
                   "rounded": ["1.73", "0.84"], "state_probabilities": ["1/2", "1/2"]},
        "seu": {"kind": kind, "role": "Allocate for yourself.", "dataset_id": "seu-fixture",
                "rounded": ["1.42", "0.57", "2.10"], "state_probabilities": ["1/2", "1/4", "1/4"]},
        "belief": {"kind": kind, "role": "Give a probability.", "batch_id": "belief-fixture",
                   "context": "One fixture draw.", "atoms": ["red", "blue"], "members": [0], "event_id": "red"},
        "ce": {"kind": kind, "lottery": {"outcomes": [["1/2", "20"], ["1/2", "80"]]}},
    }[kind]


def source(kind, wording=0):
    formal = item(kind)
    if kind in {"belief", "ce"}:
        form = render(formal, Template(id="fixture", prefix="", instruction="", few_shot=""),
                      "canonical", "forward")
    else:
        form = {"body": "Budget fixture.\nAnswer:", "labels": [], "spans": {}, "few_shot": "",
                "candidates": grid(kind), "wording_id": wording}
    return {**form, "id": f"{kind}-{wording}", "formal": formal, "split": "profile", "analysis": "primary",
            "family": kind, "order": "forward", "template": "fixture", "frame": "canonical",
            "problem_id": kind, "matched_set_id": kind, "ledger_id": kind, "item_index": 0}


class GridProtocol(unittest.TestCase):
    def test_afriat_arms_and_belief_orders_use_stable_amount_ids(self):
        from econ_interp.shared.response_protocol import prompt_variants
        for kind, expected_arms in [("afriat", {"N", "P"}), ("belief", {None})]:
            variants = prompt_variants(source(kind), V2)
            self.assertEqual({v.get("payout_arm") for v in variants}, expected_arms)
            self.assertEqual(len({v["id"] for v in variants}), 2 * len(expected_arms))
            for row in variants:
                self.assertEqual(row["labels"], list("ABCDEFGHIJKLMNOPQRSTU"))
                self.assertEqual(row["option_ids"], grid(kind))
                order = grid(kind) if row["order"] == "forward" else grid(kind)[::-1]
                self.assertEqual(row["label_options"], order)
                self.assertEqual(selected_response({"option_ids": row["option_ids"], "probabilities": [1/21]*21}, row)["answer"], "0")
            if kind == "afriat":
                n, p = [next(r for r in variants if r["payout_arm"] == arm and r["order"] == "forward")
                        for arm in ("N", "P")]
                self.assertIn("X 5, Y 95", n["body"])
                self.assertNotIn("8.65", n["body"])
                self.assertIn("8.65", p["body"])
                self.assertIn("79.8", p["body"])

    def test_single_feasible_label_retains_the_vocabulary_denominator(self):
        value = summarize(torch.zeros(8), [1], menu=True)
        self.assertEqual(value["conditional_probabilities"], [1.0])
        self.assertAlmostEqual(value["valid_label_mass"], 0.125)
        with self.assertRaises(ValueError):
            summarize(torch.zeros(8), [1])

    def test_all_splits_both_orders_and_joint_restart(self):
        from econ_interp.shared.joint import collect_sequences, validate_schedule
        from econ_interp.shared.readout.grid import score_batch
        from econ_interp.shared.response_protocol import prompt_variants

        class Programmed(TinyModel):
            def forward(self, input_ids, attention_mask=None, use_cache=False):
                logits = torch.zeros(*input_ids.shape, 256)
                logits[:, :, ord("A")] = 2.0
                logits[:, :, ord("B")] = 1.0
                return SimpleNamespace(logits=logits)

        tok = TranscriptTokenizer()
        model = Programmed()
        for record in prompt_variants(source("seu"), V2):
            schedule = validate_schedule({"schema_version": 1, "independent_baseline": "fixture",
                "maximum_turns": 1, "maximum_context_tokens": 8192, "analysis_grouping": "fixture",
                "sequences": [{"id": "fixture", "prompt_ids": [record["id"]]}]}, [record])
            with tempfile.TemporaryDirectory() as d:
                store = RecordStore(Path(d), {"fixture": True})
                calls = []

                def evaluate(row, encoding, menus, key, existing):
                    if existing is not None:
                        return None
                    calls.append(key)
                    return score_batch(model, [row], [encoding], [menus], 0, "cpu", 8)[0], []

                run = SimpleNamespace(purpose="exploratory")
                before = collect_sequences([record], schedule, tok, CONFIG, run, store, evaluate)[0]
                self.assertEqual(before, collect_sequences([record], schedule, tok, CONFIG, run, store, evaluate)[0])
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(before["next_history"]), 4)
                self.assertEqual(before["readout"]["option_ids"], grid("seu"))
                self.assertAlmostEqual(sum(before["readout"]["probabilities"]), 1.)
                self.assertEqual(len(before["readout"]["steps"]), 12)
                self.assertEqual(sorted(len(s["labels"]) for s in before["readout"]["steps"]), list(range(1, 12)) + [11])
                self.assertTrue(all(0 < s["valid_label_mass"] < 1 for s in before["readout"]["steps"]))
                for step in before["readout"]["steps"][1:]:
                    first = before["readout"]["steps"][0]
                    for option, conditional in zip(step["label_options"], step["conditional_probabilities"]):
                        observed = before["readout"]["probabilities"][grid("seu").index(option)]
                        self.assertAlmostEqual(observed, conditional * first["conditional_probabilities"][first["labels"].index(step["first_label"])])
                short = schedule.model_copy(update={"maximum_context_tokens": 20})
                with self.assertRaisesRegex(Blocked, "context bound"):
                    collect_sequences([record], short, tok, CONFIG, run, store, evaluate)
                self.assertEqual(len(calls), 1)

    def test_ce_scores_agree_in_fp32_and_bf16_modal_choices_on_100_mixed_menus(self):
        from econ_interp.shared.readout.grid import prepare, score_batch
        from econ_interp.shared.response_protocol import prompt_variants

        tok = TranscriptTokenizer()
        ce, = prompt_variants(source("ce"), V2)
        ce_encoding, ce_menu = prepare(tok, ce, CONFIG)
        model = TinyModel()
        old = score(model, ce_menu, 21, 0, "cpu")
        new, = score_batch(model, [ce], [ce_encoding], [ce_menu], 0, "cpu", 8)
        torch.testing.assert_close(torch.tensor(old["probabilities"]), torch.tensor(new["probabilities"]))
        records = [ce] * 20 + prompt_variants(source("belief"), V2) * 20 + prompt_variants(source("afriat"), V2) * 10
        prepared = [prepare(tok, r, CONFIG) for r in records]
        enc, menus = map(list, zip(*prepared))
        fp32 = score_batch(model, records, enc, menus, 0, "cpu", 8)
        bf16 = score_batch(model.to(torch.bfloat16), records, enc, menus, 0, "cpu", 8)
        self.assertEqual(len(bf16), 100)
        self.assertEqual([selected_response(x, r)["answer"] for x, r in zip(fp32, records)],
                         [selected_response(x, r)["answer"] for x, r in zip(bf16, records)])

    def test_real_per_model_collector_reuses_fixture_and_blocks_unsigned_study(self):
        from econ_interp.shared.collection import inputs
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, model, _ = collection_fixture(root)
            run = run.model_copy(update={"phase": "profile-inference", "response_protocol": V2})
            directory = root / run.stimuli_path
            rows = [{**source(k), "split": "fixture"} for k in ("afriat", "seu", "belief", "ce")]
            write_json(directory / "profile.json", rows)
            write_json(directory / "design_manifest.json", {"purpose": "fixture",
                "prompt_files": ["profile.json"], "files": {"profile.json": file_hash(directory/"profile.json")}})
            with patch("econ_interp.shared.collection.inspect_runtime", return_value={"fixture": "cpu"}), \
                 patch("econ_interp.shared.collection.load_tokenizer", return_value=TranscriptTokenizer()), \
                 patch("econ_interp.shared.collection.load_model", return_value=(model, TranscriptTokenizer())):
                self.assertEqual(execute(root, run, preflight=True)["capture"], "off")
                result = execute(root, run)
                self.assertEqual(result["prompt_count"], 9)
                self.assertEqual(execute(root, run)["reused_prompts"], 9)
                output = list(read_parquet(root/run.output_path/"scores_exploratory.parquet"))
                self.assertTrue(all(r["prompt"]["response_protocol"] == V2 for r in output))
                self.assertTrue(result["response_format_summary"]["valid_mass_by_template"])
            with self.assertRaises(Blocked):
                inputs(root, run.model_copy(update={"purpose": "study"}))

    def test_study_executes_with_tracking_files_absent_or_failed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            run, model, _ = collection_fixture(root)
            run = run.model_copy(update={"phase": "profile-inference", "purpose": "study",
                                         "response_protocol": V2, "precision": "bfloat16"})
            directory = root/run.stimuli_path
            row = {**source("afriat"), "split": "profile", "analysis": "primary"}
            write_json(directory/"profile.json", [row])
            write_json(directory/"design_manifest.json", {"purpose": "study",
                "prompt_files": ["profile.json"],
                "files": {"profile.json": file_hash(directory/"profile.json"),
                          "construction_acceptance.json": "optional"}})
            (root/run.dependency_lock_path).unlink()
            with patch("econ_interp.shared.collection.inspect_runtime", return_value={"fixture": "cpu"}), \
                 patch("econ_interp.shared.collection.load_tokenizer", return_value=TranscriptTokenizer()), \
                 patch("econ_interp.shared.collection.load_model", return_value=(model, TranscriptTokenizer())):
                self.assertEqual(execute(root, run)["prompt_count"], 4)
                write_json(directory/"construction_acceptance.json", {"status": "FAIL"})
                write_json(root/"decisions/NOGO-profile.power.yaml", {"decision": "STOP"})
                write_json(root/"reports/readiness/local-software.json", {"status": "FAIL"})
                self.assertEqual(execute(root, run)["reused_prompts"], 4)

    def test_cached_roster_tokenizers_validate_all_grid_prefixes(self):
        from econ_interp.shared.models.adapters import load_tokenizer
        from econ_interp.shared.readout.grid import prepare
        from econ_interp.shared.response_protocol import prompt_variants

        from huggingface_hub import try_to_load_from_cache
        roster = yaml.safe_load((ROOT/"config/experiment/full-sweep.yaml").read_text())
        history = [{"role": "user", "content": "Choose A or B."}, {"role": "assistant", "content": "A"}]
        for member in roster["models"]:
            with self.subTest(model=member["id"]):
                cfg = load(ROOT/member["model_config_path"], ModelConfig)
                if not isinstance(try_to_load_from_cache(cfg.hf_id, "tokenizer_config.json", revision=cfg.tokenizer_revision), str):
                    self.skipTest(f"Pinned tokenizer unavailable for {member['id']}")
                tok = load_tokenizer(cfg)
                for kind in ("afriat", "seu", "belief", "ce"):
                    for row in prompt_variants(source(kind), V2):
                        for prefix in (None, history):
                            prepare(tok, row, cfg, history=prefix)

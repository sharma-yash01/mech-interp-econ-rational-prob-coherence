"""Label counterbalancing: supplement construction, joins, fits and pair matching."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np
import yaml
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.lotteries import Lottery as L
from econ_interp.shared.response_protocol import GRID_PROTOCOL, prompt_variants
from econ_interp.stage0 import runner
from econ_interp.stage0.behavior import feature_mixture
from econ_interp.stage0.behavior.data import binary, require_crossed
from econ_interp.stage0.behavior.fit import fit
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.stimuli.label_swap import build, swap_labels, verify_supplement
from econ_interp.stage0.stimuli.pairs import select

ROOT = Path(__file__).resolve().parents[1]
STIMULI = ROOT/"artifacts/stimuli"
GATES = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
SPECS = {s["id"]: s for s in read_json(ROOT/"config/analysis/behavior-fit-specs.json")}


def option_text(row):
    return {role: row["body"][s["line"][0]:s["line"][1]].split(":", 1)[1] for role, s in row["spans"].items()}


def formal_rows():
    """Choice prompts from pilot gain problems, two frames and both orders."""
    from econ_interp.shared.templates import render
    from types import SimpleNamespace
    template = SimpleNamespace(prefix="Choose one.", instruction="Answer with only the {label_kind} {labels}.", few_shot="")
    result = []
    for i, (p, high, sure) in enumerate((p, h, s) for p in ("1/4", "1/2", "3/4") for h in (40, 90, 200) for s in (15, 30, 60)):
        item = {"kind": "choice", "options": [L.two(p, high, 0).as_dict(), L.sure(sure).as_dict()]}
        for frame in ("canonical", "labels"):
            for order in ("forward", "reverse"):
                meta = {"problem_id": f"p{i}", "matched_set_id": f"p{i}", "family": "gain", "split": "pilot", "item_index": 0,
                        "template": "canonical", "frame": frame, "order": order, "analysis": "primary",
                        "ledger_id": "l", "formal": item, **render(item, template, frame, order)}
                result.append({"id": digest(meta), **meta})
    return result


def observed(rows, spec, params):
    """Behavioral rows from a synthetic agent with known parameters."""
    raw = [{**r, "readout": {"conditional_probabilities": [.5, .5], "label_logits": [0., 0.], "valid_label_mass": 1.}} for r in rows]
    out = binary(raw, {r["problem_id"]: r["problem_id"] for r in rows}, {})
    for r in out:
        r["observed_probability"] = probability(r, spec, params, GATES)
    return out


class LabelSwap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = formal_rows()
        cls.both = cls.rows+[swap_labels(r) for r in cls.rows]

    def test_swap_changes_labels_only(self):
        for old in self.rows:
            before = deepcopy(old)
            new = swap_labels(old)
            self.assertEqual(old, before)
            self.assertNotEqual(old["id"], new["id"])
            self.assertEqual(new["labels"], old["labels"][::-1])
            self.assertEqual(option_text(old), option_text(new))
            self.assertEqual(sum(a != b for a, b in zip(old["body"], new["body"])), 2)
            for key in ("spans", "listing_order", "label_roles", "formal", "problem_id"):
                self.assertEqual(old[key], new[key])
            self.assertEqual(new["unswapped_prompt_id"], old["id"])
            self.assertEqual(len(prompt_variants(new, GRID_PROTOCOL)), 1)
            with self.assertRaises(ValueError):
                swap_labels(new)
        three = {**self.rows[0], "labels": ["A", "B", "C"]}
        with self.assertRaises(ValueError):
            swap_labels(three)

    def test_four_versions_required(self):
        spec, params = SPECS["crra-contextual"], {"alpha": .6, "noise_scale": .3, "position": 0., "label": 0., "lapse": .01}
        rows = observed(self.both, spec, params)
        self.assertEqual(len(require_crossed(rows)), len(self.both))
        with self.assertRaises(Blocked):
            require_crossed(rows[:-1])
        with self.assertRaises(Blocked):
            require_crossed(observed(self.rows, spec, params))
        with self.assertRaises(ValueError):
            fit(observed(self.rows, spec, params), spec, GATES, allowed_splits={"pilot"})

    def test_letter_bias_is_recovered_without_biasing_utility(self):
        # The labels frame repeats the same behavioral inputs, so one frame suffices.
        both = [r for r in self.both if r["frame"] == "canonical"]
        for name, extra in (("crra-contextual", {"noise_scale": .3}), ("crra-random_parameter", {"parameter_scale": .1})):
            spec = {**SPECS[name], "initial_points": SPECS[name]["initial_points"][:1]}
            for label in (-1.2, 0.):
                truth = {"alpha": .6, "position": .4, "label": label, "lapse": .02, **extra}
                result = fit(observed(both, spec, truth), spec, GATES, allowed_splits={"pilot"})["params"]
                self.assertAlmostEqual(result["label"], label, delta=.05, msg=name)
                self.assertAlmostEqual(result["position"], .4, delta=.05, msg=name)
                self.assertAlmostEqual(result["alpha"], .6, delta=.03, msg=name)

    def test_mixture_recovers_label_term(self):
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["mixture"]
        policy = {**policy, "restarts": 2}
        base = observed(self.both, SPECS["crra-contextual"], {"alpha": .6, "noise_scale": .4, "position": .3, "label": 0., "lapse": .01})
        # Known truth inside the fitted model class, so recovery is well defined.
        agent = feature_mixture.fit(base, components=2, seed=3, specification=policy)
        for label in (-1., 0.):
            truth = {**agent, "position": .3, "label": label, "lapse": .02}
            rows = [{**r, "observed_probability": feature_mixture.predict(r, truth)} for r in base]
            fitted = feature_mixture.fit(rows, components=2, seed=3, specification=policy)
            self.assertAlmostEqual(fitted["label"], label, delta=.05)
            self.assertAlmostEqual(fitted["position"], .3, delta=.05)
        with self.assertRaises(ValueError):
            feature_mixture.fit([r for r in rows if r["a_label_sign"] == 1], components=2, seed=3, specification=policy)

    def test_pairs_match_and_balance_labels(self):
        params = {"alpha": .5, "noise_scale": 2., "position": 0., "label": .1, "lapse": .001}
        fitted = {"fit_splits": ["pilot"], "spec": SPECS["crra-contextual"], "params": params}
        def row(i, a, label):
            return {"id": f"{i}{label}", "problem_id": str(i), "split": "test", "template": "canonical", "frame": "canonical",
                    "a": a.as_dict(), "b": L.sure(25).as_dict(), "a_first_sign": 1, "a_label_sign": label, "option_a_token_length": 10}
        recipients = [row(i, L.two("1/2", 100, 0), s) for i in range(6) for s in (1, -1)]
        donors = [row(f"d{i}", L.two("3/4", 100, 0), s) for i in range(2) for s in (1, -1)]
        chosen = select(recipients, donors, fitted, GATES, cell=1, count=10, seed=4, iso_tolerance=.01)
        self.assertEqual(chosen["status"], "CONSTRUCTED")
        labels = [p["recipient"]["a_label_sign"] for p in chosen["pairs"]]
        self.assertEqual((labels.count(1), labels.count(-1)), (5, 5))
        self.assertGreater(chosen["rejections"]["split_presentation_position_or_label_mismatch"], 0)
        one = select([r for r in recipients if r["a_label_sign"] == 1], donors, fitted, GATES, cell=1, count=10, seed=4, iso_tolerance=.01)
        self.assertEqual(one["status"], "INSUFFICIENT")

    def test_fit_loader_requires_the_matching_supplement(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            write_json(root/"o/prompts.json", self.rows)
            write_json(root/"o/design_manifest.json", {"purpose": "study", "files": {"prompts.json": file_hash(root/"o/prompts.json")},
                                                       "prompt_files": ["prompts.json"]})
            build(root/"o", root/"s")
            verify_supplement(root/"o", root/"s")
            manifest = read_json(root/"s/design_manifest.json")
            rows = read_json(root/"s/prompts.json")
            write_json(root/"s/prompts.json", rows[:-1])
            manifest["files"]["prompts.json"] = file_hash(root/"s/prompts.json")
            write_json(root/"s/design_manifest.json", manifest)
            with self.assertRaises(Blocked):
                verify_supplement(root/"o", root/"s")
            write_json(root/"s/prompts.json", rows)
            manifest["files"]["prompts.json"] = file_hash(root/"s/prompts.json")
            write_json(root/"s/design_manifest.json", manifest)
            with self.assertRaises(Blocked):
                build(root/"o", root/"s")
            with self.assertRaises(Blocked):
                verify_supplement(root/"o", root/"o")
            write_json(root/"clusters.json", {r["problem_id"]: r["problem_id"] for r in self.rows})
            for name in ("so", "ss"):
                write_json(root/name/"complete.json", {"model": {"name": "m"}})
            def joined(stimuli, scores, split=None, *, allowed_splits=None):
                return [{**r, "model_revision": "v", "readout": {"conditional_probabilities": [.5, .5], "label_logits": [0., 0.],
                         "valid_label_mass": .99}} for r in read_json(Path(stimuli)/"prompts.json")]
            config = {"stimuli": "o", "scores": ["so"], "swapped_stimuli": "s", "swapped_scores": ["ss"],
                      "split_manifest": None, "cluster_manifest": "clusters.json", "model": "m"}
            with mock.patch("econ_interp.stage0.behavior.data.join", joined):
                self.assertEqual(len(runner.observations(root, config)), 2*len(self.rows))
                with self.assertRaises(Blocked):
                    runner.observations(root, {**config, "swapped_scores": []})
                mass = {"stimuli": "s", "scores": ["ss"], "split_manifest": None, "output": "mass.json", "model": "m", "aggregation": "mean"}
                self.assertEqual(runner.valid_mass(root, mass, GATES)["decision"], "PASS")
                self.assertFalse((root/"reports").exists())

    @unittest.skipUnless((STIMULI/"prompts.json").exists(), "study stimuli not present")
    def test_study_supplement_is_complete_and_reproducible(self):
        with tempfile.TemporaryDirectory() as d:
            result = build(STIMULI, Path(d)/"s")
            swapped = read_json(Path(d)/"s/prompts.json")
            self.assertEqual(file_hash(Path(d)/"s/design_manifest.json"),
                             "e545b9d7a924dab33f13b38c817873d7bb911e4d68c7bb590852c1810b28ddb5")
        original = {r["id"]: r for r in read_json(STIMULI/"prompts.json") if r["formal"]["kind"] == "choice"}
        self.assertEqual({r["unswapped_prompt_id"] for r in swapped}, set(original))
        self.assertFalse({r["id"] for r in swapped} & set(original))
        for r in swapped:
            self.assertEqual(option_text(r), option_text(original[r["unswapped_prompt_id"]]))
        self.assertEqual(sum(r["split"] == "pilot" for r in swapped), 7200)
        self.assertEqual(result["prompts"], 38400)

    def test_exploratory_summary_separates_letter_from_preference(self):
        spec = importlib.util.spec_from_file_location("exploratory_label_swap", ROOT/"scripts/exploratory_label_swap.py")
        module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
        def export(r):
            a = r["label_roles"].index("a")
            gap = .5-2.*(1 if r["labels"][a] == min(r["labels"]) else -1)+.25*(1 if r["listing_order"][0] == "a" else -1)
            logits = [0., 0.]; logits[a] = gap
            return {**r, "kind": "choice", "label_logits": logits}
        s = module.summarize([export(r) for r in self.both])
        self.assertAlmostEqual(s["letter_effect"], -2.); self.assertAlmostEqual(s["order_effect"], .25)
        self.assertEqual((s["a_chosen"], s["letter_flips"], s["close_all_four"]), (1., 1., 27))
        self.assertNotIn("a_chosen", module.summarize([export(r) for r in self.rows]))


if __name__ == "__main__":
    unittest.main()

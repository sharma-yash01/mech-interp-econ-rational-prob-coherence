from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.stimuli import fixed_chance
from econ_mechanistic.stage1.screen import fixed_chance_effects


ROOT = Path(__file__).resolve().parents[1]
GATES = parse_data((ROOT/"config/gates.yaml").read_bytes())
SETTINGS = {"counts": dict.fromkeys(fixed_chance.SPLITS, 4), "seed": 12, "candidates_per_direction": 2}
FIT = {"fit_splits": ["pilot"], "spec": {"family": "ev", "noise": {"kind": "contextual", "link": "logit"}},
       "params": {"position": 0., "label": 0., "noise_scale": .6, "lapse": .02}}


class FixedChance(TestCase):
    def setUp(self):
        self.recipients = [
            {"id": f"{split}-{label}-{i}", "problem_id": f"{split}-{i}", "split": split,
             "template": "canonical", "frame": "canonical", "a_first_sign": 1, "a_label_sign": label,
             "analysis": "primary", "b_type": "risky", "corrected_gap": .05, "option_a_token_length": 8,
             "a": Lottery.two(".4", 31+i, 13).as_dict(), "b": Lottery.two(".5", 28+i, 12).as_dict()}
            for split in fixed_chance.SPLITS for label in (-1, 1) for i in range(4)]

    def inventory(self):
        return fixed_chance.construct(self.recipients, FIT, GATES, SETTINGS, length_for=lambda *_: 8, risky_only=True)

    def test_only_the_minimum_payoff_moves_and_agents_disagree(self):
        for rows, counts in self.inventory().values():
            self.assertEqual(len(rows), 4)
            self.assertEqual([counts[direction]["selected"] for direction in fixed_chance.DIRECTIONS], [2, 2])
            self.assertEqual(sum(row["recipient"]["a_label_sign"] for row in rows), 0)
            for pair in rows:
                a, donor = pair["recipient"]["a"], pair["donor_a"]
                self.assertEqual(pair["analysis"], "exploratory")
                self.assertEqual(fixed_chance.movement(a, donor), pair["direction"])
                self.assertEqual(value(a, "max_payoff", {}), value(donor, "max_payoff", {}))
                self.assertEqual(value(a, "chance_of_winning", {}), value(donor, "chance_of_winning", {}))
                self.assertNotEqual(value(a, "ev", {}), value(donor, "ev", {}))
                self.assertNotEqual(pair["predicted_change"], 0.)

    def test_rejects_scored_input_and_keeps_registered_token_limit(self):
        rows = dict(self.recipients[0], observed_gap=.2)
        with self.assertRaisesRegex(Blocked, "formal stimuli only"):
            fixed_chance.construct([rows], FIT, GATES, SETTINGS, length_for=lambda *_: 8, risky_only=True)
        result = fixed_chance.construct(self.recipients, FIT, GATES, SETTINGS, length_for=lambda *_: 10, risky_only=True)
        self.assertTrue(all(not rows for rows, _ in result.values()))

    def test_freeze_files_and_step4_never_parse_the_test_inventory(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixed_chance.write_inventories(root/"inputs", "fixture", self.inventory(), SETTINGS)
            manifest = fixed_chance.manifest_path("inputs/inputs.json")
            names = fixed_chance.freeze_bindings(root, manifest, "fixture", SETTINGS)
            write_json(root/"config/gates.yaml", {})
            names.append("config/gates.yaml")
            write_json(root/"prereg/frozen.json", {"files": {name: file_hash(root/name) for name in names}})
            self.assertEqual(len(fixed_chance.read_pairs(root, "fixture", manifest, step=4, split="train")), 4)
            with patch.object(fixed_chance, "read_json", side_effect=AssertionError("opened protected inventory")):
                with self.assertRaisesRegex(Blocked, "test-only at Step 8"):
                    fixed_chance.read_pairs(root, "fixture", manifest, step=4, split="test")
                with self.assertRaisesRegex(Blocked, "HUMAN-4"):
                    fixed_chance.read_pairs(root, "fixture", manifest, step=8, split="test")
            write_json(root/manifest.parent/"test.json", [])
            with self.assertRaisesRegex(Blocked, "complete, verified D69 test inventory"):
                fixed_chance.freeze_bindings(root, manifest, "fixture", SETTINGS)

    def test_exploratory_effects_are_reported_by_direction_at_each_site(self):
        pairs = self.inventory()["train"][0]
        for i, pair in enumerate(pairs):
            option = pair["recipient"]["a"]
            row = {"split": "fixture", "answer_position": 2, "sites": {"a": {"final": 1, "span": [0, 1]}}}
            pair.update(cluster_id=str(i), b_type="risky", a_first_sign=1, recipient={**row, "gap": value(option, "ev", {})},
                        donor={**row, "gap": value(pair["donor_a"], "ev", {})})
        kernel = SimpleNamespace(fixture=True, check=lambda _: None, baseline=lambda row: row,
                                 capture_sites=lambda row, sites: {site: row["gap"] for site in sites},
                                 patch=lambda recipient, donor, site, source: {"gap": source, "valid_mass": .99})
        reference = {"supplementary_cells": [], "measurements": [], "order": 1}
        result = fixed_chance_effects(kernel, pairs, reference, layers=["layer.0", "layer.1"], repetitions=20, seed=2)
        self.assertEqual(len(result["sites"]), 12)
        self.assertEqual(len(result["measurements"]), 24)
        self.assertTrue(all(row["signed_patch_effect"] == row["signed_input_swap_effect"]
                            for row in result["measurements"]))
        for site in result["sites"]:
            self.assertEqual(site["analysis"], "exploratory")
            self.assertEqual(site["fixed_chance"]["patch_minus_input_swap"]["mean"], 0.)
            self.assertEqual(site["fixed_chance"]["patch"]["mean"] > 0., site["direction"] == "raise")

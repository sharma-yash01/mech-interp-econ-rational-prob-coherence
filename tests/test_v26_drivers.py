"""Synthetic v2.6 driver acceptance. No deployed checkpoints or study outcomes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash
from econ_mechanistic.shared import fixture_drivers as drivers, fixture_followup as followup


ROOT = Path(__file__).resolve().parents[1]


def row(i, suffix=""):
    return {"id": f"{i}-{suffix}", "split": "fixture", "input_ids": [3, 7, 9+i, 31],
            "label_ids": [32, 33], "answer_position": 3,
            "cluster_id": f"{i}-{suffix}", "sites": {"a": {"final": 2, "span": [1, 2], "numbers": [1]}}}


def pairs():
    return [{"id": f"pair-{i}", "recipient": row(i), "donor": row(i+5), "cluster_id": str(i), "b_type": "sure"}
            for i in range(1, 7)]


def config():
    return {"purpose": "fixture", "seed": 42, "fixture_bootstrap_repetitions": 10,
            "model": {"vocab_size": 64, "hidden_size": 8, "intermediate_size": 16,
                      "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1},
            "site": {"module": "model.layers.0", "role": "a_final"}}


class FixtureDrivers(unittest.TestCase):
    def test_localization_routing_and_durable_confirmation(self):
        with TemporaryDirectory() as directory:
            settings = {**config(), "pairs": pairs(), "candidate_layer": 0, "rows": [row(3)]}
            settings["frozen_fixture"] = {"site": settings["site"], "pairs_sha256": digest(settings["pairs"]),
                                          "run_id": "fixture-driver-check"}
            state = drivers.Fixture(settings, Path(directory), ROOT)
            localized = drivers.localize(state)
            self.assertEqual(len(localized["measurements"]), 36)
            self.assertEqual(len(localized["sites"]), 6)
            routed = drivers.route(state)
            self.assertEqual(routed["attention_modules"], ["model.layers.1.self_attn"])
            confirmed = drivers.measure_once(state)
            self.assertEqual(drivers.measure_once(state), confirmed)

    def test_confirmation_replays_a_frozen_winner_and_nulls(self):
        import torch
        from pyvene import LowRankRotatedSpaceIntervention

        with TemporaryDirectory() as directory:
            output = Path(directory)
            settings = {**config(), "pairs": pairs(),
                        "site": {"module": "model.layers.1", "role": "answer_position"}}
            rotations = []
            with torch.random.fork_rng():
                for index in range(2):
                    torch.manual_seed(index)
                    instrument = LowRankRotatedSpaceIntervention(embed_dim=8, low_rank_dimension=1)
                    path = output/f"rotation-{index}.pt"
                    torch.save(instrument.state_dict(), path)
                    rotations.append({"file": path.name, "sha256": file_hash(path), "rank": 1})
            settings["frozen_fixture"] = {"site": settings["site"], "pairs_sha256": digest(settings["pairs"]),
                                          "run_id": "fixture-winner", "winner": rotations[0],
                                          "permuted_rotations": rotations[1:]}
            state = drivers.Fixture(settings, output, ROOT)
            confirmation = drivers.measure_once(state)
            self.assertEqual(confirmation["fixture_full_site_floor"], "PASS")
            self.assertEqual(len(confirmation["fixture_confirmation"]["winner"]), len(settings["pairs"]))
            self.assertEqual(drivers.measure_once(state), confirmation)

            # A changed null rotation is refused before any winner unit is claimed.
            changed = LowRankRotatedSpaceIntervention(embed_dim=8, low_rank_dimension=1)
            torch.save(changed.state_dict(), output/rotations[1]["file"])
            with self.assertRaisesRegex(Blocked, "Frozen fixture rotation"):
                drivers.measure_once(state)

    def test_symlinked_output_replays_but_cannot_reach_the_freeze(self):
        with TemporaryDirectory() as directory:
            base = Path(directory).resolve()
            (base/"real").mkdir()
            (base/"link").symlink_to(base/"real", target_is_directory=True)
            self.assertEqual(drivers.Fixture(config(), base/"link", ROOT).output, base/"real")
            (base/"escape").symlink_to(ROOT/"prereg", target_is_directory=True)
            with self.assertRaises(Blocked):
                drivers.Fixture(config(), base/"escape", ROOT)

    def test_probe_and_rival_grid(self):
        with TemporaryDirectory() as directory:
            settings = config()
            for split, offset, population in (("train", 0, 16), ("validation", 17, 8)):
                settings[split] = [{**row(i+offset), "parsed_numbers": [i, i % 2],
                                    "targets": {"value": i+offset}} for i in range(population)]
            settings["targets"] = ["value"]
            settings["probe"] = {"outer_folds": 2, "inner_folds": 2, "alpha_grid": [.01, 1.]}
            targets = {"ev": .25, "max_payoff": .75}
            settings.update(target_branch="ev", train_pairs=[{**p, "target_p_a": targets} for p in pairs()],
                            validation_pairs=[{**p, "target_p_a": targets, "story_consistent": dict.fromkeys(targets, True)}
                                              for p in pairs()],
                            sites=[settings["site"]], fixture_epochs=1, fit_seeds=[1, 2, 3], ranks=[1],
                            permutation_seeds=[4])
            state = drivers.Fixture(settings, Path(directory), ROOT)
            self.assertEqual(drivers.probe(state)["interpretation"], "correlational")
            self.assertEqual({r["target"] for r in drivers.train_das(state)["grid"]}, set(targets))

    def test_attribution_and_path(self):
        with TemporaryDirectory() as directory:
            settings = {**config(), "pairs": pairs()[:2], "path": {
                "sender": {"module": "model.layers.0.self_attn", "positions": [3]},
                "receiver": {"module": "model.layers.1.self_attn", "positions": [3]},
                "donor_positions": [3], "frozen_modules": ["model.layers.0.mlp", "model.layers.1.mlp"],
                "strength": 1., "max_cache_bytes": 65536}}
            state = drivers.Fixture(settings, Path(directory), ROOT)
            self.assertEqual(len(followup.attribution(state)["ranking"]), 6)
            self.assertEqual(len(followup.path_check(state)["results"]), 2)

    def test_followup_reports_require_controls(self):
        with TemporaryDirectory() as directory:
            settings = config()
            state = drivers.Fixture(settings, Path(directory), ROOT)
            rows = [{"split": "fixture", "cluster_id": str(i), "b_type": "sure",
                     "model_revision": state.kernel.revision, "baseline_gap": 0., "patched_gap": i/10,
                     "input_swap_gap": 1.} for i in range(10)]
            data = {"rows": rows, "permuted": [.1, .2], "random": [.1, .15], "degradation": {"decision": "PASS"}}
            settings["contrasts"] = dict.fromkeys({"cell1", "cell2", "cell3", "cell4", "max_payoff",
                "priority_minimum", "priority_probability", "priority_maximum", "cross_frame_within",
                "cross_frame_across"}, data)
            self.assertEqual(followup.cells(state)["cell2_to_cell1_ratio"], 1.)
            settings["contrasts"] = dict.fromkeys({"winner_resample", "matched_random_resample"}, data)
            settings["degradation"] = {"wikitext_mean_nll": [1., 1.02], "arc_easy_accuracy": [.9, .9],
                                       "valid_label_mass": [.96, .97]}
            self.assertTrue(followup.necessity(state)["degradation"]["fixture_acceptance"])
            settings["contrasts"] = dict.fromkeys({"edge_resample", "node_resample", "mean_ablation"}, data)
            settings["circuit_validation"] = {"faithfulness": .9, "completeness": .8, "minimality_drop": .03,
                                               "membership": ["fixture-head"], "matched_random_faithfulness": [.1, .2]}
            self.assertTrue(followup.circuit_validation(state)["fixture_acceptance"])
            evidence = dict.fromkeys({"full_site_floor", "rival_grid", "permuted", "matched_random", "confirmation"}, {})
            settings["model_reports"] = [{"analysis": "fixture", "model_revision": str(i), "family": str(i),
                                          "classification": "fixture", "evidence": evidence} for i in range(2)]
            self.assertTrue(followup.replicate(state)["same_classification"])
            menu = [{"amount_dollars": i*5} for i in range(21)]
            def ce(i):
                return {"amount_mapping": menu, "probabilities": [int(j == i) for j in range(21)]}
            settings["rows"] = [{"split": "fixture", "cluster_id": str(i), "choice": "a",
                                 "ce_a": ce(i+1), "ce_b": ce(0), "value_readout": i, "ev_readout": -i}
                                for i in range(12)]
            self.assertEqual(followup.transfer(state)["branch"], "transfer")

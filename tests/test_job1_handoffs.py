"""Job 1 closure: fit-built donors, C7 inputs, config chaining and joint-history analysis."""
from collections import Counter
from contextlib import redirect_stdout
from fractions import Fraction as F
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from econ_interp.shared.guards import Blocked
from econ_interp.shared.collection import execute
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery as L
from econ_interp.shared.response_protocol import GRID_PROTOCOL
from econ_interp.stage0 import joint_analysis, runner
from econ_interp.stage0.behavior.likelihood import predicted_shifts
from econ_interp.stage0.stimuli import pair_inputs
from econ_interp.stage0.stimuli.label_swap import build as build_swap, swap_labels
from econ_interp.stage0.stimuli.pairs import (DAS_POOL, alternate, cell_relation, construct_donors, constructed_options,
                                              other_presentations, predicted_gap, select)
from econ_interp.stage0.task_manifest import INPUT_FIELDS, OPTIONAL_INPUTS
from test_label_swap import GATES, ROOT, SPECS, formal_rows, observed
from test_stage0_v25_grid import TranscriptTokenizer, source

LEVELS = [F(i, 20) for i in range(1, 20)]
PARAMS = {"crra": {"alpha": .6, "noise_scale": .3, "position": 0., "label": 0., "lapse": .01},
          "rdu": {"alpha": .7, "gamma": .8, "noise_scale": .3, "position": 0., "label": 0., "lapse": .01}}
MODELS = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["coverage"]["models"]


def fitted(family="crra"):
    return {"id": f"{family}-contextual", "fit_splits": ["pilot"], "spec": SPECS[f"{family}-contextual"], "params": PARAMS[family]}


class ConstructedDonors(unittest.TestCase):
    def test_screen_matches_the_scalar_relation_for_every_option(self):
        recipient = L.two("1/2", 16, 2).as_dict()
        for family in ("crra", "rdu"):
            for cell in (1, 2, 3, 4):
                settings = dict(levels=LEVELS, maximum=20, iso_tolerance=.01, rng=np.random.default_rng(1))
                found = [a for options in constructed_options(recipient, cell, fitted(family), **settings).values() for a in options]
                expected = [L.two(p, hi, lo).as_dict() for p in LEVELS for hi in range(1, 21) for lo in range(hi)]
                expected = [a for a in expected if cell_relation(recipient, a, cell, family, PARAMS[family], iso_tolerance=.01,
                                                                 iso_metric="union_outcome_utility_range")]
                self.assertTrue(expected, (family, cell))
                self.assertEqual(sorted(map(digest, found)), sorted(map(digest, expected)), (family, cell))

    def test_directions_alternate_and_the_gate_is_applied(self):
        recipient = L.two("1/2", 60, 0).as_dict()
        settings = dict(levels=LEVELS, maximum=100, iso_tolerance=.001)
        build = lambda **k: construct_donors(recipient, 2, fitted(), count=2, rng=np.random.default_rng(4), **settings, **k)
        high = lambda a: max(x for _, x in L.from_dict(a).outcomes)
        self.assertEqual(build(), build())
        self.assertEqual({high(a) > 60 for a in build()}, {True, False})
        self.assertTrue(all(high(a) < 60 for a in build(accept=lambda a: high(a) < 60)))
        self.assertEqual(construct_donors(L.sure(20).as_dict(), 2, fitted(), count=2, rng=np.random.default_rng(4), **settings), [])

    def test_selected_problems_stay_independent_and_repeat_in_other_presentations(self):
        rows = [pair_inputs.design_row({**r, "split": "test"}, 9) for r in self.crossed()]
        primary = [r for r in rows if (r["frame"], r["a_first_sign"]) == ("canonical", 1)]
        built = [{"problem_id": p, "split": "test", "cell": 2, "a": a, "option_a_token_length": 9}
                 for p, option in {r["problem_id"]: r["a"] for r in primary}.items()
                 for a in construct_donors(option, 2, fitted(), count=2, levels=LEVELS, maximum=200, iso_tolerance=.001,
                                           rng=np.random.default_rng(2))]
        settings = dict(cell=2, count=8, seed=3, iso_tolerance=.001, iso_metric="union_outcome_utility_range")
        chosen = select(primary, rows, fitted(), GATES, constructed=built, **settings)
        self.assertEqual(chosen["status"], "CONSTRUCTED")
        for pair in chosen["pairs"]:
            self.assertEqual(pair["donor_problem_id"], pair["recipient"]["problem_id"])
        self.assertEqual(Counter(p["recipient"]["a_label_sign"] for p in chosen["pairs"]), {1: 4, -1: 4})
        repeated = other_presentations(chosen["pairs"], rows, fitted(), GATES)
        # The fixture has one template, so only the reversed listing order remains.
        self.assertEqual(len(repeated), len(chosen["pairs"]))
        self.assertTrue(all(p["analysis"] == "secondary" and p["recipient"]["a_first_sign"] == -1 and
                            p["recipient"]["frame"] == "canonical" for p in repeated))
        self.assertEqual({p["primary_pair_id"] for p in repeated}, {p["id"] for p in chosen["pairs"]})

    def test_training_pool_uses_design_donors_without_a_cell_limit(self):
        rows = [pair_inputs.design_row({**r, "split": "train"}, 9) for r in self.crossed()]
        chosen = select(rows, rows, fitted(), GATES, cell=DAS_POOL, count=40, seed=3, iso_tolerance=.001)
        self.assertEqual(chosen["status"], "CONSTRUCTED")
        self.assertTrue(all((p["recipient"]["frame"], p["recipient"]["a_first_sign"]) == ("canonical", 1) for p in chosen["pairs"]))
        self.assertTrue(all(p["donor_a"] != p["recipient"]["a"] for p in chosen["pairs"]))

    @staticmethod
    def crossed():
        rows = formal_rows()
        return rows+[swap_labels(r) for r in rows]

    def test_vectorized_shifts_match_scalar_predictions(self):
        rows = [pair_inputs.design_row(r, 9) for r in self.crossed()][:12]
        changed = [{**r, "a": L.two("1/4", 77, 3).as_dict()} for r in rows]
        for name in ("crra-contextual", "crra-random_parameter", "rdu-contextual"):
            params = {**PARAMS[name.split("-")[0]], "label": -.4, "position": .2, "parameter_scale": .1}
            draws = [{"params": {**params, "alpha": a}} for a in (.5, .7)]
            result = predicted_shifts(rows, changed, SPECS[name], GATES, draws)
            for line, draw in zip(result, draws):
                fit = {"spec": SPECS[name], "params": draw["params"]}
                expected = [predicted_gap(c, fit, GATES)-predicted_gap(r, fit, GATES) for r, c in zip(rows, changed)]
                np.testing.assert_allclose(line, expected, atol=1e-10, err_msg=name)


class UncertaintyAndConfounds(unittest.TestCase):
    def test_cell_2_donors_stay_iso_utility_across_the_pilot_draws(self):
        fit = fitted()
        draws = [{"params": {**fit["params"], "alpha": .6+.004*(i-10)}} for i in range(21)]
        gates = {**GATES, "bootstrap": {**GATES["bootstrap"], "gate_B": 21}}
        rows = [pair_inputs.design_row(r, 9) for r in ConstructedDonors.crossed()]
        groups = {}
        for row in rows:
            if (row["frame"], row["a_first_sign"]) == ("canonical", 1):
                groups.setdefault(row["problem_id"], []).append(row)
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]["donor_construction"]
        settings = dict(policy=policy, levels=LEVELS, seed=1)
        options, counts = pair_inputs.donor_options(groups, 2, fit, draws, gates, **settings)
        self.assertEqual(options, pair_inputs.donor_options(groups, 2, fit, draws, gates, **settings)[0])
        self.assertTrue(0 < counts["within_limit_all_draws"] <= counts["within_limit_preview"] < counts["candidates"])
        limit = GATES["cell2_filter"]["pair_tail_limit"]
        for problem, signs in options.items():
            for sign, donors in signs.items():
                self.assertLessEqual(len(donors), policy["uncertainty_screen"]["shortlist_per_direction"])
                for donor in donors:
                    for row in groups[problem]:
                        shifts = [predicted_gap({**row, "a": donor}, {**fit, "params": d["params"]}, gates) -
                                  predicted_gap(row, {**fit, "params": d["params"]}, gates) for d in draws]
                        self.assertLessEqual(np.quantile(np.abs(shifts), .95), limit+1e-9)
        with tempfile.TemporaryDirectory() as folder:
            write_parquet(Path(folder)/"fit/bootstrap_draws.parquet", [{"id": "0", **draws[0]}])
            with self.assertRaisesRegex(Blocked, "every joint pilot bootstrap draw"):
                pair_inputs.pilot_draws(Path(folder), "fit", gates)

    def items(self, alpha, count=420):
        rng = np.random.default_rng(6)
        rows = []
        for i in range(count):
            # Two independent draws of the same kind, so no cue favours option A by construction.
            a, b = (L.two(F(int(rng.integers(2, 19)), 20), int(rng.integers(30, 100)), int(rng.integers(0, 30))).as_dict() for _ in range(2))
            for sign in (1, -1):
                rows.append({"id": f"{i}{sign}", "problem_id": str(i), "item_index": 0, "split": "train", "a": a, "b": b,
                             "template": "canonical", "a_first_sign": sign, "a_label_sign": 1 if (i+sign) % 4 < 2 else -1,
                             "option_a_token_length": 9+i % 2})
        fit = {**fitted(), "params": {**PARAMS["crra"], "alpha": alpha}}
        return pair_inputs.dissociation(rows, fit, {str(i): str(i) for i in range(count)}, GATES)

    def test_regenerated_set_keeps_disagreements_and_meets_the_recorded_limits(self):
        from econ_interp.stage0.stimuli.confounds import audit, balanced_items
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]
        for alpha, status in ((.5, "BALANCED"), (1., "NO_BALANCED_SET")):
            rows, templates = self.items(alpha)
            nuisance = ["position", "label", "digit_count", "token_length", *templates]
            build = lambda: balanced_items(rows, GATES, policy["confounds"], policy["dissociation"], nuisance_columns=nuisance)
            chosen, record = build()
            self.assertEqual((record["status"], build()[1]), (status, record))
            disagree = lambda items: {r["problem_id"] for r in items if r["utility"]*r["ev"] < 0}
            self.assertEqual(disagree(chosen), disagree(rows))
            result = audit(chosen, GATES, nuisance_columns=nuisance, cue_columns=policy["confounds"]["single_cues"],
                           folds=5, logistic_parameters=policy["confounds"]["logistic_parameters"])
            self.assertEqual(result["decision"], "PASS" if status == "BALANCED" else "FAIL")
            if status == "BALANCED":
                self.assertGreaterEqual(len(disagree(chosen))/record["items"], .2)
                self.assertLess(record["items"], record["candidate_items"])
        with self.assertRaisesRegex(ValueError, "below the utility gate"):
            balanced_items(rows, GATES, policy["confounds"], {**policy["dissociation"], "disagreement_shares": [.1]}, nuisance_columns=nuisance)

    def test_an_uncomputable_audit_is_a_failed_attempt_and_stays_visible_to_the_gate(self):
        from econ_interp.stage0.stimuli.confounds import UndefinedAudit, audit, balanced_items
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]
        rows, templates = self.items(.5)
        nuisance = ["position", "label", "digit_count", "token_length", *templates]
        # Every item preferring A shares one cluster, so the training folds that omit it have one class.
        one_sided = [{**r, "cluster_id": "shared"} if r["utility"] > 0 else r for r in rows]
        chosen, record = balanced_items(one_sided, GATES, policy["confounds"], policy["dissociation"], nuisance_columns=nuisance)
        self.assertEqual(record["status"], "NO_BALANCED_SET")
        self.assertEqual(chosen, one_sided)
        self.assertEqual(len(record["attempts"]), 6)
        for attempt in record["attempts"]:
            self.assertGreater(attempt["items"], 0)
            self.assertEqual(attempt["decision"], "UNDEFINED")
            self.assertIn("only one preference class", attempt["reason"])
        with self.assertRaises(UndefinedAudit):
            audit(chosen, GATES, nuisance_columns=nuisance, cue_columns=policy["confounds"]["single_cues"], folds=5,
                  logistic_parameters=policy["confounds"]["logistic_parameters"])

    def test_a_nearly_risk_neutral_model_gets_no_balanced_set_and_no_exception(self):
        from econ_interp.stage0.stimuli.confounds import balanced_items
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]
        for alpha, count in ((.95, 420), (.98, 120)):  # Three disagreements, then none.
            rows, templates = self.items(alpha, count)
            chosen, record = balanced_items(rows, GATES, policy["confounds"], policy["dissociation"],
                                            nuisance_columns=["position", "label", "digit_count", "token_length", *templates])
            self.assertEqual((record["status"], len(chosen)), ("NO_BALANCED_SET", len(rows)))
            self.assertLessEqual(record["utility_ev_disagreements"], 3)

    def test_ev_branch_balances_ev_against_payoff_and_keeps_other_cues_descriptive(self):
        from econ_interp.stage0.stimuli.confounds import audit, balanced_items

        rows, templates = self.items(1.)
        settings = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]
        policy = settings["confounds"]
        nuisance = ["position", "label", "digit_count", "token_length", *templates]
        chosen, ledger = balanced_items(rows, GATES, policy, settings["dissociation"],
                                       nuisance_columns=nuisance, branch="ev")
        options = dict(nuisance_columns=nuisance, cue_columns=policy["single_cues"], folds=5,
                       logistic_parameters=policy["logistic_parameters"], branch="ev",
                       reporting_tiers=policy["reporting_tiers"])
        result = audit(chosen, GATES, **options)
        self.assertEqual((ledger["status"], result["decision"]), ("BALANCED", "PASS"))
        self.assertGreaterEqual(result["disagreement_share"], .2)
        self.assertNotIn("ev", result["correlations"])
        self.assertIn("chance_of_winning", result["descriptive_cues"])
        self.assertNotIn("chance_of_winning", result["auroc"])
        planted = [{**r, "features": {**r["features"], "digit_count": int(r["ev"] > 0)}} for r in chosen]
        failed = audit(planted, GATES, **options)
        self.assertEqual(failed["decision"], "FAIL")
        self.assertEqual(failed["tiers"]["auroc"]["digit_count"], 0)


class ExtraDonors(unittest.TestCase):
    def pools(self, problems):
        fit, policy = fitted(), yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())["pairs"]["donor_construction"]
        rows = [{"id": f"p{i}/{sign}", "problem_id": f"p{i}", "split": "validation", "template": "canonical", "frame": "canonical",
                 "a_first_sign": 1, "a_label_sign": sign, "b_type": "risky", "corrected_gap": .1, "option_a_token_length": 9,
                 "a": L.two(F(1, 2), 60+i, 10).as_dict(), "b": L.two(F(1, 2), 55, 12).as_dict()}
                for i in range(problems) for sign in (1, -1)]
        donors = {}
        for count in (2, 4):
            donors[count] = []
            for row in rows[::2]:
                options = constructed_options(row["a"], 1, fit, levels=LEVELS, maximum=100, iso_tolerance=.001,
                                              rng=np.random.default_rng(3))
                donors[count] += [{"problem_id": row["problem_id"], "split": "validation", "cell": 1, "a": option, "rank": rank,
                                   "option_a_token_length": 9} for rank, option in enumerate(alternate(options, count))]
        self.assertEqual((policy["per_recipient"], policy["preferred_per_recipient"]), (4, 2))
        run = lambda donors, **extra: select(rows, [], fit, GATES, cell=1, count=40, seed=7, iso_tolerance=.001,
                                             iso_metric="union_outcome_utility_range", constructed=donors, **extra)
        return donors, run

    def test_a_full_cell_keeps_the_same_pairs(self):
        donors, run = self.pools(14)
        before, after = run(donors[2]), run(donors[4], preferred_per_recipient=2)
        self.assertEqual(after["pairs"], before["pairs"])
        self.assertEqual(after["pairs_from_extra_donors"], 0)

    def test_a_short_cell_uses_every_preferred_pair_before_extra_donors(self):
        donors, run = self.pools(8)
        short, filled = run(donors[2]), run(donors[4], preferred_per_recipient=2)
        self.assertEqual((short["status"], filled["status"]), ("INSUFFICIENT", "CONSTRUCTED"))
        self.assertEqual(filled["pairs_from_extra_donors"], 8)
        self.assertEqual(len({p["id"] for p in filled["pairs"]}), 40)
        self.assertEqual(sum(p["recipient"]["a_label_sign"] for p in filled["pairs"]), 0)


class PilotSwaps(unittest.TestCase):
    def test_design_scores_and_power_inputs_connect(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{**r, "b_type": None} for r in formal_rows()]
            write_json(root/"stimuli/prompts.json", rows)
            from econ_interp.shared.io import file_hash
            write_json(root/"stimuli/design_manifest.json", {"prompt_files": ["prompts.json"],
                       "files": {"prompts.json": file_hash(root/"stimuli/prompts.json")}})
            for name in ("stimuli.yaml", "scientific-spec.yaml"):
                (root/"config").mkdir(exist_ok=True)
                (root/"config"/name).write_bytes((ROOT/"config"/name).read_bytes())
            fit = fitted()
            write_json(root/"fit/selection.json", {"selected_id": fit["id"]})
            write_json(root/"fit"/(fit["id"]+".fit.json"), fit)
            gates = {**GATES, "bootstrap": {**GATES["bootstrap"], "gate_B": 5}}
            write_parquet(root/"fit/bootstrap_draws.parquet", [{"id": str(i), "params": {**fit["params"], "alpha": .58+.01*i}} for i in range(5)])
            design = {"stimuli": "stimuli", "stimuli_config": "config/stimuli.yaml", "pilot_output": "fit", "model": "m",
                      "seed": 5, "output": "swaps"}
            manifest = pair_inputs.swap_design(root, design, gates)
            self.assertEqual(manifest, pair_inputs.swap_design(root, design, gates))
            with self.assertRaises(Blocked):
                pair_inputs.swap_design(root, {**design, "seed": 6}, gates)
            prompts, pairs = read_json(root/"swaps/prompts.json"), read_json(root/"swaps/pairs.json")
            self.assertEqual(len({p["id"] for p in prompts}), len(prompts))
            for pair in pairs:
                self.assertEqual(pair["recipient"]["b"], pair["swapped"]["b"])
                self.assertEqual(pair["swapped"]["a"], pair["donor_a"])
                self.assertTrue(cell_relation(pair["recipient"]["a"], pair["donor_a"], 2, "crra", fit["params"], iso_tolerance=.001,
                                              iso_metric="union_outcome_utility_range"))

            base = observed([r for r in rows+[swap_labels(r) for r in rows]], fit["spec"], fit["params"])
            scored = observed(prompts, fit["spec"], fit["params"])
            for group in (base, scored):
                for row in group:
                    row["id"] = pair_inputs.design_row(next(r for r in prompts+rows+[swap_labels(x) for x in rows] if r["id"] == row["id"]), None)["id"]
                    row["observed_gap"] = 2. if group is scored else .5
            planned = [{"id": str(i), "cell": 2, "analysis": "primary", "donor_problem_id": str(i), "recipient": {
                "problem_id": str(i), "split": "test", "template": "canonical", "frame": "canonical", "a_first_sign": 1,
                "b_type": "sure" if i % 2 else "risky"}} for i in range(6)]
            planned.append({**planned[1], "id": "repeat", "analysis": "secondary"})
            write_parquet(root/"pairs.parquet", planned)
            write_json(root/"certainty.json", {"risky_only": False})
            keys = "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest model".split()
            config = {**{k: None for k in keys}, "pilot_output": "fit", "pilot_swap_stimuli": "swaps", "pilot_swap_scores": "scores",
                      "study_pairs": "pairs.parquet", "certainty_summary": "certainty.json", "output": "power"}
            def run(rows):
                with mock.patch("econ_interp.stage0.runner.observations", return_value=list(base)), \
                     mock.patch.object(pair_inputs, "supplement_rows", return_value=rows):
                    return pair_inputs.build_power_inputs(root, config, gates)
            self.assertEqual(run(scored), {"status": "POWER_INPUTS_BOUND", "pilot_pairs": len(pairs), "planned_pairs": 6})
            samples = read_json(root/"power/pilot-pairs.json")
            self.assertEqual({r["input_swap_gap"] for r in samples}, {1.5})
            self.assertEqual({r["cluster_id"] for r in samples}, {p["recipient"]["problem_id"] for p in pairs})
            self.assertEqual(np.asarray(read_json(root/"power/uncertainty-shifts.json")).shape, (5, len(pairs)))
            with self.assertRaisesRegex(Blocked, "every declared pilot swap"):
                run(scored[:-1])
            write_json(root/"certainty.json", {"risky_only": True})
            with self.assertRaisesRegex(Blocked, "matching pilot swaps"):
                run(scored)  # every fixture recipient has a sure option B


class TrainValidationHandoff(unittest.TestCase):
    """The real collector on a tiny model, joined by the real fit command. No study data."""
    SPLITS = {"train": 4, "validation": 2, "test": 2}

    def prepare(self, root):
        from test_response_protocol import fixture as collection_fixture
        run, model, _ = collection_fixture(root)
        write_json(root/"config/gates.yaml", {**GATES, "stimuli": {**GATES["stimuli"], "splits": self.SPLITS}})
        problems = [f"p{i}" for i in range(10)]  # two pilot problems, then eight awaiting a split
        rows = []
        for row in formal_rows():
            if row["problem_id"] in problems:
                row = {k: v for k, v in row.items() if k != "id"}
                row["split"] = "pilot" if row["problem_id"] in problems[:2] else "unassigned"
                rows.append({"id": digest(row), **row})
        for problem in problems[2:]:
            rows.append({**source("ce"), "id": f"ce-{problem}", "problem_id": problem, "matched_set_id": problem, "split": "unassigned"})
        self.write_stimuli(root/"stimuli", rows)
        build_swap(root/"stimuli", root/"swapped")
        names = [split for split, count in self.SPLITS.items() for _ in range(count)]
        assignments = dict(zip(problems[2:], names))
        write_json(root/"splits.json", {"assignments": assignments, "sha256": digest(assignments)})
        write_json(root/"clusters.json", {problem: problem for problem in problems})
        run = run.model_copy(update={"purpose": "study", "precision": "bfloat16", "response_protocol": GRID_PROTOCOL})
        return run, model, assignments

    def write_stimuli(self, directory, rows):
        write_json(directory/"prompts.json", rows)
        write_json(directory/"design_manifest.json", {"purpose": "study", "prompt_files": ["prompts.json"],
                                                      "files": {"prompts.json": file_hash(directory/"prompts.json")}})

    def collect(self, root, run, model, stimuli, output, phase="train-validation-inference"):
        split = "splits.json" if phase == "train-validation-inference" else None
        run = run.model_copy(update={"phase": phase, "stimuli_path": stimuli, "output_path": output, "split_manifest": split})
        with mock.patch("econ_interp.shared.collection.inspect_runtime", return_value={"fixture": "cpu"}), \
                mock.patch("econ_interp.shared.collection.load_tokenizer", return_value=TranscriptTokenizer()), \
                mock.patch("econ_interp.shared.collection.load_model", return_value=(model, TranscriptTokenizer())), \
                redirect_stdout(StringIO()):
            return execute(root, run)

    def test_collected_halves_reach_the_fit_without_test_problems(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, model, assignments = self.prepare(root)
            counts = {}
            for half in ("stimuli", "swapped"):
                for phase, name in (("pilot-inference", "pilot"), ("train-validation-inference", "tv")):
                    counts[half, name] = self.collect(root, run, model, half, f"{half}-{name}", phase)["prompt_count"]
            # Two frames by two orders for each problem; only the original half holds certainty-equivalent prompts.
            self.assertEqual(counts, {("stimuli", "pilot"): 8, ("stimuli", "tv"): 6*4+6, ("swapped", "pilot"): 8, ("swapped", "tv"): 6*4})
            allowed = {problem for problem, split in assignments.items() if split != "test"}
            for half in ("stimuli", "swapped"):
                scored = list(read_parquet(root/f"{half}-tv/scores.parquet"))
                self.assertEqual({r["problem_id"] for r in scored}, allowed)
                self.assertTrue(all(assignments[r["problem_id"]] == r["split"] for r in scored))

            model_name = read_json(root/"stimuli-tv/complete.json")["model"]["name"]
            config = {"stimuli": "stimuli", "scores": ["stimuli-pilot", "stimuli-tv"], "swapped_stimuli": "swapped",
                      "swapped_scores": ["swapped-pilot", "swapped-tv"], "split_manifest": "splits.json",
                      "cluster_manifest": "clusters.json", "model": model_name}
            rows = runner.observations(root, config)
            self.assertEqual(Counter(r["split"] for r in rows), {"pilot": 16, "train": 32, "validation": 16})
            # Each problem is balanced over listing order and label assignment.
            for problem in {r["problem_id"] for r in rows}:
                cells = Counter((r["a_first_sign"], r["a_label_sign"]) for r in rows if r["problem_id"] == problem)
                self.assertEqual((len(cells), set(cells.values())), (4, {2}))

            write_parquet(root/"pilot/fits.parquet", [fitted()])
            write_json(root/"pilot/selection.json", {"best_by_family": {"crra": "crra-contextual"}, "selected_id": "crra-contextual"})
            with mock.patch("econ_interp.stage0.behavior.fit.fit", return_value=fitted()) as fit:
                runner.train_fit(root, {**config, "pilot_output": "pilot", "output": "trained"}, GATES)
            used = fit.call_args.args[0]
            self.assertEqual({r["split"] for r in used}, {"pilot", "train"})
            self.assertEqual(len(used), 48)

    def test_wrong_or_incomplete_halves_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, model, assignments = self.prepare(root)
            for half in ("stimuli", "swapped"):
                self.collect(root, run, model, half, f"{half}-tv")
            name = read_json(root/"stimuli-tv/complete.json")["model"]["name"]
            config = {"stimuli": "stimuli", "scores": ["stimuli-tv"], "swapped_stimuli": "swapped", "swapped_scores": ["swapped-tv"],
                      "split_manifest": "splits.json", "cluster_manifest": "clusters.json", "model": name}
            self.assertEqual(len(runner.observations(root, config)), 48)

            def refuses(message, error=Blocked, **changes):
                with self.subTest(message=message), self.assertRaisesRegex(error, message):
                    runner.observations(root, {**config, **changes})
            refuses("both label assignments", swapped_scores=[])
            refuses("Duplicate|overlap", (Blocked, ValueError), scores=["stimuli-tv", "stimuli-tv"])
            refuses("does not match collection provenance", model="another-model")
            refuses("different stimulus manifest", scores=["swapped-tv"])

            # A split that disagrees with the one used for scoring.
            moved = dict(assignments)
            train = next(p for p, s in moved.items() if s == "train")
            test = next(p for p, s in moved.items() if s == "test")
            moved[train], moved[test] = "test", "train"
            write_json(root/"moved.json", {"assignments": moved, "sha256": digest(moved)})
            refuses("does not match the source", split_manifest="moved.json")

            completion = read_json(root/"swapped-tv/complete.json")
            changed = {**completion, "model": {**completion["model"], "revision": "f"*40}}
            write_json(root/"swapped-tv/complete.json", changed)
            refuses("matching model and tokenizer revisions")

            # Dropped rows are refused even when their own checksums agree.
            kept = list(read_parquet(root/"swapped-tv/scores.parquet"))[:-1]
            sha = write_parquet(root/"swapped-tv/scores.parquet", kept)
            write_json(root/"swapped-tv/complete.json", {**completion, "prompt_count": len(kept), "results_sha256": {"scores.parquet": sha}})
            refuses("missing or contains unexpected")

    def test_collection_refuses_an_altered_or_incomplete_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run, model, assignments = self.prepare(root)
            missing = dict(list(assignments.items())[1:])
            write_json(root/"splits.json", {"assignments": missing, "sha256": digest(missing)})
            with self.assertRaisesRegex(ValueError, "identities/counts"):
                self.collect(root, run, model, "swapped", "swapped-tv")
            write_json(root/"splits.json", {"assignments": assignments, "sha256": "0"*64})
            with self.assertRaisesRegex(ValueError, "Corrupt split"):
                self.collect(root, run, model, "swapped", "swapped-tv")
            self.assertFalse((root/"swapped-tv").exists())


class Configurations(unittest.TestCase):
    STEPS = [("split", "pairs.split"), ("pilot-clusters", "behavior.build-cluster-manifest"), ("pilot-fit", "behavior.pilot-fit"),
             ("certainty-design", "pairs.certainty-design"), ("certainty-evaluation-inputs", "pairs.evaluation-inputs"),
             ("certainty", "behavior.certainty"), ("close-call-clusters", "behavior.build-cluster-manifest"),
             ("close-call-repair", "pairs.close-call-repair"), ("pair-inputs", "pairs.inputs"), ("pairs", "pairs.build"),
             ("analysis-clusters", "behavior.build-cluster-manifest"),
             ("train-fit", "behavior.train-fit"), ("evaluate", "behavior.evaluate"), ("mixture", "behavior.mixture"),
             ("confounds", "pairs.confounds"),
             ("pilot-swap-design", "pairs.swap-design"), ("power-inputs", "pairs.power-inputs"), ("power", "freeze.power"),
             ("profile-evaluate", "profile.evaluate")]

    def collected(self, model):
        """Operator collections named in v2.6-exec, plus the study stimuli."""
        pilot = yaml.safe_load((ROOT/f"job1-config/{model}/pilot-fit.yaml").read_text())
        return {"artifacts/stimuli", "artifacts/stimuli-label-swap", *pilot["scores"], *pilot["swapped_scores"],
                f"artifacts/job1-train-validation/{model}/independent", f"artifacts/label-swap/{model}/train-validation-independent",
                f"artifacts/job1/{model}/certainty-scores", f"artifacts/job1/{model}/pilot-swap-scores",
                f"artifacts/job1-profile/{model}/independent"}

    def test_every_input_is_tracked_collected_or_written_by_an_earlier_step(self):
        for model in MODELS:
            available, outputs = self.collected(model), set()
            for name, operation in [("../shared/profile-acceptance", "profile.synthetic"), *self.STEPS]:
                config = yaml.safe_load((ROOT/f"job1-config/{model}/{name}.yaml").read_text())
                self.assertEqual(config.get("model", model), model, name)
                for field in INPUT_FIELDS[operation]:
                    values = config.get(field)
                    if values is None:
                        self.assertIn(field, OPTIONAL_INPUTS, (name, field))
                        continue
                    for value in values if isinstance(values, list) else [values]:
                        parents = {value, *map(str, Path(value).parents)}
                        self.assertTrue((ROOT/value).is_file() or parents & (available | outputs), (model, name, field, value))
                self.assertNotIn(config["output"], outputs, "Two steps share an output")
                outputs.add(config["output"])
                if operation in {"behavior.certainty", "behavior.evaluate"}:
                    gate = {"behavior.certainty": "C2.certainty", "behavior.evaluate": "C2.utility_gate"}[operation]
                    available.update((f"reports/gates/{model}.{gate}.json", f"reports/{model}./{gate}.evidence.json"))

    def test_models_differ_only_in_their_own_paths(self):
        for name, _ in self.STEPS:
            seen = set()
            for m in MODELS:
                cfg = ROOT/f"job1-config/{m}"
                pilot = yaml.safe_load((cfg/"pilot-fit.yaml").read_text())["scores"][0]
                normalized = (cfg/f"{name}.yaml").read_text().replace(pilot, "PILOT_COLLECTION").replace(m, "MODEL")
                seen.add(digest(yaml.safe_load(normalized)))
            self.assertEqual(len(seen), 1, name)

    def test_recorded_settings_reach_the_pair_and_power_configs(self):
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        for model in MODELS:
            pairs, power, confounds = (yaml.safe_load((ROOT/f"job1-config/{model}/{n}.yaml").read_text()) for n in ("pairs", "power", "confounds"))
            counts = {(c["cell"], c["split"]): c["count"] for c in pairs["cells"]}
            expected = {(cell, split): count for cell in policy["pairs"]["counts"]["cells"] for split, count in
                        (("test", GATES["stimuli"]["pairs_per_cell_test"]), ("validation", 200), ("train", 200))}
            self.assertEqual(counts, {**expected, (DAS_POOL, "train"): GATES["stimuli"]["das_train_pairs"]})
            self.assertEqual(pairs["iso_tolerance"], GATES["cell2_filter"]["iso_utility_range_tolerance"])
            self.assertEqual((power["simulations"], power["simulation_method"], power["bootstrap_repetitions"], power["seed"]),
                             (policy["power"]["simulations"], policy["power"]["simulation_method"], GATES["bootstrap"]["gate_B"], policy["seeds"]["power"]))
            self.assertEqual(confounds["cue_columns"], policy["pairs"]["confounds"]["single_cues"])


def turn(prompt, sequence, index, probabilities, answer, tokens):
    labels = prompt["labels"]
    readout = {"label_logits": np.log(probabilities).tolist(), "conditional_probabilities": probabilities, "valid_label_mass": 1.}
    if "option_ids" in prompt:
        readout = {"option_ids": prompt["option_ids"], "probabilities": probabilities}
    return {"id": digest([sequence, index]), "problem_id": prompt["problem_id"], "split": prompt["split"], "model_revision": "v",
            "prompt": prompt, "readout": readout, "history_answer": labels[answer], "encoding": {"input_ids": [0]*tokens},
            "joint": {"sequence_id": sequence, "turn": index, "source_prompt_id": prompt["id"]}}


class JointHistories(unittest.TestCase):
    def test_choice_histories_use_the_crossed_label_term(self):
        spec, params = SPECS["crra-contextual"], {**PARAMS["crra"], "label": -.8, "position": .3}
        prompts = [r for r in formal_rows() if r["frame"] == "canonical"]
        p = {r["id"]: r["observed_probability"] for r in observed(prompts, spec, params)}
        joint, independent = [], {}
        rng = np.random.default_rng(2)
        for problem in sorted({r["problem_id"] for r in prompts}):
            for direction in ("forward", "reverse"):
                items = sorted((r for r in prompts if r["problem_id"] == problem), key=lambda r: r["order"], reverse=direction == "reverse")
                for index, row in enumerate(items):
                    a = row["label_roles"].index("a")
                    vector = lambda x: [x, 1-x] if a == 0 else [1-x, x]
                    independent[row["id"]] = {"prompt": row, **{k: turn(row, "s", 0, vector(p[row["id"]]), 0, 1)[k] for k in ("readout",)}}
                    shifted = 1/(1+np.exp(-(np.log(p[row["id"]]/(1-p[row["id"]]))+.5*index)))
                    joint.append(turn(row, f"{problem}:{direction}", index, vector(float(shifted)), int(rng.integers(2)), 50+40*index+int(rng.integers(9))))
        clusters = {r["problem_id"]: r["problem_id"] for r in prompts}
        gates = {**GATES, "bootstrap": {**GATES["bootstrap"], "gate_B": 200, "descriptive_B": 100}}
        small = {**spec, "initial_points": spec["initial_points"][:2]}
        with mock.patch.object(joint_analysis, "paired_arms", return_value=(joint, independent, {})):
            run = lambda labels: joint_analysis.analyze(None, None, clusters, [small], gates, grouping="by_turn", bootstrap_seed=1, label_estimates=labels)
            with self.assertRaisesRegex(Blocked, "label estimate"):
                run({})
            result = run({"crra-contextual": -.8})
        self.assertAlmostEqual(result["first_turn_maximum_absolute_difference"], 0, places=9)
        self.assertAlmostEqual(result["paired_joint_minus_independent_gap"]["mean"], .25, places=6)
        self.assertEqual(result["fits"]["0"][0]["params"]["label"], -.8)
        self.assertAlmostEqual(result["fits"]["0"][0]["params"]["alpha"], .6, delta=.05)
        self.assertAlmostEqual(result["history_covariates"]["coefficients"]["mean_effect_after_first_turn"]["estimate"], .5, places=6)
        self.assertIn("turn_index", result["history_covariates"]["constant_covariates"])
        self.assertFalse(result["scientific_gate_evidence"])

    def test_budget_histories_pair_each_traversal_with_the_fresh_index(self):
        from econ_interp.shared.response_protocol import GRID_PROTOCOL, prompt_variants
        rows = []
        for dataset in ("d0", "d1"):
            for i in range(9):
                base = source("afriat")
                formal = {**base["formal"], "dataset_id": dataset, "rounded": [str(1+i % 3), str(3-i % 3)]}
                rows += [v for v in prompt_variants({**base, "id": f"{dataset}-{i}", "problem_id": f"{dataset}-{i}", "item_index": i,
                                                     "split": "profile", "wording_id": 0, "formal": formal}, GRID_PROTOCOL) if v["payout_arm"] == "N"]
        joint, independent = [], {}
        for dataset in ("d0", "d1"):
            for order in ("forward", "reverse"):
                for direction in ("forward", "reverse"):
                    items = sorted((r for r in rows if r["formal"]["dataset_id"] == dataset and r["order"] == order),
                                   key=lambda r: r["item_index"], reverse=direction == "reverse")
                    for start in range(0, 9, 8):
                        for index, row in enumerate(items[start:start+8]):
                            n = len(row["option_ids"])
                            fresh, moved = np.full(n, .1/(n-1)), np.full(n, .1/(n-1))
                            fresh[10], moved[10 if index == 0 else 3] = .9, .9
                            independent[row["id"]] = {"prompt": row, "readout": {"option_ids": row["option_ids"], "probabilities": fresh.tolist()}}
                            joint.append(turn(row, f"{dataset}{order}:{direction}:block-{start//8:02d}", index, moved.tolist(), index % 2, 100+40*index+7*(row["item_index"] % 3)))
        scorer = lambda metric, data: float(np.mean([list(map(float, b))[0] > 0 for b in data["bundles"]]))-len(data["bundles"])/100
        gates = {**GATES, "bootstrap": {**GATES["bootstrap"], "descriptive_B": 50}, "profile": {**GATES["profile"], "sampled_datasets": 5}}
        with mock.patch.object(joint_analysis, "paired_arms", return_value=(joint, independent, {})):
            result = joint_analysis.analyze_profile(None, None, scorer, gates, seu_forms={}, seed=3)
            self.assertEqual(result, joint_analysis.analyze_profile(None, None, scorer, gates, seu_forms={}, seed=3))
        self.assertEqual({(r["dataset"], r["traversal"]) for r in result["datasets"]},
                         {(d, t) for d in ("d0", "d1") for t in ("forward", "reverse")})
        self.assertEqual(result["first_turn_maximum_distance"], 0)
        self.assertGreater(result["answer_distribution_distance"]["coefficients"]["mean_effect_after_first_turn"]["estimate"], .5)
        with mock.patch.object(joint_analysis, "paired_arms", return_value=(joint[:-1], independent, {})):
            with self.assertRaisesRegex(Blocked, "cover every budget"):
                joint_analysis.analyze_profile(None, None, scorer, gates, seu_forms={}, seed=3)


if __name__ == "__main__":
    unittest.main()

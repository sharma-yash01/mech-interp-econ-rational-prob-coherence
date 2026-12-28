# Wiring: Exercises scripts/exploratory_stage0_figures.py on synthetic exports and Job 1 outputs via unittest discovery.
import csv
import gzip
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"scripts"))

import exploratory_stage0_figures as figures
from econ_interp.shared.analysis.bootstrap import interval
from econ_interp.shared.io import write_json, write_parquet
from econ_interp.stage0.behavior.select import calibration, utility_gate
from econ_interp.stage0.power import simulate

MODELS = ("qwen2.5-1.5b-instruct", "qwen2.5-72b-instruct")
GATES = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
# Option A, option B: A has the higher EV in even problems. Problems 0 and 5 of each family hold a dominated option.
GAINS = [([["1/2", str(40+4*i)], ["1/2", "0"]], [["1", str(12 if i % 2 == 0 else 45)]]) for i in range(5)]+[
    ([["1/2", "80"], ["1/2", "20"]], [["1/2", "80"], ["1/2", "0"]])]
LETTER, POSITION = .5, .75


def gap(problem, a_first, a_letter):
    """A chooser with known letter, position and option effects, all exact in binary."""
    return (1. if problem % 2 == 0 else -1.)+POSITION*(1 if a_first else -1)+LETTER*(1 if a_letter else -1)


def choice_rows(split, families, swapped=False, choose=gap):
    rows = []
    for family in families:
        for number, options in enumerate(GAINS):
            if family == "dominance":
                options = GAINS[5]
            for order in (["a", "b"], ["b", "a"]):
                value = choose(number, order[0] == "a", not swapped)
                first = 1/(1+np.exp(-value))
                rows.append({"id": f"{family}-{number}-{order[0]}-{swapped}", "problem_id": f"{family}-{number}", "split": split,
                             "family": family, "template": "canonical", "frame": "canonical", "listing_order": order,
                             "labels": ["B", "A"] if swapped else ["A", "B"], "label_roles": ["a", "b"], "kind": "choice",
                             "valid_label_mass": [.98], "options": [{"outcomes": o} for o in options],
                             "probabilities": [first, 1-first], "label_logits": [value, 0.]})
    return rows+menu_rows(split)


def menu_rows(split):
    """Five budget menus with five amounts: letter follower, amount follower, middle twice, neither; plus one two-step menu."""
    rows = []
    for number, (forward, reverse) in enumerate(((0, 4), (1, 1), (2, 2), (0, 1), (3, 1))):
        for order, chosen in (("forward", forward), ("reverse", reverse)):
            rows.append(menu(split, "afriat", f"menu-{number}", order, [str(25*i) for i in range(5)], chosen, [.9]))
    options = ["0, 0", "0, 50", "50, 0", "50, 50", "100, 0"]
    return rows+[menu(split, "seu", "steps", order, options, 3, [.9, .8]) for order in ("forward", "reverse")]


def menu(split, kind, name, order, options, chosen, mass):
    return {"id": f"{name}-{order}", "source_prompt_id": name, "problem_id": name, "split": split, "family": kind, "template": "canonical",
            "frame": "canonical", "order": order, "listing_order": None, "labels": list("ABCDE")[:len(options)], "label_roles": None, "kind": kind,
            "valid_label_mass": mass, "option_ids": options, "probabilities": [.6 if i == chosen else .1 for i in range(len(options))]}


def bundle(directory, collections):
    directory.mkdir(parents=True)
    entries = []
    for (kind, model), rows in collections.items():
        with gzip.open(directory/f"exploratory-{kind}-{model}.jsonl.gz", "wt") as stream:
            stream.writelines(json.dumps(r)+"\n" for r in rows)
        entries.append({"set": kind, "model": model, "status": "COMPLETE_VERIFIED", "prompts": len(rows),
                        "model_revision": "r1", "run_id": f"{kind}-{model}"})
    entries.append({"set": "pilot", "model": "qwen2.5-3b-instruct", "status": "MISSING"})
    write_json(directory/"exploratory-summary.json", {"collections": entries})
    return directory


def exports(directory, swapped):
    data = {}
    for model in MODELS:
        data["pilot", model] = choice_rows("pilot", ("gain", "mixed_loss"))
        data["profile", model] = choice_rows("profile", ("dominance",))
        if swapped:
            data["label-swap", model] = choice_rows("pilot", ("gain", "mixed_loss"), swapped=True)
    return bundle(directory, data)


def job1(root, model):
    """Later outputs, built by the study functions wherever they are cheap."""
    gates = {**GATES, "bootstrap": {**GATES["bootstrap"], "gate_B": 50}}
    rows = [{"split": "validation", "observed_probability": p, "cluster_id": str(i), "b_type": "sure"}
            for i, p in enumerate((.9, .8, .2, .3))]
    predicted, ev = [.85, .75, .25, .3], [.5, .6, .5, .4]
    job = root/f"artifacts/job1/{model}"
    write_json(job/"evaluation/utility_gate.json", utility_gate(rows, predicted, ev, ev, {"alpha": [.4, .7]}, [(.6, .4), (.6, .6)],
                                                                .75, "crra", gates, 1, tie_policy="half_credit"))
    write_parquet(job/"evaluation/behavior_metrics.parquet", [
        {"id": "crra-contextual", "log_loss": .4, "hit_rate": 1., "calibration": calibration(rows, predicted, [0, .5, 1])}])
    contrast = interval([.1, .2, .3, .4], rows, repetitions=50, level=.95, seed=1, stratify=False)
    write_json(job/"pilot-fit/selection.json", {"selected_id": "crra-contextual", "comparison": contrast,
                                                "best_by_family": {"ev": "ev-contextual", "priority": "priority-contextual"}})
    for name, loss in (("crra-contextual", .25), ("ev-contextual", .5), ("priority-contextual", .75)):
        write_json(job/f"pilot-fit/{name}.cv.json", [{"id": f"{f}-{n}-{first}-{half}", "loss": loss} for f in ("gain", "mixed_loss")
                                                     for n in range(6) for first in "ab" for half in (False, True)])
    write_json(job/"certainty-measurements/summary.json", {**contrast, "risky_only": True, "decision": "PASS"})
    write_json(job/"mixture/mixture.json", {"decision": "PASS", "results": [{"id": "mixture-2", "advantage": contrast}]})
    pilot = [{"split": "pilot", "input_swap_gap": .1*i, "b_type": "sure", "cluster_id": str(i)} for i in range(4)]
    layout = [{"cluster_id": str(i), "b_type": "sure"} for i in range(4)]
    write_json(job/"power/power.json", simulate(pilot, [[0.]*4, [.1]*4], gates, seed=1, simulations=2, bootstrap_repetitions=20,
               cluster_layout=layout, method="empirical_cluster_resampling_with_joint_parameter_deviations"))
    pairs = [{"id": f"{split}-{i}", "cell": cell, "analysis": "primary", "cluster_id": str(i), "donor_a": {"outcomes": [["1", str(i)]]},
              "recipient": {"split": split, "problem_id": f"{split}-{i}"}}
             for split in ("train", "validation", "test") for cell, i in ((2, 0), (2, 1), (1, 2))]
    write_parquet(job/"pairs/pairs.parquet", pairs)
    write_json(job/"pair-inputs/recipients.json", [p["recipient"] for p in pairs])
    write_json(job/"pair-inputs/donors.json", [{"split": split, "problem_id": f"{split}-{i}"} for split in ("train", "validation", "test") for i in range(9)])
    write_json(job/"pair-inputs/inputs.json", {"dissociation": {"candidate_items": 40, "items": 30, "status": "BALANCED"}})
    write_json(job/"pairs/supply.json", {f"cell2-{split}": {"status": "CONSTRUCTED", "available": 9, "available_recipient_problems": 3}
                                         for split in ("train", "validation", "test")})
    write_json(job/"pairs/cell2-train.construction.json", {"rejections": {"token_length": 7}})
    write_json(job/"confounds/confounds.json", {"decision": "PASS", "auroc": {"max_payoff": .6, "joint": .57}, "correlations": {"ev": -.35, "max_payoff": .1}})
    # One selected pair is above the 0.10 pair limit.
    write_json(root/f"reports/{model}./C3.evidence.json", {"pair_p95_absolute_shift": {p["id"]: .2 if p["id"] == "train-0" else .05 for p in pairs}})
    profile = root/f"artifacts/job1-profile/{model}/evaluation"
    ccei = {"metric": "ccei", "random_values": [.5, .7], "sampled_values": [.9, .95]}
    verdict = {"metric": "garp", "random_rates": {"accept": .1, "reject": .9, "unresolved": 0.}}
    choice = {"random_values": [0., 1.], "sampled_values": [1.]}
    write_parquet(profile/"profile.parquet", [
        {"id": "afriat:one:N:combined:ccei", "analysis": "primary", "coherence_decision": "PASS", "afriat_instrument_accepted": True, "modal": .97, **ccei},
        {"id": "afriat:one:P:combined:ccei", "analysis": "primary", "modal": .9, **ccei},
        {"id": "afriat:one:N:combined:garp", "modal": "accept", **verdict}, {"id": "afriat:two:N:combined:garp", "modal": "unresolved", **verdict},
        {"id": "seu:one:N:stated:seu", "metric": "seu", "modal": .8, "random_values": [.2, .4]},
        *({"id": f"dominance:{i}:canonical:canonical:forward", "modal_index": float(i == 0), **choice} for i in range(4))])
    write_parquet(profile/"profile_exploratory.parquet", [{"id": "exploratory-belief:one", "analysis": "exploratory", "status": "INCOMPLETE", "reason": "fixture"}])
    write_json(profile/"profile_power.json", {"decision": "FAIL", "afriat": {"decision": "PASS"}, "seu": {"decision": "FAIL"}})


def table(directory, stem):
    with (directory/(stem+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def pick(rows, **wanted):
    found = [r for r in rows if all(r[k] == v for k, v in wanted.items())]
    if len(found) != 1:
        raise AssertionError((wanted, len(found)))
    return found[0]


class Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.root = Path(cls.temporary.name)
        cls.exports = exports(cls.root/"all", swapped=True)
        for model in MODELS:
            job1(cls.root/"checkout", model)
        reports = cls.root/"checkout/reports/gates"
        for gate, decision in (("C2.valid_mass", "PASS"), ("C2.coherence", "FAIL")):
            write_json(reports/f"{MODELS[0]}.{gate}.json", {"model": MODELS[0], "gate_id": gate, "decision": decision,
                       "statistic": .98, "branch_taken": "fixture", "timestamp": "2026-12-25T00:00:00Z"})
        write_json(cls.root/"checkout/prereg/frozen_candidate.json",
                   {"selections": {"eligibility": {"models": {"exploratory-"+MODELS[1]: {"status": "ELIGIBLE"}}}}})
        history = cls.root/"exploratory-history.json"
        write_json(history, {"analysis": "secondary", "condition": "joint", "index": "ccei", "interpretation": "fixture",
                             "paired_joint_minus_independent_ccei": {"mean": -.05, "ci": [-.1, 0.], "clusters": 2},
                             "datasets": [{"dataset": "one", "arm": "N", "traversal": "forward", "joint_minus_independent": -.05}]})
        cls.out = cls.root/"figures"
        cls.run_tool([str(cls.exports), "--output", str(cls.out), "--job1-root", str(cls.root/"checkout"),
                      "--gate-reports", str(reports), "--history", f"{MODELS[1]}={history}"])

    @staticmethod
    def run_tool(arguments):
        with redirect_stdout(StringIO()) as text:
            figures.main([*arguments, "--repetitions", "50"])
        return text.getvalue()

    def test_every_figure_has_an_exploratory_image_and_table(self):
        status = json.loads((self.out/"exploratory-figure-provenance.json").read_text())["figures"]
        self.assertEqual({v["status"] for v in status.values()}, {"WRITTEN"})
        self.assertLessEqual(set(figures.PENDING), set(status))
        for stem in status:
            self.assertTrue((self.out/(stem+".png")).stat().st_size and table(self.out, stem), stem)
            document = (self.out/(stem+".pdf")).read_bytes()
            self.assertTrue(document.startswith(b"%PDF") and b"CreationDate" not in document, stem)
        self.assertTrue(all(p.name.startswith("exploratory-") for p in self.out.iterdir()))

    def test_original_half_alone_reports_the_later_figures_as_pending(self):
        out = self.root/"partial"
        printed = self.run_tool([str(exports(self.root/"original", swapped=False)), "--output", str(out)])
        for stem in figures.PENDING.keys()-{"exploratory-grid-coverage"}:
            self.assertRegex(printed, rf"PENDING +{stem}  needs")
            self.assertFalse((out/(stem+".png")).exists())

    def test_crossed_labels_recover_known_letter_and_position_effects(self):
        rows = [r for r in table(self.out, "exploratory-crossed-labels") if r["slice"] == "gain, canonical" and r["model"] == MODELS[1]]
        self.assertEqual(float(pick(rows, panel="effects", group="letter")["estimate"]), LETTER)
        self.assertEqual(float(pick(rows, panel="effects", group="position")["estimate"]), POSITION)
        self.assertEqual(float(pick(rows, panel="matching")["numerator"]), 6)
        # |value| = 1 and position .75: letters flip the choice exactly when position opposes the option.
        self.assertEqual(float(pick(rows, panel="flips")["estimate"]), .5)

    def test_choice_pair_and_value_counts_match_the_known_chooser(self):
        want = dict(model=MODELS[0], slice="gain, canonical")
        pairs = table(self.out, "exploratory-order-pairs")
        # Original labels: gaps are 2.25 and .75 for even problems, .25 and -1.25 for odd ones.
        self.assertEqual([float(pick(pairs, **want, group=g)["numerator"]) for g in figures.PAIR_COLORS], [3, 0, 3, 0, 0])
        self.assertEqual(float(pick(pairs, **want, metric="order flip rate")["estimate"]), .5)
        value = table(self.out, "exploratory-ev-dominance")
        profile = dict(model=MODELS[0], slice="profile, canonical", metric="chose the dominated option")
        # Option A dominates in every fixture profile item; odd problems pick B only when B is listed first.
        self.assertEqual(float(pick(value, **profile, group="dominant option listed first")["estimate"]), 0)
        self.assertEqual(float(pick(value, **profile, group="dominant option listed second")["estimate"]), .5)

    def test_supply_and_shift_figures_ignore_test_pairs(self):
        rows = [r for r in table(self.out, "exploratory-recipient-readiness") if r["model"] == MODELS[0]]
        self.assertEqual(float(pick(rows, group="in the selected Cell 2 pairs", metric="recipients")["estimate"]), 4)
        self.assertEqual(float(pick(rows, group="near-indifferent")["estimate"]), 6)
        self.assertEqual({float(r["denominator"]) for r in rows if r["panel"] == "Cell 2 shift tails"}, {4})

    def test_attrition_counts_each_stage_and_leaves_a_missing_stage_empty(self):
        rows = [r for r in table(self.out, "exploratory-recipient-readiness") if r["model"] == MODELS[0] and r["panel"] == "train and validation supply"]
        self.assertEqual([float(pick(rows, group=s, metric="recipients")["estimate"]) for s in figures.STAGES], [18, 6, 6, 4, 3])
        self.assertEqual(float(pick(rows, group=figures.STAGES[4], metric="donors")["estimate"]), 2)
        stages = figures.attrition(self.root/"nothing-here", MODELS[0], .1)["stages"]
        self.assertEqual({n for counts in stages.values() for n in counts.values()}, {None})

    def test_unfinished_pairs_still_show_where_recipients_were_lost(self):
        root = self.root/"stopped"
        job = root/f"artifacts/job1/{MODELS[1]}"
        write_json(job/"pair-inputs/recipients.json", [{"split": "train", "problem_id": "x"}])
        write_json(job/"pairs/supply.json", {"cell2-train": {"status": "INSUFFICIENT", "available": 0, "available_recipient_problems": 0}})
        out = self.root/"stopped-figures"
        self.assertRegex(self.run_tool([str(self.exports), "--output", str(out), "--job1-root", str(root)]), "WRITTEN +exploratory-recipient-readiness")
        rows = [r for r in table(out, "exploratory-recipient-readiness") if r["panel"] == "train and validation supply" and r["metric"] == "recipients"]
        self.assertEqual([r["estimate"] for r in rows], ["", "1", "0", "", ""])

    def test_menu_answers_are_split_into_amount_and_letter_followers(self):
        rows = [r for r in table(self.out, "exploratory-grid-coverage") if r["model"] == MODELS[0] and r["slice"] == "profile, afriat"]
        # Menus 0 and 4 keep the letter, 1 keeps the amount, 2 is the middle option, 3 keeps neither.
        self.assertEqual([float(pick(rows, panel="list reversal", group=g)["numerator"]) for g in figures.MENU_COLORS], [1, 2, 1, 1])
        self.assertEqual([float(pick(rows, panel="list reversal", group=g)["estimate"]) for g in ("amount moved", "letter moved")], [7/5, 1])
        columns = figures.menu_columns(menu_rows("profile"))
        first_step = figures.subset(columns, kind="seu")
        self.assertEqual((first_step["offered"].tolist(), first_step["option"].tolist(), first_step["letter"].tolist()), ([3, 3], [1, 1], [1, 1]))
        self.assertAlmostEqual(first_step["top"][0], .7)
        broken = menu_rows("profile")[:1]
        with self.assertRaisesRegex(ValueError, "declared grid"):
            figures.menu_columns([{**broken[0], "probabilities": [.6, .1]}])

    def test_logit_gap_bands_count_the_known_gaps(self):
        rows = [r for r in table(self.out, "exploratory-logit-gaps") if r["model"] == MODELS[0] and r["slice"] == "gain, canonical" and r["panel"] == "absolute gap"]
        # Gaps are 2.25, .75, .25 and -1.25, three times each; the cutoff is 1.5.
        self.assertEqual({r["group"]: float(r["numerator"]) for r in rows}, {"tie": 0, "up to 1.5": 9, "1.5 to 3": 3, "3 to 6": 0, "over 6": 0})

    def test_profile_tests_are_oriented_as_passes_and_graded_scores_stay_out(self):
        rows = [r for r in table(self.out, "exploratory-coherence") if r["model"] == MODELS[1]]
        self.assertEqual(float(pick(rows, panel="axiom tests", group="GARP")["estimate"]), .5)
        self.assertEqual(float(pick(rows, panel="axiom tests", group="dominance")["estimate"]), .75)
        self.assertEqual({r["group"] for r in rows if r["panel"] == "axiom tests"}, {"GARP", "dominance"})
        self.assertEqual(float(pick(rows, panel="graded indices", group="seu")["estimate"]), .8)
        self.assertEqual(float(pick(rows, panel="coverage", metric="incomplete results")["numerator"]), 1)
        self.assertEqual(float(pick(rows, panel="history", group="")["ci_low"]), -.1)
        self.assertEqual({r["group"]: r["note"] for r in rows if r["panel"] == "instrument acceptance"}, {"afriat": "PASS", "seu": "FAIL"})

    def test_pilot_cross_validation_uses_the_primary_prompts_of_both_halves(self):
        rows = [r for r in table(self.out, "exploratory-behavior-fit") if r["model"] == MODELS[0] and r["panel"] == "pilot cross-validation"]
        against = pick(rows, group="selected utility against priority")
        self.assertEqual((float(against["estimate"]), float(against["denominator"]), float(against["problems"])), (.5, 12, 6))

    def test_decision_table_names_the_next_missing_gate(self):
        rows = {r["model"]: r for r in table(self.out, "exploratory-decision-table")}
        self.assertEqual(rows[MODELS[0]]["scope"], "behavior only: failed C2.coherence")
        self.assertIn("pilot fit", rows[MODELS[0]]["next_action"])
        self.assertEqual(rows[MODELS[1]]["C2.valid_mass"], "missing")
        self.assertEqual([rows[m]["role"] for m in MODELS], ["core", "primary"])
        self.assertEqual([rows[m]["freeze_status"] for m in MODELS], ["candidate, not published: model not in the cohort", "candidate, not published: ELIGIBLE"])
        self.assertEqual([rows[MODELS[1]][k] for k in ("cell2_recipients", "cell2_donors", "cell2_clusters", "c7_planned_clusters", "target_branch")],
                         ["4", "2", "2", "4", "missing"])
        self.assertNotIn(rows[MODELS[0]]["next_action"], rows[MODELS[0]]["outstanding"])

    def test_primary_failure_limits_its_scope_and_other_scopes_come_from_reports(self):
        data, _ = figures.load_bundles([self.exports])
        report = lambda decision, branch: {"decision": decision, "statistic": None, "branch_taken": branch, "file": "fixture.json"}
        out = self.root/"decisions"
        out.mkdir()
        for gate in ("C2.coherence", "C7"):
            figures.decision_table(data, {(MODELS[1], gate): report("FAIL", "x"), (MODELS[1], "C2.mixture"): report("PASS", "scope_claims"),
                                          (MODELS[1], "C2.utility_gate"): report("FAIL", "ev")}, None, out, GATES)
            row, = [r for r in table(out, "exploratory-decision-table") if r["model"] == MODELS[1]]
            self.assertEqual((row["scope"], row["mixture_scope"], row["target_branch"], row["certainty_scope"]),
                             ("behavior only: failed "+gate, "scope_claims", "ev", "missing"))

    def test_rows_outside_the_development_splits_and_altered_exports_are_refused(self):
        rows = choice_rows("pilot", ("gain", "mixed_loss"))
        cases = {"outside the pilot split": rows[:-1]+[{**rows[-1], "split": "test"}],
                 "recorded prompt count": rows+[rows[0]]}
        for number, (message, bad) in enumerate(cases.items()):
            with self.assertRaisesRegex(ValueError, message):
                figures.load_bundles([bundle(self.root/f"bad-{number}", {("pilot", MODELS[0]): bad})])
        with self.assertRaisesRegex(ValueError, "Two bundles"):
            figures.load_bundles([self.exports, self.exports])


class Estimates(unittest.TestCase):
    def test_ties_missing_pairs_and_equal_ev_are_kept_apart(self):
        rows = choice_rows("pilot", ("gain",), choose=lambda n, first, letter: 0. if n == 0 and first else 1.)
        pairs = figures.order_pairs(figures.choice_columns(rows[1:]))
        self.assertEqual((pairs["unmatched"], len(pairs["problem"])), (1, 5))
        pairs = figures.order_pairs(figures.choice_columns(rows))
        self.assertEqual({k: int(v.sum()) for k, v in figures.pair_categories(pairs).items() if v.any()}, {"A in both": 5, "tie in either": 1})
        with self.assertRaisesRegex(ValueError, "Duplicate presentation"):
            figures.order_pairs(figures.choice_columns(rows+[rows[0]]))

    def test_ev_bins_put_edges_nearer_zero(self):
        labels = [figures.EV_BINS[i] for i in figures.ev_bin(np.array([-21, -20, -5, 0, 5, 5.1, 20, 21]))]
        self.assertEqual(labels, ["< -20", "-20 to -10", "-5 to 0", "0", "0 to 5", "5 to 10", "10 to 20", "> 20"])

    def test_model_contrasts_share_problem_draws(self):
        boot = figures.Bootstrap(200, 1)
        problems = np.arange(20)
        low = boot.ratio(problems, problems % 3 == 0)
        high = boot.ratio(problems, (problems % 3 == 0)+.25)
        contrast = boot.difference(high, low)
        np.testing.assert_allclose([contrast[k] for k in ("estimate", "ci_low", "ci_high")], .25)
        self.assertIsNone(boot.ratio(problems, problems, np.zeros(20))["estimate"])


if __name__ == "__main__":
    unittest.main()

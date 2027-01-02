# Wiring: Runs the shipped freeze configs through scripts/step03_freeze.py actions in an isolated root of
# synthetic artifacts via unittest discovery. No repository freeze and no scientific PASS.
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from copy import deepcopy
import re
import shutil
import tempfile
import unittest
from unittest import mock

import yaml

from econ_interp.shared.io import digest, file_hash, read_json, write_json, write_parquet
from econ_interp.stage0 import runner
from econ_interp.stage0.profile.power import check_families
from econ_interp.stage0.stimuli import fixed_chance
from econ_interp.stage0.stimuli.pairs import DIGIT_RULE
from econ_mechanistic.shared.policy import REQUIRED, produce_transition

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT/"job1-config/cohort-freeze.yaml").read_text())
SELECTIONS = yaml.safe_load((ROOT/"job1-config/shared/freeze-selections.yaml").read_text())
SPEC = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
GATES = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
MODELS = SPEC["coverage"]["models"]
RULES = "decisions/USER-2027-01-01-job3-freeze-rules.yaml"
PRIMARY, SECONDARY, GEMMA = MODELS
STEPS = ("pilot-fit", "train-fit", "evaluate", "mixture", "certainty", "pair-inputs", "pairs", "analysis-clusters", "power", "fit-recovery",
         "split", "profile-evaluate", "close-call-repair")


def report(gate, evidence, model=None, decision="PASS", branch="fixture_branch"):
    return dict(gate_id=gate, step=2, model=model, analysis="primary", inputs_sha256=digest(evidence), statistic=1., ci95=None,
                threshold={}, permuted_p95=None, decision=decision, branch_taken=branch,
                timestamp="2026-12-25T00:00:00Z", git_commit="isolated-assembly-test")


def afriat_acceptance(policy=SPEC):
    """The smallest evidence that the study's own Afriat acceptance check accepts."""
    result = {"schema_version": 3, "fixture": False, "design_sha256": "d", "scorer_sha256": "s", "policy_sha256": digest(policy),
              "gates_sha256": digest(GATES), "seed_ledger": [1], "datasets": [
                  {"dataset": ["afriat", "fixture", "role", "N", "combined"], "row_ids": ["r"],
                   "random_values": [{"garp": False}]*GATES["profile"]["random_choosers"],
                   "agents": [{"id": "eu", "kind": "eu", "scores": {"garp": True, "ccei": {"value": 1.}}}]}]}
    families = check_families(result, GATES, equality_tolerance=float(SPEC["synthetic_agents"]["equality_tolerance"]))
    return {**result, "families": families}


def isolated(root, *, failed=(), withdraw_transfer=False):
    """Every file the shipped config names, holding synthetic contents. `failed` lists (model, gate) outcomes."""
    for name in ("config", "decisions", "prereg", "job1-config"):
        shutil.copytree(ROOT/name, root/name)
    if withdraw_transfer:
        path = root/RULES
        record = yaml.safe_load(path.read_text())
        record["instructions"]["job3_transfer_pass"]["decision"] = "pending"
        path.write_text(yaml.safe_dump(record))
    for name in ("PLAN.md", "STAGE0_IMPLEMENTATION.md", "AGENTS.md", "requirements.lock"):
        if (ROOT/name).exists():
            shutil.copy(ROOT/name, root/name)
    policy = deepcopy(SPEC)
    policy['analysis']['job2']['pending_study_rules'] = []
    (root/'config/scientific-spec.yaml').write_text(yaml.safe_dump(policy))
    names = {*CONFIG["inputs"], *(p for m in CONFIG["models"].values() for p in m["artifacts"].values())}
    for name in names:
        if name.endswith(".json") and not (root/name).exists():
            write_json(root/name, {"fixture": name})
        elif not (root/name).exists():
            (root/name).parent.mkdir(parents=True, exist_ok=True)
            (root/name).write_text("fixture "+name)
    degradation = {}
    for key, prefix in (("text", "text"), ("arc", "QA")):
        asset = f"fixtures/degradation/{key}.json"
        write_json(root/asset, [])
        settings = policy["analysis"]["degradation"]
        degradation[key] = {part: settings[f"{prefix}_{part}"] for part in ("dataset", "configuration", "split")}
        degradation[key].update(revision="a"*40, files={asset: file_hash(root/asset)})
    for paths in CONFIG["job3_inputs"].values():
        write_json(root/paths["degradation"], {"schema_version": 1, "datasets": degradation})
    for number, model in enumerate(MODELS):
        k1 = f'artifacts/job1/{model}/pairs/whole-line'
        write_parquet(root/k1/'pairs.parquet', [{'id': 'K1-fixture', 'fixture': 'K1 train pair'}])
        authority = policy['analysis']['step7']['whole_line_sites']['authority']
        write_json(root/k1/'manifest.json', {'model': model, 'status': 'CONSTRUCTED', 'digit_rule': DIGIT_RULE,
                   'sha256': file_hash(root/k1/'pairs.parquet'), 'inputs': {authority: file_hash(root/authority)}})
        fit = {"id": "crra-contextual", "fit_splits": ["pilot", "train"], "spec": {"family": "crra", "noise": {"kind": "contextual"}}}
        evidence = {"C2.family": {"selected_id": fit["id"], "model": model}}
        paths = SELECTIONS["models"][model]
        write_json(root/paths["train_fit"]/"selection.json", evidence["C2.family"])
        write_json(root/paths["train_fit"]/"selected.fit.json", fit)
        scope = root/paths["train_fit"]/"fit-scope.json"
        write_json(scope, {"model": model, "risky_only": False})
        evidence["C2.utility_gate"] = {"decision": "PASS", "model": model, "fit_scope_sha256": file_hash(scope),
                                       "selected_fit_sha256": file_hash(root/paths["train_fit"]/"selected.fit.json")}
        write_json(root/paths["evaluation"]/"utility_gate.json", evidence["C2.utility_gate"])
        write_parquet(root/paths["evaluation"]/"behavior_metrics.parquet",
                      [{"id": fit["id"], "log_loss": .5+number/16}, {"id": "ev", "log_loss": .75}])
        bindings = CONFIG['models'][model]['artifacts']
        base = str(Path(bindings['close_call_repair']).parent)
        manifests = {}
        for folder in ('stimuli', 'stimuli-label-swap'):
            write_json(root/base/folder/'prompts.json', [])
            path = root/base/folder/'design_manifest.json'
            write_json(path, {"files": {"prompts.json": file_hash(path.parent/'prompts.json')}})
            manifests[folder] = file_hash(path)
        write_json(root/bindings['close_call_repair'], {"model": model, "stimuli": base+"/stimuli",
                   "swapped_stimuli": base+"/stimuli-label-swap", "manifests": manifests})
        write_json(root/bindings['pair_input_manifest'], {"model": model, "close_call_repair": {
                   "path": bindings['close_call_repair'], "sha256": file_hash(root/bindings['close_call_repair'])},
                   "inputs_sha256": {"stimuli": manifests["stimuli"], "supplement": manifests["stimuli-label-swap"]}})
        method = policy["analysis"]["job2"][fixed_chance.NAME]
        fixed_chance.write_inventories((root/bindings['pair_input_manifest']).parent, model,
                                       {s: ([{}]*n, {}) for s, n in method["counts"].items()}, method)
        write_json(root/bindings['fit_recovery'], {'decision': 'PASS', 'model': model,
                   'spec_sha256': file_hash(root/'config/scientific-spec.yaml'), 'fit_recovery': {'isolated_assembly': {}},
                   'boundary_review': None, 'observed_boundaries': {bindings['fits']: {'parameters': {},
                   'sha256': file_hash(root/bindings['fits'])}}})
        # The declared Step 6 design binds each eligible model's probe inputs into the freeze.
        probe = f"artifacts/job1/{model}/probe-inputs"
        design = {"schema_version": 1, "model": model, "rows": f"{probe}/rows.json", "analysis_clusters": f"{probe}/clusters.json",
                  "fitted": f"{probe}/fitted.json", "geometry_draws": f"{probe}/geometry-draws.json", "inputs": [f"{probe}/masks.json"]}
        for name in (design["rows"], design["analysis_clusters"], design["fitted"], design["geometry_draws"], *design["inputs"]):
            write_json(root/name, {"fixture": name})
        write_json(root/probe/"probe-design.json", design)
        job3 = CONFIG["job3_inputs"][model]
        pair_path = str(Path(job3["design"]).with_name("synthetic-pair.json"))
        write_json(root/pair_path, {"fixture": "formal pair"})
        pair_ref = {"path": pair_path, "file_sha256": file_hash(root/pair_path)}
        write_json(root/job3["design"], {"model": model, "ledger": "s3://fixture/once",
                                         "splits": {split: {"pair": pair_ref} for split in ("validation", "test")}})
        artifact = {"model": model, "design_sha256": file_hash(root/job3["design"]), "inputs": {}, "rows": [{}]}
        write_json(root/job3["heuristics"], {**artifact, "distinct_menus": GATES["stimuli"]["heuristic_diagnostic_min"],
                                            "shortfall": 0, "confounds": {"decision": "PASS"},
                                            "degradation_acceptance": {
                                                "manifest_sha256": file_hash(root/job3["degradation"]),
                                                "wiki_blocks": policy["analysis"]["degradation"]["block_count"],
                                                "arc_rows": 1, "tokenizer_revision": "a"*40}})
        write_json(root/job3["cross_frame"], artifact)
        for gate in sorted(REQUIRED["HUMAN-2"] | {"C3.confounds"}):
            value = evidence.get(gate, {"gate": gate, "model": model})
            write_json(root/f"reports/{model}./{gate}.evidence.json", value)
            decision = "FAIL" if (model, gate) in failed else "PASS"
            write_json(root/f"reports/gates/{model}.{gate}.json",
                       report(gate, value, model, decision, "crra" if gate == "C2.family" else "fixture_branch"))
    acceptance = afriat_acceptance(policy)
    write_json(root/"artifacts/job1-profile/shared-acceptance/synthetic.json", acceptance)
    write_json(root/"reports/profile.power.afriat.evidence.json", acceptance["families"]["afriat"])
    write_json(root/"reports/gates/profile.power.afriat.json", report("profile.power.afriat", acceptance["families"]["afriat"]))
    write_json(root/"reports/benchmark-evidence.json", {"timing": "fixture"})
    write_json(root/"benchmark-output.json", {"status": "TIMING_RECORDED"})
    write_json(root/"benchmark-report.json", report("technical_benchmark", {"timing": "fixture"}))
    produce_transition(root, gate="HUMAN-1", model=None, inputs=["reports/benchmark-evidence.json"], outputs=["benchmark-output.json"],
                       gate_reports=["benchmark-report.json"], evaluation={"decision": "CONTINUE", "branch": "technical_feasibility"},
                       run_directory=root/"human1", run_id="freeze-inputs-fixture")


def freeze(root, action, config=None):
    arguments = ["step03_freeze.py", "--root", str(root), "--action", action, *(["--config", str(root/config)] if config else [])]
    with mock.patch("sys.argv", arguments), redirect_stdout(StringIO()), redirect_stderr(StringIO()) as error:
        return runner.main("freeze"), error.getvalue()


class ShippedConfig(unittest.TestCase):
    def test_lists_every_required_gate_with_its_evidence(self):
        gates = REQUIRED["HUMAN-2"] | {"C3.confounds"}
        expected = {f"reports/gates/{m}.{g}.json" for m in MODELS for g in gates} | {"reports/gates/profile.power.afriat.json"}
        self.assertEqual(set(CONFIG["gate_reports"]), expected)
        self.assertEqual(len(CONFIG["gate_reports"]), len(expected))
        evidence = {f"reports/{m}./{g}.evidence.json" for m in MODELS for g in gates} | {"reports/profile.power.afriat.evidence.json"}
        self.assertLessEqual(evidence, set(CONFIG["inputs"]))
        self.assertEqual(len(CONFIG["inputs"]), len(set(CONFIG["inputs"])))

    def test_artifacts_are_the_outputs_of_the_model_configs(self):
        self.assertEqual(set(CONFIG["models"]), set(MODELS))
        for model, entry in CONFIG["models"].items():
            outputs = {yaml.safe_load((ROOT/f"job1-config/{model}/{s}.yaml").read_text())["output"] for s in STEPS}
            pilot = yaml.safe_load((ROOT/f"job1-config/{model}/pilot-fit.yaml").read_text())
            evaluate = yaml.safe_load((ROOT/f"job1-config/{model}/evaluate.yaml").read_text())
            profile = yaml.safe_load((ROOT/f"job1-config/{model}/profile-evaluate.yaml").read_text())
            scores = {name for c in (pilot, evaluate) for k in ("scores", "swapped_scores") for name in c[k]} | set(profile["scores"])
            outputs |= scores | {SELECTIONS["output"], f"artifacts/job1/{model}/pair-inputs"}
            for kind, name in entry["artifacts"].items():
                self.assertTrue({name, str(Path(name).parent)} & outputs, (model, kind, name))
            for name in scores:
                self.assertIn(name+"/complete.json", entry["artifacts"].values(), model)
            self.assertEqual(set(entry["artifacts"]), set(CONFIG["models"][PRIMARY]["artifacts"]))
            train, evaluation = (yaml.safe_load((ROOT/f"job1-config/{model}/{s}.yaml").read_text())["output"] for s in ("train-fit", "evaluate"))
            self.assertEqual(SELECTIONS["models"][model], {"train_fit": train, "evaluation": evaluation})

    def test_every_stimulus_file_is_listed(self):
        for folder in ("stimuli", "stimuli-label-swap"):
            manifest = ROOT/f"artifacts/{folder}/design_manifest.json"
            if manifest.exists():
                self.assertLessEqual({f"artifacts/{folder}/{n}" for n in read_json(manifest)["files"]}, set(CONFIG["inputs"]))

    def test_all_def_resolutions_are_recorded_with_a_real_source(self):
        self.assertEqual(list(CONFIG["def_resolutions"]), [f"DEF-{i}" for i in range(1, 25)])
        for name, entry in CONFIG["def_resolutions"].items():
            self.assertEqual(set(entry), {"status", "resolution", "source"}, name)
            self.assertIn(entry["status"], {"default", "amended", "superseded"}, name)
            source, _, key = entry["source"].partition("#")
            self.assertTrue((ROOT/source).is_file(), name)
            value = yaml.safe_load((ROOT/source).read_text()) if key else None
            for part in key.split(".") if key else ():
                value = value[part]

    def test_preregistration_names_only_thresholds_that_exist(self):
        text = (ROOT/CONFIG["prereg_text"]).read_text()
        for section in re.findall(r"^\| .*$", text, re.M)+[text]:
            for name in re.findall(r"`([a-z0-9_]+(?:\.[a-z0-9_]+)*)`", section):
                if name.split(".")[0] in GATES:
                    value = GATES
                    for part in name.split("."):
                        self.assertIn(part, value, name)
                        value = value[part]
        for name in re.findall(r"`((?:config|decisions|job1-config)/[^`]+\.[a-z]+)`", text):
            self.assertTrue((ROOT/name).is_file(), name)


class FreezeFlow(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_a_pending_transfer_rule_blocks_the_freeze(self):
        isolated(self.root, withdraw_transfer=True)
        self.assertEqual(freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml"), (0, ""))
        code, error = freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml")
        self.assertEqual(code, 2)
        self.assertIn("awaits approval of: job3_transfer_pass", error)
        self.assertNotIn("job3_k15", error)
        self.assertFalse((self.root/"prereg/frozen_candidate.json").exists())

    def test_selections_prepare_and_finalize_from_the_shipped_configs(self):
        isolated(self.root, failed={(SECONDARY, "C3.confounds")})
        from econ_interp.stage0.gate_scope import LEGACY_ROSTER_GATES, reemit
        for gate in LEGACY_ROSTER_GATES:
            path = self.root/f"reports/gates/{PRIMARY}.{gate}.json"
            write_json(path, {**read_json(path), "analysis": "exploratory"})
        reemit(self.root, PRIMARY)
        self.assertEqual(freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml"), (0, ""))
        output = self.root/SELECTIONS["output"]
        losses = read_json(output/"validation-losses.json")
        self.assertEqual(losses, {m: .5+i/16 for i, m in enumerate(MODELS)})
        record = read_json(output/f"{PRIMARY}.selection.json")
        self.assertEqual((record["model"], record["selected_id"], record["family"], record["noise"]),
                         (PRIMARY, "crra-contextual", "crra", "contextual"))
        self.assertEqual(record["fit"]["sha256"], file_hash(self.root/record["fit"]["path"]))

        # An eligible model needs the Step 6 inputs even when the secondary is ineligible.
        design = self.root/f"artifacts/job1/{PRIMARY}/probe-inputs/probe-design.json"
        kept = design.read_bytes()
        design.unlink()
        (self.root/f"artifacts/job1/{SECONDARY}/probe-inputs/probe-design.json").unlink()
        code, error = freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml")
        self.assertEqual(code, 2)
        self.assertIn(f"{PRIMARY}/probe-inputs/probe-design.json", error)
        self.assertFalse((self.root/"prereg/frozen_candidate.json").exists())
        design.write_bytes(kept)

        self.assertEqual(freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml"), (0, ""))
        candidate = read_json(self.root/"prereg/frozen_candidate.json")
        self.assertIn(f"artifacts/job1/{PRIMARY}/probe-inputs/probe-design.json", candidate["files"])
        self.assertNotIn(f"artifacts/job1/{SECONDARY}/probe-inputs/probe-design.json", candidate["files"])
        self.assertIn(CONFIG["job3_inputs"][PRIMARY]["design"], candidate["files"])
        self.assertNotIn(CONFIG["job3_inputs"][SECONDARY]["design"], candidate["files"])
        self.assertIn("fixtures/degradation/arc.json", candidate["files"])
        self.assertIn(f"reports/gates/{PRIMARY}.C2.family.roster.json", candidate["files"])
        self.assertIn(f"reports/gates/{PRIMARY}.C2.family.json", candidate["files"])
        self.assertIn(CONFIG["models"][PRIMARY]["artifacts"]["close_call_repair"], candidate["files"])
        name = fixed_chance.manifest_path(CONFIG["models"][PRIMARY]["artifacts"]["pair_input_manifest"])
        self.assertIn(str(name.parent/"test.json"), candidate["files"])
        self.assertLessEqual({"config/gates.yaml", "config/stimuli.yaml", "prereg/PREREG.md"}, set(candidate["files"]))
        self.assertEqual(candidate["selections"]["def_resolutions"], CONFIG["def_resolutions"])
        eligibility = candidate["selections"]["eligibility"]
        self.assertEqual((eligibility["primary"], eligibility["replication"]), (PRIMARY, GEMMA))
        self.assertEqual(eligibility["models"][SECONDARY], {"status": "INELIGIBLE", "reason": "confounds"})

        self.assertEqual(freeze(self.root, "finalize"), (0, ""))
        self.assertEqual(read_json(self.root/"decisions/HUMAN-2.json")["decision"], "CONTINUE")
        code, error = freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml")
        self.assertEqual(code, 2)
        self.assertIn("already frozen", error)

    def test_selections_refuse_stale_or_incomplete_results_and_write_nothing(self):
        isolated(self.root)
        paths = SELECTIONS["models"][GEMMA]  # The last model, so earlier ones have already been checked.
        fit = read_json(self.root/paths["train_fit"]/"selected.fit.json")
        cases = [("train_fit", "selected.fit.json", {**fit, "fit_splits": ["pilot"]}, "pilot \\+ train"),
                 ("train_fit", "selected.fit.json", {**fit, "id": "rdu-contextual"}, "differs from the pilot selection"),
                 ("train_fit", "selected.fit.json", {**fit, "spec": {**fit["spec"], "family": "rdu"}}, "recorded family"),
                 ("evaluation", "utility_gate.json", {"decision": "FAIL"}, "C2.utility_gate report .* rerun"),
                 ("evaluation", "behavior_metrics.parquet", [{"id": "ev", "log_loss": .1}], "exactly one finite")]
        for folder, name, value, message in cases:
            path = self.root/paths[folder]/name
            before = path.read_bytes()
            (write_parquet if name.endswith(".parquet") else write_json)(path, value)
            code, error = freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml")
            self.assertEqual(code, 2, message)
            self.assertRegex(error, message)
            self.assertFalse((self.root/SELECTIONS["output"]/"validation-losses.json").exists())
            path.write_bytes(before)

    def test_prepare_refuses_a_missing_gate_report(self):
        isolated(self.root)
        freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml")
        (self.root/f"reports/gates/{GEMMA}.C7.json").unlink()
        code, error = freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml")
        self.assertEqual(code, 2)
        self.assertIn(f"{GEMMA}.C7.json", error)
        self.assertFalse((self.root/"prereg/frozen_candidate.json").exists())

    def test_c7_failure_and_its_old_stop_freeze_with_an_unresolved_causal_headline(self):
        from econ_interp.shared.guards import C7_CONTINUATION

        isolated(self.root, failed={(SECONDARY, "C7")})
        stop = {"gate_id": "C7", "model": SECONDARY, "decision": "STOP", "signed_by": None, "signed_at": None}
        (self.root/f"decisions/NOGO-C7.{SECONDARY}.yaml").write_text(yaml.safe_dump(stop))
        self.assertEqual(freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml"), (0, ""))
        self.assertEqual(freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml"), (0, ""))
        self.assertEqual(freeze(self.root, "finalize"), (0, ""))
        frozen = read_json(self.root/"prereg/frozen.json")
        self.assertIn(C7_CONTINUATION, frozen["files"])
        entry = frozen["selections"]["eligibility"]["models"][SECONDARY]
        self.assertEqual((entry["status"], entry["causal_headline"]), ("ELIGIBLE", "unresolved_C7_failed"))
        self.assertEqual(read_json(self.root/"decisions/HUMAN-2.json")["decision"], "CONTINUE")

    def test_primary_screening_failure_closes_its_branch_without_a_final_fit(self):
        isolated(self.root, failed={(PRIMARY, "C2.valid_mass")})
        for gate in (REQUIRED["HUMAN-2"] | {"C3.confounds"}) - {"C2.valid_mass"}:
            (self.root/f"reports/gates/{PRIMARY}.{gate}.json").unlink()
            (self.root/f"reports/{PRIMARY}./{gate}.evidence.json").unlink()
        (self.root/SELECTIONS["models"][PRIMARY]["train_fit"]/"selected.fit.json").unlink()

        self.assertEqual(freeze(self.root, "selections", "job1-config/shared/freeze-selections.yaml"), (0, ""))
        self.assertEqual(freeze(self.root, "prepare", "job1-config/cohort-freeze.yaml"), (0, ""))
        self.assertEqual(freeze(self.root, "finalize"), (0, ""))
        selection = read_json(self.root/"prereg/frozen.json")["selections"]["eligibility"]
        self.assertEqual(selection["primary"], PRIMARY)
        self.assertEqual(selection["models"][PRIMARY], {"status": "INELIGIBLE", "reason": "valid_mass"})
        self.assertEqual(selection["models"][GEMMA]["status"], "ELIGIBLE")


if __name__ == "__main__":
    unittest.main()

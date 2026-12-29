from copy import deepcopy
from pathlib import Path
import unittest
import tempfile
import yaml

from econ_interp.shared.guards import Blocked, execution_scope, no_go
from econ_mechanistic.shared.branches import cohort, stage


class Branches(unittest.TestCase):
    def policy(self):
        return yaml.safe_load((Path(__file__).parents[1]/'config/scientific-spec.yaml').read_text())

    def report(self,model,gate,decision='PASS',statistic=1):
        return dict(gate_id=gate,step=0,model=model,analysis='primary',inputs_sha256='fixture',statistic=statistic,
                    ci95=None,threshold={},permuted_p95=None,decision=decision,branch_taken='fixture',timestamp='fixture',git_commit='fixture')

    def reports(self,policy):
        return [self.report(m,g) for m in policy['coverage']['models'] for g in
                ('C2.valid_mass','C2.coherence','C2.family','C2.mixture','C2.certainty','C2.utility_gate','C3','C7','C3.confounds')]

    def test_three_model_EV_branch_and_designated_replication(self):
        p=self.policy();reports=self.reports(p);primary=p['coverage']['main_primary_candidate']
        for r in reports:
            if r['model']==primary and r['gate_id']=='C2.utility_gate':r['decision']='FAIL'
        losses={'gemma-2-9b-it':.2}
        result=cohort(reports,p,losses)
        self.assertEqual(result['models'][primary]['target_branch'],'ev')
        self.assertEqual(result['replication'],'gemma-2-9b-it')
        self.assertEqual(len(result['models']),3)
        reports[-1]['decision']='UNRESOLVED'
        with self.assertRaises(Blocked):cohort(reports,p,losses)

    def test_primary_remains_fixed_when_all_models_fail_coherence(self):
        p = self.policy()
        reports = self.reports(p)
        for report in reports:
            if report["gate_id"] == "C2.coherence":
                report.update(decision="FAIL", statistic=.9)
        result = cohort(reports, p, {})
        self.assertEqual(result["primary"], p["coverage"]["main_primary_candidate"])
        self.assertEqual(result["headline_branch"], "primary_ineligible")
        self.assertEqual(result["decision"], "TERMINAL")

    def test_c7_failure_continues_with_an_unresolved_causal_headline(self):
        p = self.policy()
        losses = {"gemma-2-9b-it": .2}
        primary = p["coverage"]["main_primary_candidate"]
        for model, headline in (("exploratory-qwen3-32b", "eligible"), (primary, "primary_causal_headline_unresolved")):
            reports = self.reports(p)
            power = next(r for r in reports if r["model"] == model and r["gate_id"] == "C7")
            power["decision"] = "FAIL"
            result = cohort(reports, p, losses)
            entry = result["models"][model]
            self.assertEqual((entry["status"], entry["causal_headline"]), ("ELIGIBLE", "unresolved_C7_failed"))
            self.assertEqual(result["headline_branch"], headline)
            self.assertEqual(["causal_headline" in e for m, e in result["models"].items() if m != model], [False, False])
            power["decision"] = "UNRESOLVED"
            with self.assertRaises(Blocked):
                cohort(reports, p, losses)
            with self.assertRaises(Blocked):
                cohort([r for r in reports if r is not power], p, losses)
            power["decision"] = "FAIL"
            next(r for r in reports if r["model"] == model and r["gate_id"] == "C3")["decision"] = "FAIL"
            with self.assertRaises(Blocked):
                cohort(reports, p, losses)

    def test_recorded_amendment_clears_only_cohort_c7_stops(self):
        from econ_interp.shared.guards import C7_CONTINUATION, c7_continuation

        root = Path(__file__).parents[1]
        self.assertEqual(c7_continuation(root), set(self.policy()["coverage"]["models"]))
        def stopped(name, record, *, amended=True):
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory)
                (target/"decisions").mkdir()
                if amended:
                    (target/C7_CONTINUATION).write_bytes((root/C7_CONTINUATION).read_bytes())
                (target/"decisions"/name).write_text(yaml.safe_dump(record))
                try:
                    for scope in (("HUMAN-2", None), ("job2.step04", "exploratory-qwen3-32b")):
                        with execution_scope(*scope):
                            no_go(target)
                except Blocked:
                    return True
                return False
        record = {"gate_id": "C7", "model": "exploratory-qwen3-32b", "decision": "STOP", "signed_by": None}
        name = "NOGO-C7.exploratory-qwen3-32b.yaml"
        self.assertFalse(stopped(name, record))
        self.assertTrue(stopped(name, record, amended=False))
        self.assertTrue(stopped("NOGO-C7.yaml", {**record, "model": None}))
        self.assertTrue(stopped("NOGO-C7.qwen2.5-3b-instruct.yaml", {**record, "model": "qwen2.5-3b-instruct"}))
        self.assertTrue(stopped("NOGO-C3.exploratory-qwen3-32b.yaml", {**record, "gate_id": "C3"}))

    def test_power_step_records_the_failure_and_stops_only_outside_the_amendment(self):
        from unittest.mock import patch
        from econ_interp.shared.io import read_json, write_json
        from econ_interp.stage0 import runner

        package = Path(__file__).parents[1]
        gates = yaml.safe_load((package/"config/gates.yaml").read_text())
        measured = {"decision": "FAIL", "results": [{"power": .254}]}
        for model, branch in (("exploratory-qwen3-32b", "causal_headline_unresolved"),
                              ("qwen2.5-3b-instruct", "redesign_before_freeze")):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory).resolve()
                for folder in ("config", "decisions"):
                    __import__("shutil").copytree(package/folder, root/folder)
                write_json(root/"in.json", [])
                config = {"pilot_pairs": "in.json", "uncertainty_shifts": "in.json", "cluster_layout": "in.json",
                          "simulation_method": "m", "output": "power.json", "model": model, "seed": 1, "simulations": 2,
                          "bootstrap_repetitions": 2}
                with patch("econ_interp.stage0.power.simulate", return_value=dict(measured)):
                    if branch == "causal_headline_unresolved":
                        self.assertEqual(runner.power(root, config, gates)["decision"], "FAIL")
                    else:
                        with self.assertRaisesRegex(Blocked, "do not widen"):
                            runner.power(root, config, gates)
                report = read_json(root/f"reports/gates/{model}.C7.json")
                self.assertEqual((report["decision"], report["branch_taken"]), ("FAIL", branch))
                self.assertEqual((root/f"decisions/NOGO-C7.{model}.yaml").exists(), branch == "redesign_before_freeze")

    def test_without_d73_unrepaired_failure_blocks_and_exhausted_repair_is_per_model(self):
        p = self.policy()
        del p["coverage"]["c7_failure"]
        reports = self.reports(p)
        primary = p["coverage"]["main_primary_candidate"]
        other = "exploratory-qwen3-32b"
        losses = {"gemma-2-9b-it": .2}
        power = next(r for r in reports if r["model"] == other and r["gate_id"] == "C7")
        power["decision"] = "FAIL"
        with self.assertRaises(Blocked):
            cohort(reports, p, losses)
        power["branch_taken"] = "repairs_exhausted"
        result = cohort(reports, p, losses)
        self.assertEqual(result["models"][other], {"status": "INELIGIBLE", "reason": "C7"})
        self.assertEqual(result["models"][primary]["status"], "ELIGIBLE")
        for report in reports:
            if report["model"] == primary and report["gate_id"] == "C3":
                report.update(decision="FAIL", branch_taken="repairs_exhausted")
        result = cohort(reports, p, losses)
        self.assertEqual(result["headline_branch"], "primary_ineligible")
        self.assertEqual(result["decision"], "CONTINUE")

    def test_confound_failure_is_model_specific(self):
        policy = self.policy()
        primary, secondary, replication = policy['coverage']['models']
        reports = self.reports(policy)
        next(r for r in reports if r['model'] == secondary and r['gate_id'] == 'C3.confounds')['decision'] = 'FAIL'
        result = cohort(reports, policy, {replication: .2})
        self.assertEqual(result['models'][secondary], {'status': 'INELIGIBLE', 'reason': 'confounds'})
        self.assertEqual(result['models'][primary]['status'], 'ELIGIBLE')
        self.assertEqual(result['models'][replication]['status'], 'ELIGIBLE')
        with tempfile.TemporaryDirectory() as directory:
            from econ_interp.stage0.runner import stop

            root = Path(directory)
            with self.assertRaises(Blocked):
                stop(root, 'C3.confounds', 'fixture', model=secondary)
            with execution_scope('HUMAN-2'):
                no_go(root)
            with execution_scope('HUMAN-3', primary):
                no_go(root)
            with execution_scope('HUMAN-3', secondary), self.assertRaises(Blocked):
                no_go(root)

    def test_prescribed_terminal_branches_and_ambiguous_winner(self):
        result=stage('HUMAN-3','m',[self.report('m','C2.localization','FAIL')])
        self.assertEqual(result['branch'],'behavioral_only')
        self.assertEqual(stage('HUMAN-5','m',[self.report('m','C6','FAIL')])['decision'],'TERMINAL')
        with self.assertRaises(Blocked):stage('HUMAN-4','m',[self.report('m','C1.winner','UNRESOLVED')])
        with self.assertRaises(Blocked):stage('HUMAN-4','m',[self.report('m','C1.winner')])

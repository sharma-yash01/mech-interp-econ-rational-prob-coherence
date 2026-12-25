from copy import deepcopy
from pathlib import Path
import unittest
import yaml

from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.branches import cohort, stage


class Branches(unittest.TestCase):
    def policy(self):
        return yaml.safe_load((Path(__file__).parents[1]/'config/scientific-spec.yaml').read_text())

    def report(self,model,gate,decision='PASS',statistic=1):
        return dict(gate_id=gate,step=0,model=model,analysis='primary',inputs_sha256='fixture',statistic=statistic,
                    ci95=None,threshold={},permuted_p95=None,decision=decision,branch_taken='fixture',timestamp='fixture',git_commit='fixture')

    def reports(self,policy):
        return [self.report(m,g) for m in policy['coverage']['models'] for g in
                ('C2.valid_mass','C2.coherence','C2.family','C2.mixture','C2.certainty','C2.utility_gate','C3','C7')]

    def test_six_model_EV_branch_and_replication_rank(self):
        p=self.policy();reports=self.reports(p);primary=p['coverage']['main_primary_candidate']
        for r in reports:
            if r['model']==primary and r['gate_id']=='C2.utility_gate':r['decision']='FAIL'
        losses={'gemma-2-9b-it':.2,'llama-3.1-8b-instruct':.3}
        result=cohort(reports,p,losses)
        self.assertEqual(result['models'][primary]['target_branch'],'ev')
        self.assertEqual(result['replication'],'gemma-2-9b-it')
        self.assertEqual(len(result['models']),6)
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
        self.assertEqual(result["headline_branch"], "Y1_failed_primary_ineligible")
        self.assertEqual(result["decision"], "TERMINAL")

    def test_unrepaired_failure_blocks_and_exhausted_repair_is_per_model(self):
        p = self.policy()
        reports = self.reports(p)
        primary = p["coverage"]["main_primary_candidate"]
        other = p["coverage"]["models"][0]
        losses = {"gemma-2-9b-it": .2, "llama-3.1-8b-instruct": .3}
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
        self.assertEqual(result["headline_branch"], "Y1_failed_primary_ineligible")
        self.assertEqual(result["decision"], "CONTINUE")

    def test_prescribed_terminal_branches_and_ambiguous_winner(self):
        result=stage('HUMAN-3','m',[self.report('m','C2.localization','FAIL')])
        self.assertEqual(result['branch'],'behavioral_only')
        self.assertEqual(stage('HUMAN-5','m',[self.report('m','C6','FAIL')])['decision'],'TERMINAL')
        with self.assertRaises(Blocked):stage('HUMAN-4','m',[self.report('m','C1.winner','UNRESOLVED')])
        with self.assertRaises(Blocked):stage('HUMAN-4','m',[self.report('m','C1.winner')])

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

    def test_unrepaired_failure_blocks_and_exhausted_repair_is_per_model(self):
        p = self.policy()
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

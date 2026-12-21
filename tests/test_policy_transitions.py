from pathlib import Path
import tempfile
import unittest

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, no_go, execution_scope, decision
from econ_interp.shared.io import digest, file_hash, write_json, read_json
from econ_mechanistic.shared.policy import produce_transition, validate_transition


class Transitions(unittest.TestCase):
    def setup(self, root):
        policy = {'authority': 'decisions/authority.yaml', 'automation': {'authorized_checkpoints': ['HUMAN-1'], 'execution_amendment': 'decisions/amendment.yaml'}}
        write_json(root/'config/scientific-spec.yaml', policy)
        write_json(root/'decisions/authority.yaml', {'instructions': {'automation_authority': 'accepted_for_HUMAN_1_through_5'}})
        write_json(root/'decisions/amendment.yaml', {'kind': 'test_authority'})
        write_json(root/'config/gates.yaml', {})
        evidence = {'resources': {'GPU memory': {'measured': 10, 'capacity': 20, 'unit': 'bytes'}}}
        write_json(root/'evidence.json', evidence)
        write_json(root/'output.json', {'status': 'TIMING_RECORDED'})
        report = dict(gate_id='technical_benchmark', step=0, model=None, analysis='primary',
                      inputs_sha256=digest(evidence), statistic=10, ci95=None, threshold={}, permuted_p95=None,
                      decision='PASS', branch_taken='technical_feasibility', timestamp='2026-12-10T00:00:00Z', git_commit='isolated-validator-test')
        write_json(root/'report.json', report)
        return dict(gate='HUMAN-1', model=None, inputs=['evidence.json'], outputs=['output.json'], gate_reports=['report.json'],
                    evaluation={'decision': 'CONTINUE', 'branch': 'technical_feasibility'}, run_directory=root/'run', run_id='isolated-validator-test')

    def test_producer_review_idempotence_and_guard_integration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); args = self.setup(root)
            result = produce_transition(root, **args)
            self.assertEqual(produce_transition(root, **args), result)
            self.assertTrue(Path(result['review']['markdown']).is_file())
            self.assertEqual(decision(root, 'HUMAN-1')['evaluation'], args['evaluation'])
            write_json(root/'evidence.json', {'changed': True})
            with self.assertRaises(Blocked):
                decision(root, 'HUMAN-1')

    def test_failed_or_fixture_evidence_never_publishes_transition(self):
        for change in ({'decision': 'FAIL'}, {'timestamp': 'fixture'}, {'analysis': 'secondary'}):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder); args = self.setup(root)
                write_json(root/'report.json', {**read_json(root/'report.json'), **change})
                with self.assertRaises(Blocked):
                    produce_transition(root, **args)
                self.assertFalse((root/'decisions/HUMAN-1.json').exists())

    def test_profile_stop_is_scoped_but_unknown_stops_fail_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            stop = {'gate_id': 'profile.power', 'decision': 'STOP', 'affected': ['profile_scoring', 'coherence_prerequisite', 'cohort_freeze']}
            write_json(root/'decisions/NOGO-profile.power.yaml', stop)
            with execution_scope('behavior.pilot-fit'):
                no_go(root)
                # An enclosing independent-operation scope cannot authorize a
                # checkpoint whose scientific dependencies are stopped.
                with self.assertRaises(Blocked):
                    decision(root, 'HUMAN-2')
            for scope in ('profile.evaluate', 'freeze.prepare', 'localize'):
                with execution_scope(scope), self.assertRaises(Blocked):
                    no_go(root)
            write_json(root/'decisions/NOGO-unknown.yaml', {'decision': 'STOP'})
            with execution_scope('behavior.pilot-fit'), self.assertRaises(Blocked):
                no_go(root)

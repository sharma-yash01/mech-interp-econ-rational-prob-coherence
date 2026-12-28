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

    def test_model_scoped_stage1_stop_never_crashes_and_keeps_checkpoint_boundaries(self):
        stopped, other = 'qwen2.5-1.5b-instruct', 'qwen2.5-7b-instruct'
        for gate in ('C2.localization', 'C2.routing'):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                (root/'decisions').mkdir()
                write_json(root/f'decisions/NOGO-{gate}.{stopped}.yaml',
                           {'gate_id': gate, 'model': stopped, 'decision': 'STOP'})
                # Regression: the first guarded call after a model-scoped stop
                # raised UnboundLocalError instead of evaluating the scope.
                for step in ('job2.step04', 'job2.step05', 'job2.step06', 'HUMAN-3'):
                    with execution_scope(step, other):
                        no_go(root)
                    with execution_scope(step, stopped), self.assertRaisesRegex(Blocked, 'Unresolved stop'):
                        no_go(root)
                # The Stage 1 stop postdates HUMAN-1 and HUMAN-2, so validating
                # those predecessors for another model's HUMAN-3 is unaffected.
                for checkpoint in ('HUMAN-1', 'HUMAN-2'):
                    with execution_scope(checkpoint, None):
                        no_go(root)
                    with self.assertRaisesRegex(Blocked, 'Missing signed'):
                        decision(root, checkpoint)
                with self.assertRaisesRegex(Blocked, 'Unresolved stop'):
                    decision(root, 'HUMAN-3', stopped)
                with self.assertRaisesRegex(Blocked, 'Missing signed'):
                    decision(root, 'HUMAN-3', other)
                # Without a declared scope, every stop is global.
                with self.assertRaisesRegex(Blocked, 'Unresolved stop'):
                    no_go(root)
                # A signed RESUME reopens the branch.
                write_json(root/f'decisions/NOGO-{gate}.{stopped}.yaml',
                           {'gate_id': gate, 'model': stopped, 'decision': 'RESUME',
                            'signed_by': 'operator', 'signed_at': '2026-12-26T00:00:00Z'})
                with execution_scope('job2.step04', stopped):
                    no_go(root)

    def test_global_or_misnamed_stops_block_every_scope(self):
        model = 'qwen2.5-7b-instruct'
        records = {'NOGO-C2.localization.yaml': {'gate_id': 'C2.localization', 'model': model, 'decision': 'STOP'},
                   f'NOGO-C3.{model}.yaml': {'gate_id': 'C3', 'decision': 'STOP'},
                   f'NOGO-C2.routing.{model}.yaml': {'gate_id': 'C2.routing', 'model': 'gemma-2-9b-it', 'decision': 'STOP'},
                   'NOGO-C7.yaml': {'gate_id': 'C7', 'decision': 'STOP'}}
        for name, record in records.items():
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                write_json(root/'decisions'/name, record)
                for scope, scoped_model in (('job2.step04', 'gemma-2-9b-it'), ('HUMAN-2', None),
                                            ('pairs.build', 'qwen2.5-3b-instruct'), ('HUMAN-3', model)):
                    with execution_scope(scope, scoped_model), self.assertRaisesRegex(Blocked, 'Unresolved stop'):
                        no_go(root)

    def test_model_scoped_stage0_stop_blocks_only_its_model(self):
        stopped = 'qwen2.5-3b-instruct'
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root/f'decisions/NOGO-C7.{stopped}.yaml', {'gate_id': 'C7', 'model': stopped, 'decision': 'STOP'})
            with execution_scope('pairs.build', 'gemma-2-9b-it'):
                no_go(root)
            with execution_scope('pairs.build', stopped), self.assertRaises(Blocked):
                no_go(root)
            # The cohort freeze still needs a human continuation for this stop.
            with execution_scope('HUMAN-2', None), self.assertRaises(Blocked):
                no_go(root)

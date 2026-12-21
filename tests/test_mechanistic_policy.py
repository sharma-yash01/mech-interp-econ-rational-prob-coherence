from pathlib import Path
import tempfile
import unittest

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, write_json
from econ_mechanistic.shared.policy import validate_transition
from econ_mechanistic.shared.causal_reporting import summarize
from econ_mechanistic.stage2a.selection import select_target


class PolicyTests(unittest.TestCase):
    def packet(self, root):
        policy = {'authority': 'decisions/authority.yaml', 'automation': {'authorized_checkpoints': ['HUMAN-1']}}
        authority = {'instructions': {'automation_authority': 'accepted_for_HUMAN_1_through_5'}}
        write_json(root/'config/scientific-spec.yaml', policy)
        write_json(root/'decisions/authority.yaml', authority)
        evidence = {'measured_cost': 1}
        write_json(root/'evidence.json', evidence)
        write_json(root/'output.json', {'branch': 'full'})
        report = {'gate_id': 'budget', 'step': 0, 'model': None, 'analysis': 'primary',
                  'inputs_sha256': digest(evidence), 'statistic': 1., 'ci95': None, 'threshold': {},
                  'permuted_p95': None, 'decision': 'PASS', 'branch_taken': 'full',
                  'timestamp': 'fixture', 'git_commit': 'fixture'}
        write_json(root/'report.json', report)
        return {'schema_version': 1, 'kind': 'evidence_bound_policy_transition', 'fixture': False,
                'decision': 'CONTINUE', 'gate_id': 'HUMAN-1', 'model': None,
                'policy_sha256': file_hash(root/'config/scientific-spec.yaml'),
                'authority_sha256': file_hash(root/'decisions/authority.yaml'),
                'inputs': {'evidence.json': file_hash(root/'evidence.json')},
                'outputs': {'output.json': file_hash(root/'output.json')},
                'gate_reports': {'report.json': file_hash(root/'report.json')}}

    def test_artifact_binding_and_fixture_rejection(self):
        # Synthetic packets exercise validator mechanics only, not a real transition.
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); packet = self.packet(root)
            validate_transition(root, packet, gate='HUMAN-1', model=None)
            with self.assertRaises(Blocked):
                validate_transition(root, {**packet, 'fixture': True}, gate='HUMAN-1', model=None)
            write_json(root/'evidence.json', {'changed': True})
            with self.assertRaises(Blocked):
                validate_transition(root, packet, gate='HUMAN-1', model=None)

    def test_secondary_or_unresolved_cannot_authorize(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); packet = self.packet(root)
            from econ_interp.shared.io import read_json
            report = read_json(root/'report.json')
            for analysis, decision in [('secondary', 'PASS'), ('primary', 'UNRESOLVED')]:
                write_json(root/'report.json', {**report, 'analysis': analysis, 'decision': decision})
                packet['gate_reports']['report.json'] = file_hash(root/'report.json')
                with self.assertRaises(Blocked):
                    validate_transition(root, packet, gate='HUMAN-1', model=None)

    def test_causal_summary_requires_controls_and_handles_zero_reference(self):
        rows = [{'cluster_id': str(i), 'b_type': 'sure', 'model_revision': 'm',
                 'baseline_gap': 1., 'patched_gap': 1.5, 'input_swap_gap': 1.} for i in range(4)]
        with self.assertRaises(Blocked):
            summarize(rows, permuted_statistics=[], random_statistics=[0], degradation={'decision': 'PASS'},
                      repetitions=10, seed=1, stratify=True)
        result = summarize(rows, permuted_statistics=[0, .1], random_statistics=[0],
                           degradation={'decision': 'PASS'}, repetitions=10, seed=1, stratify=True)
        self.assertIsNone(result['input_swap_fraction'])
        self.assertFalse(result['scientific_pass'])

    def test_finalist_ties_and_test_contamination(self):
        rows = [{'cluster_id': str(i), 'split': 'validation', 'b_type': 'sure'} for i in range(4)]
        gates = {'das': {'story_consistent_min_share': .6, 'finalist_paired_ci_level': .95},
                 'bootstrap': {'gate_B': 10}}
        predictions = {'utility': [[.5]*4]*3, 'ev': [[.5]*4]*3}
        story = {'utility': [True]*4, 'ev': [True]*4}
        self.assertEqual(select_target(rows, predictions, story, gates=gates, seed=1)['decision'], 'UNRESOLVED')
        with self.assertRaises(Blocked):
            select_target([{**r, 'split': 'test'} for r in rows], predictions, story, gates=gates, seed=1)

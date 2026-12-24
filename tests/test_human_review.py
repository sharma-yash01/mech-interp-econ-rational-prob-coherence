from pathlib import Path
import shutil
import tempfile
import unittest

from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.reports.review import measurements, disposition, write_review, copy_stop_reviews, criterion

ROOT = Path(__file__).parents[1]


def report(gate, evidence, **kw):
    return dict(gate_id=gate, step=2, model=None, analysis='primary', inputs_sha256=digest(evidence),
                statistic=kw.get('statistic'), ci95=kw.get('ci95'), threshold={}, permuted_p95=kw.get('permuted_p95'),
                decision=kw.get('decision', 'FAIL'), branch_taken='fixture finding', timestamp='fixture', git_commit='fixture')


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.gates = parse_data((ROOT/'config/gates.yaml').read_bytes())

    def test_actual_diagnostic_review_is_not_new_scoring(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/'historical'
            stop_path = Path('decisions/NOGO-profile.power.yaml')
            stop = read_json(ROOT/stop_path)
            stop.update(decision='STOP', signed_by=None, signed_at=None)
            (root/stop_path).parent.mkdir(parents=True)
            write_json(root/stop_path, stop)
            for name in ('config/gates.yaml', 'reports/gates/profile.power.json', stop['evidence']):
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, root/name)
            result = copy_stop_reviews(root, run={'directory': folder, 'run_id': 'historical-diagnostic', 'fixture': False})
            packets = [read_json(r['packet']) for r in result]
            packet = next(p for p in packets if p['report']['gate_id'] == 'profile.power')
            self.assertEqual(packet['human_label'], 'HUMAN-2')
            self.assertEqual(sum(c['status'] == 'BREACHED' for c in packet['criteria']), 3)
            self.assertFalse(packet['execution_authorized'])
            self.assertFalse(packet['evidence']['complete_synthetic_acceptance'])
            self.assertEqual(len(list(Path(folder).glob('reviews/*.md'))), len(result))

    def test_missing_metric_is_not_a_breach_and_tost_is_strict(self):
        self.assertEqual(criterion('missing', None, 'ge', .5, 'fixture')['status'], 'NOT_MEASURED')
        self.assertEqual(criterion('tost', [-.25, .1], 'inside', .25, 'fixture')['status'], 'BREACHED')
        self.assertEqual(criterion('tost', [-.24, .1], 'inside', .25, 'fixture')['status'], 'SATISFIED')

    def test_c3_pair_tail_and_each_degradation_metric(self):
        evidence = {'p95_absolute_aggregate_shift': .02, 'pair_p95_absolute_shift': {'pair': .3}}
        checks = measurements('C3', evidence, report('C3', evidence), self.gates)
        self.assertEqual([c['status'] for c in checks], ['SATISFIED', 'BREACHED'])
        evidence = {'valid_label_mass': .9, 'ppl_rel_increase': .11, 'arc_easy_drop_pts': 3}
        checks = measurements('degradation', evidence, report('degradation', evidence), self.gates)
        self.assertEqual([c['status'] for c in checks], ['BREACHED']*3)

    def test_prescribed_branches_and_unresolved_are_not_no_go(self):
        for gate in ('C2.utility_gate', 'C2.coherence', 'C6'):
            self.assertEqual(disposition(report(gate, {}))[0], 'PRESCRIBED_BRANCH')
        self.assertEqual(disposition(report('C7', {}))[0], 'NO_GO')
        self.assertEqual(disposition(report('C1.winner', {}, decision='UNRESOLVED'))[0], 'UNRESOLVED')

    def test_packet_integrity_unique_gate_filenames_and_idempotence(self):
        with tempfile.TemporaryDirectory() as folder:
            run = {'directory': folder, 'run_id': 'fixture', 'fixture': True}
            evidence = {'p95_absolute_aggregate_shift': .3, 'pair_p95_absolute_shift': {'p': .4}}
            r = report('C3', evidence)
            first = write_review(ROOT, r, evidence, run=run)
            self.assertEqual(first, write_review(ROOT, r, evidence, run=run))
            second = write_review(ROOT, report('C3.confounds', evidence), evidence, run=run)
            self.assertNotEqual(first['markdown'], second['markdown'])
            with self.assertRaisesRegex(ValueError, 'input identity'):
                write_review(ROOT, r, {'different': True}, run=run)
            Path(first['markdown']).write_text('tampered')
            with self.assertRaisesRegex(ValueError, 'collision'):
                write_review(ROOT, r, evidence, run=run)

    def test_uses_sealed_gate_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            payload = {'run_id': 'fixture', 'configuration': {'common': {'gates': self.gates}}}
            sha = digest(payload)
            write_json(Path(folder)/'run-config.json', {'payload': payload, 'snapshot_sha256': sha})
            run = {'directory': folder, 'run_id': 'fixture', 'snapshot_sha256': 'wrong', 'fixture': True}
            with self.assertRaisesRegex(ValueError, 'snapshot identity'):
                write_review(ROOT, report('C7', {}), {}, run=run)
            run['snapshot_sha256'] = sha
            result = write_review(ROOT, report('C7', {}), {}, run=run)
            self.assertEqual(read_json(result['packet'])['gates_sha256'], digest(self.gates))

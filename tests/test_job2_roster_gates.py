from pathlib import Path
import shutil
import tempfile
import unittest

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.stage0.gate_scope import LEGACY_ROSTER_GATES, reemit, resolve_report
from econ_interp.stage0.runner import emit


ROOT = Path(__file__).resolve().parents[1]
PRIMARY = 'exploratory-qwen2.5-72b-instruct'
EXPANSION = 'exploratory-qwen2.5-32b-instruct'


class RosterGateReports(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        shutil.copytree(ROOT/'config', self.root/'config')
        shutil.copytree(ROOT/'decisions', self.root/'decisions')

    def legacy(self):
        for gate in LEGACY_ROSTER_GATES:
            evidence = {'model': PRIMARY, 'gate': gate}
            write_json(self.root/f'reports/{PRIMARY}./{gate}.evidence.json', evidence)
            write_json(self.root/f'reports/gates/{PRIMARY}.{gate}.json',
                       dict(gate_id=gate, step=2, model=PRIMARY, analysis='exploratory', inputs_sha256=digest(evidence),
                            statistic=.1, ci95=None, threshold={}, permuted_p95=None, decision='FAIL',
                            branch_taken='exclude_model', timestamp='original', git_commit='old'))

    def test_emit_uses_roster_membership(self):
        for model, analysis in ((PRIMARY, 'primary'), (EXPANSION, 'exploratory')):
            with self.subTest(model=model):
                report = emit(self.root, 'C2.valid_mass', model, 'PASS', 'eligible', {'model_recorded': model}, {}, step=2)
                self.assertEqual(report['analysis'], analysis)

    def test_reemit_preserves_evidence_and_decision_and_binds_old_report(self):
        self.legacy()
        self.assertEqual(len(reemit(self.root, PRIMARY)['reports']), 3)
        for gate in LEGACY_ROSTER_GATES:
            name = f'reports/gates/{PRIMARY}.{gate}.json'
            updated, bindings = resolve_report(self.root, name)
            old = read_json(self.root/name)
            self.assertEqual(old['analysis'], 'exploratory')
            self.assertEqual(read_json(self.root/updated), {**old, 'analysis': 'primary'})
            self.assertEqual(read_json(self.root/bindings[1])['source_sha256'], file_hash(self.root/name))
        self.assertEqual(len(reemit(self.root, PRIMARY)['reports']), 3)

    def test_changed_evidence_refuses_reemission(self):
        self.legacy()
        write_json(self.root/f'reports/{PRIMARY}./C2.family.evidence.json', {'changed': True})
        with self.assertRaisesRegex(Blocked, 'Screening evidence changed'):
            reemit(self.root, PRIMARY)
        self.assertEqual(list(self.root.glob('reports/gates/*.roster.json')), [])

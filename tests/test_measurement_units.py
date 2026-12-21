from pathlib import Path
import tempfile
import unittest

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_mechanistic.shared.measurements import MeasurementRunner, require_unit


class Units(unittest.TestCase):
    def runner(self, root):
        identity = dict(run_id='fixture', model='tiny', model_revision='tiny', freeze_sha256='freeze',
                        winner_sha256='winner', split_sha256='split', procedure_sha256='procedure', human4_sha256='human4')
        units = [dict(measurement='floor', condition='canonical', control='full_site',
                      instrument_sha256='full', split='test', problem_ids=[str(i)]) for i in range(2)]
        inventory = {'identity': identity, 'units': units}
        return MeasurementRunner(Objects(root/'remote'), identity, inventory, digest(inventory),
                                 maximum_bytes=1<<20, directory=root/'local', authorize=lambda u: None), units

    def test_receipt_reuse_does_not_repeat_forward_and_unexecuted_can_continue(self):
        with tempfile.TemporaryDirectory() as folder:
            runner, units = self.runner(Path(folder)); calls = []
            def forward():
                calls.append(1)
                require_unit({'problem_id': '0', 'split': 'test'}, 'tiny')
                return {'gap': 1.25}
            self.assertEqual(runner.execute(units[0], forward), {'gap': 1.25})
            self.assertEqual(runner.execute(units[0], forward), {'gap': 1.25})
            self.assertEqual(len(calls), 1)
            self.assertEqual(runner.completeness()['status'], 'INCOMPLETE')
            runner.execute(units[1], lambda: {'gap': 2.})
            self.assertEqual(runner.completeness()['status'], 'COMPLETE')
            with self.assertRaises(Blocked):
                require_unit({'problem_id': '0', 'split': 'test'}, 'tiny')

    def test_interruption_and_stale_local_restore_cannot_erase_intent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); runner, units = self.runner(root)
            with self.assertRaisesRegex(RuntimeError, 'lost'):
                runner.execute(units[0], lambda: (_ for _ in ()).throw(RuntimeError('lost')))
            restored, _ = self.runner(root)
            with self.assertRaisesRegex(Blocked, 'Ambiguous'):
                restored.execute(units[0], lambda: self.fail('replayed'))
            self.assertEqual(restored.completeness()['status'], 'BLOCKED')

    def test_unfrozen_and_wrong_problem_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            runner, units = self.runner(Path(folder))
            with self.assertRaisesRegex(Blocked, 'Unfrozen'):
                runner.execute({**units[0], 'control': 'changed'}, lambda: {})
            with self.assertRaisesRegex(Blocked, 'outside'):
                runner.execute(units[0], lambda: require_unit({'problem_id': 'another', 'split': 'test'}, 'tiny'))

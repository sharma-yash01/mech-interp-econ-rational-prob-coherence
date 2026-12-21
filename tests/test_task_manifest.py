from pathlib import Path
import tempfile
import unittest
from econ_interp.shared.io import digest, write_json, read_json
from econ_interp.shared.guards import Blocked
from econ_interp.stage0.task_manifest import bind, run


class Tasks(unittest.TestCase):
    def fixture(self, root):
        payload = {'run_id': 'fixture-split', 'fixture': True, 'configuration': {
            'common': {'scientific_policy': {}, 'gates': {'stimuli': {'splits': {'train': 8, 'validation': 2, 'test': 2}}}}}}
        write_json(root/'run/run-config.json', {'payload': payload, 'snapshot_sha256': digest(payload)})
        write_json(root/'problems.json', [dict(id=f'fixture-{i}', family='gain', split='unassigned',
                                              relations={'b_type': 'sure' if i%2 else 'risky'}) for i in range(12)])
        return {'problems': 'problems.json', 'output': 'run/splits.json', 'seed': 13}

    def test_real_split_component_executes_and_reuses_verified_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); config = self.fixture(root)
            task = bind(root, root/'run/run-config.json', 'pairs.split', config, run_directory=root/'run', fixture=True)
            receipt = run(root, task)
            self.assertEqual(receipt, run(root, task))
            self.assertEqual(len(read_json(root/'run/splits.json')['assignments']), 12)
            write_json(root/'run/splits.json', {'changed': True})
            with self.assertRaisesRegex(Blocked, 'output changed'):
                run(root, task)

    def test_changed_input_and_fixture_promotion_are_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); config = self.fixture(root)
            with self.assertRaisesRegex(Blocked, 'fixture snapshot'):
                bind(root, root/'run/run-config.json', 'pairs.split', config, run_directory=root/'run')
            task = bind(root, root/'run/run-config.json', 'pairs.split', config, run_directory=root/'run', fixture=True)
            write_json(root/'problems.json', [])
            with self.assertRaisesRegex(Blocked, 'input or configuration changed'):
                run(root, task)

    def test_output_escape_and_input_overlap_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); config = self.fixture(root)
            for output in ('../escape.json', 'problems.json'):
                with self.assertRaises(Blocked):
                    bind(root, root/'run/run-config.json', 'pairs.split', {**config, 'output': output}, run_directory=root/'run', fixture=True)

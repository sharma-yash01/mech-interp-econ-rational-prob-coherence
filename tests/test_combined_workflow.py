"""Offline scheduling and recovery evidence, never scientific gate evidence."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import threading
import unittest

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import write_json
from econ_interp.shared.run_snapshot import resolve_configuration
from econ_mechanistic.shared.confirmation import ConfirmationLedger
from econ_mechanistic.shared.controller import Controller, Limits
from econ_mechanistic.shared.workflow import Task, build, validate
from econ_interp.shared.joint import schedule_from_records
from econ_mechanistic.shared.job_cli import prepare_fixture, fixture_controller


ROOT = Path(__file__).resolve().parents[1]


class WorkflowTests(unittest.TestCase):
    def test_production_cannot_use_fixture_executor(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(Blocked):
            Controller(Path(folder), [], 'snapshot', None, {}, lambda t: None, {},
                       Limits(1, 1, 1, 1, 1, 10, 1))

    def test_publication_overlaps_next_gpu_task(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            publishing = threading.Event(); next_gpu = threading.Event()
            class SlowStore(Objects):
                def put(self, path, name):
                    if Path(path).name == 'a.json':
                        publishing.set()
                        if not next_gpu.wait(timeout=5):
                            raise RuntimeError('Upload blocked the next GPU task')
                    return super().put(path, name)
            tasks = [Task(k, 'x', 'm', 'gpu', ()) for k in ['a', 'b']]
            def execute(task):
                if task.id == 'b':
                    self.assertTrue(publishing.wait(timeout=5))
                    next_gpu.set()
                path = root/(task.id+'.json'); write_json(path, {'task': task.id})
                return {'files': [str(path)], 'summary': {}}
            c = self.controller(root, tasks, execute)
            c.objects = SlowStore(root/'remote')
            self.assertTrue(c.run()['complete'])

    def test_full_graph_fixture_preparation_and_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            value = prepare_fixture(ROOT, directory)
            prepare_fixture(ROOT, directory)
            first = fixture_controller(directory, value).run()
            self.assertTrue(first['complete'])
            self.assertTrue(fixture_controller(directory, value).run()['complete'])
            self.assertFalse(first['scientific_pass'])

    def test_profile_histories_preserve_datasets_and_presentations(self):
        rows = [dict(id=f'{dataset}-{wording}-{i}', split='profile', family='afriat',
                     formal={'dataset_id': dataset}, wording_id=wording, template='canonical',
                     frame='canonical', order='forward', item_index=i)
                for dataset in ['one', 'two'] for wording in [0, 1] for i in range(3)]
        result = schedule_from_records(rows, 'baseline', group_by='profile_dataset', sort_by=['item_index', 'id'],
                    maximum_turns=100, maximum_context_tokens=8192, analysis_grouping='fixture',
                    sequence_orders=['forward', 'reverse'])
        self.assertEqual(len(result['sequences']), 8)
        for sequence in result['sequences']:
            self.assertEqual(len(sequence['prompt_ids']), 3)

    def test_roster_barrier_and_primary_only_circuit(self):
        cfg = resolve_configuration(ROOT)['configuration']['common']['scientific_policy']
        tasks = build(cfg)
        index = {t.id: t for t in tasks}
        freeze = index['cohort/HUMAN-2']
        self.assertEqual(len(freeze.dependencies), len(cfg['coverage']['models']))
        first = cfg['coverage']['models'][0]
        self.assertEqual(index[first+'/pilot'].dependencies, ())
        self.assertNotIn('cohort/synthetic', index[first+'/profile'].dependencies)
        self.assertIn(first+'/train-fit', index[first+'/evaluate'].dependencies)
        self.assertIn(first+'/certainty', index[first+'/evaluate'].dependencies)
        self.assertIn(first+'/mixture', index[first+'/stage0'].dependencies)
        self.assertIn('cohort/synthetic', index[first+'/profile-evaluate'].dependencies)
        self.assertEqual(index[first+'/transfer'].retry, 'confirmation')
        self.assertTrue(index[first+'/transfer'].advisory)
        self.assertTrue(index[first+'/joint-analysis'].advisory)
        self.assertEqual(index['cohort/completeness'].dependencies, ('cohort/replication',))
        for task in tasks:
            if task.operation == 'localize':
                self.assertEqual(task.dependencies, freeze.dependencies)
            if task.operation in {'sae', 'path_patch', 'circuit_validate'}:
                self.assertEqual(task.model, cfg['coverage']['main_primary_candidate'])
            if 'test' in task.splits:
                self.assertEqual(task.retry, 'confirmation')

    def test_cycle_and_unguarded_test_rejected(self):
        with self.assertRaises(ValueError):
            validate([Task('a', 'x', None, 'cpu', ('b',)), Task('b', 'x', None, 'cpu', ('a',))])
        with self.assertRaises(ValueError):
            validate([Task('a', 'x', 'm', 'gpu', (), ('test',))])

    def controller(self, root, tasks, handler, authorize=lambda t: None):
        return Controller(root, tasks, 'snapshot', Objects(root/'remote'), {'x': handler}, authorize,
                          {t.id: {'seconds': 1, 'ram_bytes': 1, 'gpu_bytes': 1, 'output_bytes': 1} for t in tasks},
                          Limits(2, 1, 100, 100, 100, 30, 1), fixture=True)

    def test_cpu_gpu_overlap_dependencies_and_resume_no_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            barrier = threading.Barrier(2)
            calls = []
            lock = threading.Lock()
            tasks = [Task('gpu', 'x', 'm', 'gpu', ()), Task('cpu', 'x', 'm', 'cpu', ()),
                     Task('finish', 'x', 'm', 'cpu', ('cpu', 'gpu'))]
            def execute(t):
                if t.id != 'finish':
                    barrier.wait(timeout=5)
                with lock:
                    calls.append(t.id)
                path = root/(t.id+'.json')
                write_json(path, {'fixture': True, 'task': t.id})
                return {'files': [str(path)], 'summary': {'fixture': True}}
            c = self.controller(root, tasks, execute)
            self.assertTrue(c.run()['complete'])
            self.assertEqual(calls[-1], 'finish')
            self.assertTrue(self.controller(root, tasks, execute).run()['complete'])
            self.assertEqual(len(calls), 3)

    def test_blocked_branch_does_not_stop_independent_work(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = [Task('bad', 'x', 'a', 'cpu', ()), Task('child', 'x', 'a', 'cpu', ('bad',)),
                     Task('good', 'x', 'b', 'gpu', ())]
            def execute(t):
                path = root/(t.id+'.json'); write_json(path, {'fixture': True})
                return {'files': [str(path)], 'summary': {}}
            def authorize(t):
                if t.id == 'bad':
                    raise Blocked('missing evidence')
            result = self.controller(root, tasks, execute, authorize).run()
            self.assertEqual(result['tasks']['good']['state'], 'COMPLETE')
            self.assertEqual(result['tasks']['bad']['state'], 'BLOCKED')
            self.assertEqual(result['tasks']['child']['state'], 'BLOCKED')

    def test_advisory_failure_does_not_make_required_run_incomplete(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tasks = [Task('primary', 'x', None, 'cpu', ()),
                     Task('secondary', 'x', None, 'cpu', ('primary',), advisory=True),
                     Task('unavailable', 'optional', None, 'cpu', (), advisory=True)]
            def execute(t):
                if t.advisory:
                    raise Blocked('advisory solver did not converge')
                path = root/t.id
                write_json(path, {'fixture': True})
                return {'files': [str(path)], 'summary': {}}
            result = self.controller(root, tasks, execute).run()
            self.assertTrue(result['complete'])
            self.assertTrue(result['selected_complete'])
            self.assertEqual(result['tasks']['secondary']['state'], 'BLOCKED')
            self.assertEqual(result['tasks']['unavailable']['state'], 'BLOCKED')
            self.assertTrue(result['tasks']['secondary']['advisory'])

    def test_ambiguous_confirmation_not_requeued(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = Task('test', 'x', 'm', 'gpu', (), ('test',), 'HUMAN-4', 'confirmation')
            c = self.controller(root, [task], lambda t: self.fail('confirmation replayed'))
            c.ledger.transition('test', 'READY', 'RUNNING')
            self.assertEqual(c.run()['tasks']['test']['state'], 'BLOCKED')


class ConfirmationTests(unittest.TestCase):
    def identity(self):
        return dict(run_id='run', model='m', model_revision='revision', freeze_sha256='freeze',
                    winner_sha256='winner', split_sha256='split', procedure_sha256='procedure', human4_sha256='transition')

    def test_intent_is_never_a_retryable_lease_and_changed_winner_blocked(self):
        with tempfile.TemporaryDirectory() as folder:
            objects = Objects(folder)
            ledger = ConfirmationLedger(objects, self.identity(), 1 << 20)
            ledger.acquire({'problem': '1'})
            with self.assertRaisesRegex(Blocked, 'Ambiguous'):
                ledger.acquire({'problem': '1'})
            with self.assertRaises(Blocked):
                ConfirmationLedger(objects, {**self.identity(), 'winner_sha256': 'other'}, 1 << 20)

    def test_verified_receipt_reused_and_corruption_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); objects = Objects(root/'remote')
            ledger = ConfirmationLedger(objects, self.identity(), 1 << 20)
            claim = ledger.acquire({'problem': '1'})
            path = root/'result.json'; write_json(path, {'value': 1})
            ref = objects.put(path, 'results/1.json')
            ledger.commit(claim, [ref])
            self.assertTrue(ledger.acquire({'problem': '1'})['reused'])
            (root/'remote/results/1.json').write_text('bad')
            with self.assertRaises(ValueError):
                ledger.acquire({'problem': '1'})


if __name__ == '__main__':
    unittest.main()

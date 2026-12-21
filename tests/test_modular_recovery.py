"""Portable fixture recovery and interruption behavior; no cloud acceptance."""
from pathlib import Path
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_mechanistic.shared.interruption import StopControl, Interrupted, SpotMetadata, monitor
from econ_mechanistic.shared.publication import Publication
from econ_mechanistic.shared.workflow import Task, select
from econ_mechanistic.shared.job_cli import prepare_fixture, fixture_controller
from econ_mechanistic.shared.workflow_checkpoint import WorkflowCheckpoints, restore

ROOT = Path(__file__).resolve().parents[1]


class ModularRecovery(unittest.TestCase):
    def test_human_review_survives_checkpoint_restore_for_blocked_task(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder); source = parent/'source'
            value = prepare_fixture(ROOT, source)
            controller = fixture_controller(source, value, selected={'cohort/target'})
            def blocked(task):
                raise Blocked('Target acceptance evidence missing')
            controller.authorize = blocked
            self.assertEqual(controller.run()['tasks']['cohort/target']['state'], 'BLOCKED')
            original = list((source/'reviews').glob('*.md'))
            self.assertEqual(len(original), 1)
            self.assertIn('HUMAN-1', original[0].read_text())
            pointer = WorkflowCheckpoints(controller, value, 16777216).seal()['checkpoint']
            restore(pointer, parent/'restored')
            restored = parent/'restored/reviews'/original[0].name
            self.assertEqual(restored.read_bytes(), original[0].read_bytes())
            packet = read_json(restored.with_suffix('.json'))
            self.assertTrue(packet['fixture'])
            self.assertFalse(packet['execution_authorized'])

    def test_selection_requires_explicit_prerequisite_expansion(self):
        tasks = [Task('a','x',None,'cpu',()), Task('b','y',None,'cpu',('a',))]
        self.assertEqual(select(tasks, task_ids=['b']), {'b'})
        self.assertEqual(select(tasks, operations=['y'], prerequisites=True), {'a','b'})
        with self.assertRaises(ValueError):
            select(tasks, operations=['unknown'])

    def test_filesystem_checkpoint_relocation_restores_outputs_and_skips_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            parent = Path(folder); source = parent/'source'; destination = parent/'restored'
            value = prepare_fixture(ROOT, source)
            c = fixture_controller(source, value, selected={'cohort/target'})
            self.assertTrue(c.run()['selected_complete'])
            checkpoint = WorkflowCheckpoints(c, value, 16777216).seal()['checkpoint']
            restore(checkpoint, destination)
            resumed = fixture_controller(destination, value, selected={'cohort/target'})
            resumed.handlers['target_acceptance'] = lambda task: self.fail('Replayed committed task')
            self.assertTrue(resumed.run()['selected_complete'])
            output = destination/'fixture-results'/(digest('cohort/target')+'.json')
            self.assertTrue(output.exists())
            output.write_text('damaged')
            resumed.run()
            self.assertTrue(read_json(output)['fixture'])

    def test_corrupt_checkpoint_or_dependency_cannot_install(self):
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder); source=parent/'source'; value=prepare_fixture(ROOT, source)
            c=fixture_controller(source,value,selected={'cohort/target'}); c.run()
            pointer=WorkflowCheckpoints(c,value,16777216).seal()['checkpoint']
            with self.assertRaises(Blocked):
                restore({**pointer,'sha256':'wrong'},parent/'dest')
            commit=read_json(source/'fixture-durable'/c._commit_name(c.by_id['cohort/target']))
            (source/'fixture-durable'/commit['receipts'][0]['key']).write_text('bad')
            with self.assertRaises(ValueError):
                restore(pointer,parent/'dest')
            self.assertFalse((parent/'dest').exists())

    def test_old_checkpoint_cannot_erase_later_protected_intent(self):
        with tempfile.TemporaryDirectory() as folder:
            parent=Path(folder); source=parent/'source'; value=prepare_fixture(ROOT,source)
            c=fixture_controller(source,value)
            pointer=WorkflowCheckpoints(c,value,16777216).seal()['checkpoint']
            task=next(t for t in c.tasks if t.retry=='confirmation')
            c.objects.cas('workflow/'+c.snapshot+'/intents/'+digest(task.id)+'.json', {'task_sha256':digest(task.record()),'fixture':True},None)
            restore(pointer,parent/'restored')
            resumed=fixture_controller(parent/'restored',value)
            with self.assertRaisesRegex(Blocked,'Ambiguous'):
                resumed._execute(task)

    def test_critical_lane_is_independent_and_bounded(self):
        settings={k:{'workers':1,'pending_bytes':10} for k in ('critical','measurement','analysis')}
        p=Publication(settings); release=threading.Event()
        try:
            long=p.submit('measurement',10,lambda:release.wait(5))
            self.assertFalse(p.available('measurement',1))
            self.assertEqual(p.submit('critical',1,lambda:'committed').result(timeout=1),'committed')
            with self.assertRaises(BufferError):p.submit('measurement',1,lambda:None)
        finally:
            release.set();p.close()

    def test_operator_stop_and_deadline_never_extend(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);control=StopControl(root,90)
            write_json(root/'drain.request',{'reason':'operator','deadline':100})
            with self.assertRaises(Interrupted):control.safe_point()
            control.request('spot',200)
            self.assertEqual(control.deadline,100)

    def test_spot_no_notice_and_expired_notice(self):
        class Client(SpotMetadata):
            def request(self,path,method='GET',headers=None):
                if method=='PUT':return 'token'
                if self.none:raise HTTPError('metadata',404,'none',{},None)
                return '{"action":"terminate","time":"2000-01-01T00:00:00Z"}'
        client=Client();client.none=True
        self.assertIsNone(client.poll());client.none=False
        with tempfile.TemporaryDirectory() as folder:
            control=StopControl(Path(folder),90)
            settings={'metadata_timeout_seconds':.01,'metadata_max_bytes':4096,'spot_poll_seconds':.01,'spot_safety_seconds':15}
            with monitor(control,settings,aws_spot=True,metadata=client):
                self.assertTrue(control.event.wait(1))
                self.assertLess(control.deadline,time.time())


if __name__ == '__main__':unittest.main()

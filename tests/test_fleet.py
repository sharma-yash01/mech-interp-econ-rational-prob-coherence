"""Fleet capacity/dependencies/fencing; no cloud resources or model weights."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from econ_interp.shared.fleet import Ledger, LeaseLost, lease_call


class Fleet(unittest.TestCase):
    def test_production_plan_full_roster_shards_and_joint_dependencies(self):
        from econ_interp.shared.fleet import plan
        from econ_interp.shared.config import load
        from econ_interp.shared.sweep import Sweep
        from econ_interp.stage0.stimuli.subset import select_units
        root=Path(__file__).resolve().parents[1]
        sweep=load(root/'config/experiment/full-sweep.yaml',Sweep)
        records=[{'id':str(i),'problem_id':str(i),'matched_set_id':str(i),'split':'pilot','body':'fixture question','labels':['A','B'],'candidates':[]} for i in range(24)]
        _,selection=select_units(records)
        def inputs(root,run):return None,records,{'run':run.model_dump(),'selection':selection}
        for capacity in (2,4,8):
            with self.subTest(capacity=capacity),patch('econ_interp.shared.sweep.inspect',return_value={'gaps':[]}),patch('econ_interp.shared.collection.inputs',side_effect=inputs):
                value=plan(root,sweep,'pilot-inference',capacity)
                self.assertEqual(value['gpus'],capacity)
                tasks=value['tasks'];self.assertEqual(sum(t['kind']=='handoff' for t in tasks),6)
                for model in sweep.models:
                    for condition in ('independent','joint'):
                        selected=[t for t in tasks if t['kind']=='collect' and t['model']==model.id and t['payload']['run']['context_mode']==condition]
                        problems=[p for t in selected for p in t['payload']['run']['shard']['problem_ids']]
                        self.assertEqual(set(problems),{str(i) for i in range(24)})
                        self.assertEqual(len(problems),len(set(problems)))
                        self.assertTrue(all(t['payload']['run']['parallel'] for t in selected))
                        if condition=='joint':self.assertTrue(all(t['dependencies']==[model.id+'/independent-reduce'] for t in selected))

    def test_local_inference_done_releases_gpu_but_does_not_satisfy_dependency(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'fleet.sqlite',{},1)
            ledger.add('first','m','collect',{},[],1);ledger.add('second','m','collect',{},[],1)
            ledger.add('reduce','m','reduce',{},['first'],1)
            first=ledger.claim('gpu',kinds=['collect']);ledger.produced(first['id'],'gpu',first['attempt'])
            self.assertIsNotNone(ledger.claim('gpu',kinds=['collect']))
            self.assertIsNone(ledger.claim('cpu',kinds=['reduce']))
            ledger.finish(first['id'],'gpu',first['attempt'],{'remote':'verified'})
            self.assertIsNotNone(ledger.claim('cpu',kinds=['reduce']))

    def test_two_four_eight_gpu_capacity_distinct_models_and_shards(self):
        for capacity in (2,4,8):
            with self.subTest(capacity=capacity),tempfile.TemporaryDirectory() as d:
                ledger=Ledger(Path(d)/'fleet.sqlite',{'source':'fixture'},capacity)
                for model in range(6):
                    for shard in range(4): ledger.add(f'{model}/{shard}',str(model),'collect',{'shard':shard},[],(model+1)*10)
                with ThreadPoolExecutor(max_workers=capacity+2) as pool:
                    tasks=list(pool.map(lambda i:ledger.claim(str(i),kinds=['collect']),range(capacity+2)))
                tasks=[t for t in tasks if t]
                self.assertEqual(len(tasks),capacity)
                self.assertEqual(len({t['id'] for t in tasks}),capacity)
                self.assertEqual(len({t['model'] for t in tasks}),min(6,capacity))
                self.assertIsNone(ledger.claim('extra',kinds=['collect']))
                for task in tasks: ledger.finish(task['id'],task['owner'],task['attempt'],result={'fixture':True})
                self.assertIsNotNone(ledger.claim('next',kinds=['collect']))

    def test_expired_attempt_cannot_commit_or_heartbeat(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'fleet.sqlite',{},1);ledger.add('a','model','collect',{},[],1)
            old=ledger.claim('old')
            with ledger.db() as db: db.execute('UPDATE tasks SET expires=0')
            new=ledger.claim('new')
            self.assertGreater(new['attempt'],old['attempt'])
            with self.assertRaisesRegex(ValueError,'Stale'): ledger.finish('a','old',old['attempt'],{})
            with self.assertRaisesRegex(ValueError,'lost'): ledger.heartbeat('a','old',old['attempt'])
            ledger.finish('a','new',new['attempt'],{'valid':True})
            self.assertEqual(ledger.status()['status'],'PHASE_COMPLETE')
            self.assertEqual(Ledger(ledger.path).result('a'),{'valid':True})

    def test_baseline_joint_handoff_dependencies_and_failure_stop(self):
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/'fleet.sqlite',{},8)
            for name,deps,kind in [('independent',[],'collect'),('baseline',['independent'],'reduce'),('joint',['baseline'],'collect'),('handoff',['joint'],'handoff')]:
                ledger.add(name,'same-model',kind,{},deps,1)
            a=ledger.claim('gpu',kinds=['collect']);self.assertEqual(a['id'],'independent')
            self.assertIsNone(ledger.claim('gpu2',kinds=['collect']))
            ledger.finish(a['id'],'gpu',a['attempt'],{})
            self.assertIsNone(ledger.claim('gpu2',kinds=['collect']))
            b=ledger.claim('cpu',kinds=['reduce']);ledger.finish(b['id'],'cpu',b['attempt'],{})
            c=ledger.claim('gpu',kinds=['collect']);self.assertEqual(c['id'],'joint')
            ledger.finish(c['id'],'gpu',c['attempt'],error='disk failure')
            self.assertEqual(ledger.status()['status'],'FAILED')
            self.assertIsNone(ledger.claim('cpu'))

    def test_identity_and_task_mutation_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'fleet.sqlite';ledger=Ledger(path,{'source':'old'},4)
            ledger.add('a','m','collect',{'input':'old'},[],1)
            with self.assertRaises(ValueError): Ledger(path,{'source':'new'},4)
            with self.assertRaises(ValueError): ledger.add('a','m','collect',{'input':'new'},[],1)


    def test_sixty_second_stall_keeps_a_finished_task_and_fences_stale_attempt(self):
        class SimulatedCoordinator:
            def __init__(self, ledger):
                self.ledger = ledger
                self.start = 1000.
                self.now = self.start

            def is_set(self):
                return False

            def wait(self, duration):
                self.now += duration

            def call(self, action, **kwargs):
                if self.now - self.start < 60:
                    self.now += min(45., 60 - (self.now - self.start))
                    raise TimeoutError("fixture coordinator stalled")
                return getattr(self.ledger, action)(**kwargs)

        with tempfile.TemporaryDirectory() as directory:
            ledger = Ledger(Path(directory)/"fleet.sqlite", {}, 1)
            ledger.add("task", "m", "collect", {}, [], 1)
            client = SimulatedCoordinator(ledger)
            with patch("econ_interp.shared.fleet.time.time", side_effect=lambda: client.now), \
                    patch("econ_interp.shared.fleet.time.monotonic", side_effect=lambda: client.now):
                task = ledger.claim("worker")
                lease = [client.now + 300]
                lease_call(client, "heartbeat", task, "worker", lease, client)
                lease_call(client, "produced", task, "worker", lease, client)
                lease_call(client, "finish", task, "worker", lease, client, result={"rows": 1})
                self.assertGreaterEqual(client.now - client.start, 60)
                self.assertEqual(ledger.result("task"), {"rows": 1})
                ledger.finish("task", "worker", task["attempt"], {"rows": 1})
                with self.assertRaises(LeaseLost):
                    ledger.finish("task", "worker", task["attempt"]-1, {"rows": 1})
                with self.assertRaises(LeaseLost):
                    lease_call(client, "heartbeat", task, "worker", lease, client)

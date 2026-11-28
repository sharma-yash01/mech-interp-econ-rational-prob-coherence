"""Complete six-model task graph with eight CPU worker simulations and fixture data.

Exercises production collectors/reducers; this is not hardware/model acceptance.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import shutil
import tempfile
import unittest
from unittest.mock import patch
import torch

from support import TinyModel
from test_joint import ChatTokenizer
from y1.config import load
from y1.sweep import Sweep
from y1.fleet import plan,worker
from y1.fleet_cli import initialize
from y1.io import source_hash
from y1.io import digest,write_json
from y1.stimuli.subset import select_units
from y1.response_protocol import PROTOCOL


class FleetRoundtrip(unittest.TestCase):
    def test_full_roster_eight_slots_reduce_both_conditions_and_resume(self):
        self.roundtrip(None)

    def test_full_roster_remote_metadata_handoffs(self):
        from test_storage import policy
        self.roundtrip(policy('s3'))

    def roundtrip(self,storage):
        origin=Path(__file__).resolve().parents[1]
        records=[{'id':f'p{p}-{i}','problem_id':f'p{p}','ledger_id':f'l{p}','split':'pilot','analysis':'primary',
            'family':'gain','body':f'Question {p} item {i}\nAnswer:','spans':{},'labels':['A','B'],'candidates':[],
            'response_protocol':PROTOCOL} for p in range(16) for i in range(2)]
        def inputs(root,run):
            selected=[r for r in records if run.shard is None or r['problem_id'] in run.shard['problem_ids']]
            _,selection=select_units(selected)
            cfg=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40,
                architecture='qwen2',n_layers=2,d_model=8,n_heads=2,head_dim=4,layer_module_path='model.layers',
                label_sets={},verified_label_ids={},model_dump=lambda:{'name':run.model_config_path,'revision':'a'*40})
            return cfg,selected,{'run':run.model_dump(exclude={'resume'}),'selection':selection,'stimuli_manifest':digest({'files':{}}),'source_sha256':source_hash()}
        def loader(*args,tokenizer=None,**kwargs):
            model=TinyModel();model.config=SimpleNamespace(max_position_embeddings=16384,vocab_size=256,final_logit_softcapping=None)
            return model,tokenizer
        previous=torch.get_num_threads();torch.set_num_threads(1)
        try:
            from test_storage import MemoryS3
            class Remote(MemoryS3):
                def resolve_ref(self,ref):return ref
            MemoryS3.objects={};MemoryS3.calls=[];MemoryS3.fail=False
            with tempfile.TemporaryDirectory() as d,redirect_stdout(StringIO()),patch('y1.storage_async.transport',side_effect=Remote),patch('y1.sweep.inspect',return_value={'gaps':[]}),patch('y1.collection.inputs',side_effect=inputs),patch('y1.collection.authorize',return_value={'fixture':True}),patch('y1.collection.load_model',side_effect=loader),patch('y1.collection.load_tokenizer',return_value=ChatTokenizer()),patch('y1.collection.inspect_runtime',return_value={'fixture':'cpu'}):
                root=Path(d);shutil.copytree(origin/'config',root/'config')
                for name in ('requirements.lock','requirements.in','pyproject.toml','PLAN.md','AGENTS.md'):shutil.copyfile(origin/name,root/name)
                write_json(root/'artifacts/stimuli/design_manifest.json',{'files':{}})
                sweep=load(root/'config/experiment/full-sweep.yaml',Sweep).model_copy(update={'capture':'off','storage':storage})
                value=plan(root,sweep,'pilot-inference',8);ledger=initialize(root,value)
                class LocalClient:
                    def call(self,action,**args):return getattr(ledger,action.replace('-','_'))(**args)
                client=LocalClient()
                with ThreadPoolExecutor(max_workers=10) as pool:
                    futures=[pool.submit(worker,root,client,f'gpu-{i}','cpu') for i in range(8)]
                    futures += [pool.submit(worker,root,client,f'cpu-{i}','cpu','cpu') for i in range(2)]
                    for future in futures:future.result(timeout=60)
                result=ledger.status()
                self.assertEqual(result['status'],'PHASE_COMPLETE')
                self.assertEqual(sum(t['kind']=='handoff' and t['state']=='COMPLETE' for t in result['tasks']),6)
                for task in value['tasks']:
                    if task['kind']=='reduce':
                        from y1.sweep import JointPolicy
                        multiplier=len(load(root/task['payload']['joint_policy'],JointPolicy).sequence_orders) if task['payload']['run']['context_mode']=='joint' else 1
                        self.assertEqual(ledger.result(task['id'])['report']['prompt_count'],len(records)*multiplier)
                self.assertEqual(initialize(root,value).status()['status'],'PHASE_COMPLETE')
        finally:torch.set_num_threads(previous)

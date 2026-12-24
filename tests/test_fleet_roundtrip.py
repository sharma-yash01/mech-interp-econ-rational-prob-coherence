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
from econ_interp.shared.config import load
from econ_interp.shared.sweep import Sweep
from econ_interp.shared.fleet import plan,worker
from econ_interp.shared.fleet_cli import initialize
from econ_interp.shared.io import source_hash
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.stage0.stimuli.subset import select_units
from econ_interp.shared.response_protocol import GRID_PROTOCOL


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
            'response_protocol': GRID_PROTOCOL, 'template': 'choice-fixture',
            'formal': {'kind': 'choice'}} for p in range(16) for i in range(2)]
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
            with tempfile.TemporaryDirectory() as d,redirect_stdout(StringIO()),patch('econ_interp.shared.storage_async.transport',side_effect=Remote),patch('econ_interp.shared.sweep.inspect',return_value={'gaps':[]}),patch('econ_interp.shared.collection.inputs',side_effect=inputs),patch('econ_interp.shared.collection.authorize',return_value={'fixture':True}),patch('econ_interp.shared.collection.load_model',side_effect=loader),patch('econ_interp.shared.collection.load_tokenizer',return_value=ChatTokenizer()),patch('econ_interp.shared.collection.inspect_runtime',return_value={'fixture':'cpu'}):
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
                        from econ_interp.shared.sweep import JointPolicy
                        multiplier=len(load(root/task['payload']['joint_policy'],JointPolicy).sequence_orders) if task['payload']['run']['context_mode']=='joint' else 1
                        reduced = ledger.result(task['id'])
                        report = reduced['report']
                        self.assertEqual(report['prompt_count'], len(records)*multiplier)
                        summary = report['response_format_summary']
                        mass = summary['valid_mass_by_template']['choice-fixture/choice/first']
                        self.assertEqual(mass['count'], report['prompt_count'])
                        self.assertEqual(mass['threshold'], .95)
                        reference = report['response_format_summary_file']
                        summary_path = root/reduced['run']['output_path']/reference['path']
                        self.assertEqual(file_hash(summary_path), reference['sha256'])
                        self.assertEqual(read_json(summary_path), summary)
                self.assertEqual(initialize(root,value).status()['status'],'PHASE_COMPLETE')
        finally:torch.set_num_threads(previous)

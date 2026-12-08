# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.io, econ_interp.shared.sweep via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Sync barrier faults and standalone remote recovery."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from copy import deepcopy

from test_storage import MemoryS3,policy
import test_sweep
from econ_interp.shared.config import load
from econ_interp.shared.io import read_json,write_json,digest,file_hash
from econ_interp.shared.sweep import Sweep,execute
from econ_interp.shared.storage_handoff import sync_model,materialize_handoff

ROOT=Path(__file__).resolve().parents[1]


class StorageSweep(unittest.TestCase):
    def setUp(self):
        MemoryS3.objects={}; MemoryS3.calls=[]; MemoryS3.fail=False

    def test_sync_failure_resume_and_remote_commit_before_next_model(self):
        helper=test_sweep.FullSweep(); helper.setUp()
        spec=helper.spec.model_copy(update={'storage':policy('s3')})
        for interrupt in ('sync','after_remote_commit'):
            with self.subTest(interrupt=interrupt),tempfile.TemporaryDirectory() as d:
                root=helper.fixture(d); events=[]; fail=True
                def collect(root,run,preflight=False):
                    events.append(('collect',run.model_config_path,run.context_mode,preflight))
                    if not preflight:
                        write_json(Path(root)/run.output_path/'complete.json',{'status':'PASS','identity':run.output_path,'results_sha256':{'fixture':'fixed'}})
                    return {'status':'PASS'}
                def barrier(root,policy,identity,phase,model,jobs,ledger):
                    nonlocal fail
                    self.assertEqual([j['condition'] for j in jobs],['independent','joint'])
                    for j in jobs: self.assertTrue((Path(root)/j['run'].output_path/'complete.json').exists())
                    events.append(('sync',model))
                    if fail:
                        fail=False
                        raise OSError(interrupt)
                    events.append(('durable',model))
                    return {'status':'MODEL_HANDOFF_COMMITTED','uri':'s3://fixture/'+model}
                with patch('econ_interp.shared.sweep.inspect',return_value={'gaps':[]}),patch('econ_interp.shared.sweep.prepare_joint'),patch('econ_interp.shared.collection.execute',side_effect=collect),patch('econ_interp.shared.storage_handoff.job_closure',return_value={}),patch('econ_interp.shared.storage_handoff.sync_model',side_effect=barrier),patch('econ_interp.shared.storage.S3',MemoryS3):
                    with self.assertRaises(OSError): execute(root,spec,'pilot-inference')
                    self.assertEqual(len([e for e in events if e[0]=='collect']),4)
                    result=execute(root,spec,'pilot-inference')
                    self.assertEqual(result['status'],'PHASE_REMOTE_HANDOFF_COMPLETE')
                    calls=[e for e in events if e[0]=='collect']
                    self.assertEqual(len(calls),24) # completed first model not queried again
                    self.assertEqual(len([e for e in events if e[0]=='durable']),6)
                    for i in range(1,6):
                        first=next(j for j,e in enumerate(events) if e[0]=='collect' and e[1]==spec.models[i].model_config_path)
                        self.assertIn(('durable',spec.models[i-1].id),events[:first])

    def test_real_remote_manifest_idempotence_and_offline_materialization(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage_handoff.S3',MemoryS3):
            root=Path(d)/'package'; root.mkdir(); ledger=root/'ledger'; ledger.mkdir()
            for name in ('requirements.lock','requirements.in','pyproject.toml','PLAN.md','AGENTS.md'):
                (root/name).write_text('fixture')
            design=root/'inputs'; design.mkdir(); write_json(design/'design_manifest.json',{'files':{}})
            jobs=[]; closures=[]
            for condition in ('independent','joint'):
                out=root/condition; out.mkdir()
                write_json(out/'records/identity.json',{'inputs':{'stimuli_manifest':digest(read_json(design/'design_manifest.json'))}})
                payload=out/'scores'; payload.write_bytes(b'fixture-data'*5000) # multiple parts
                jobs.append({'run':SimpleNamespace(stimuli_path='inputs',output_path=condition,split_manifest=None)})
                closures.append({'identity':condition,'condition':condition,'units':['p'],
                    'files':{condition+'/scores':{'sha256':file_hash(payload),'size_bytes':payload.stat().st_size}},'objects':[]})
            with patch('econ_interp.shared.storage_handoff.job_closure',side_effect=closures):
                first=sync_model(root,policy('s3'),'sweep','pilot-inference','model',jobs,ledger)
            marker=ledger/'model-remote-marker.json'; original=marker.read_bytes()
            with patch('econ_interp.shared.storage_handoff.job_closure',side_effect=closures):
                self.assertEqual(first,sync_model(root,policy('s3'),'sweep','pilot-inference','model',jobs,ledger))
            self.assertEqual(original,marker.read_bytes())
            dest=Path(d)/'recovered'; materialize_handoff(marker,dest)
            self.assertEqual((dest/'independent/scores').read_bytes(),(root/'independent/scores').read_bytes())
            manifest=read_json(ledger/'model-handoff.json')
            remote_ref=manifest['files']['independent/scores']['parts'][0]
            MemoryS3.objects[remote_ref['key']]=b'corrupt'
            with self.assertRaises(ValueError): materialize_handoff(marker,Path(d)/'corrupt')

    def test_joint_collection_with_evicted_remote_components_and_resume(self):
        from test_joint import Joint
        from test_local_collection import run_settings
        settings=run_settings()
        settings['storage']=policy('s3').model_copy(update={'chunk_tokens':32}).model_dump()
        from econ_interp.shared.collection import execute as collect
        from econ_interp.shared.storage_handoff import job_closure
        verified=[]
        def checked(root,run,*args,**kwargs):
            result=collect(root,run,*args,**kwargs)
            if not kwargs.get('preflight'):
                closure=job_closure(root,run)
                verified.append(closure['condition'])
                self.assertEqual(len(closure['units']),2)
            return result
        with patch('test_joint.run_settings',side_effect=lambda:deepcopy(settings)),patch('econ_interp.shared.storage.S3',MemoryS3),patch('econ_interp.shared.collection.execute',side_effect=checked):
            Joint().roundtrip('components')
        self.assertEqual(verified,['independent','joint','joint'])

    def test_missing_condition_or_dependency_prevents_remote_marker(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d,patch('econ_interp.shared.storage_handoff.S3',MemoryS3):
            root=Path(d); ledger=root/'ledger'; ledger.mkdir()
            jobs=[{'run':SimpleNamespace()}]
            with patch('econ_interp.shared.storage_handoff.job_closure',side_effect=ValueError('missing trajectory')):
                with self.assertRaisesRegex(ValueError,'missing trajectory'):
                    sync_model(root,policy('s3'),'sweep','pilot-inference','m',jobs,ledger)
            self.assertFalse(MemoryS3.objects)

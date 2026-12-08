"""Recovery fixtures use no cloud credentials, GPUs or study observations."""
import base64
import hashlib
import json
import shutil
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from econ_interp.shared.checkpoint import (Objects, Ownership, Checkpoints, restore, source_digest,
                           validate_frontier, sqlite_backup, read_checkpoint)
from econ_interp.shared.config import CheckpointConfig, RunConfig
from econ_interp.shared.io import write_json, read_json, RecordStore, digest, file_hash


def fixture(base):
    root = base/'run'; root.mkdir()
    (root/'src').mkdir(); (root/'src'/'fixture.py').write_text('# fixture source\n')
    (root/'requirements.lock').write_text('fixture==1\n')
    # Exercise the real launch/dependency contract with synthetic inputs. These
    # files are deliberately not accepted study designs or runnable models.
    from econ_interp.shared.sweep import Sweep
    from econ_interp.shared.checkpoint_contract import bind_launch, launch_arguments
    run = RunConfig(schema_version=1, phase='pilot-inference', capture='off',
        model_config_path='config/models/fixture-0.yaml', stimuli_path='artifacts/design',
        output_path='artifacts/job', batch_size=1, candidate_batch_size=1,
        device='cpu', precision='bfloat16', split_manifest=None)
    write_json(root/'config/experiment/base.json', run.model_dump())
    write_json(root/'config/runtime/fixture.json', {})
    write_json(root/'config/design.json', {'purpose': 'fixture'})
    write_json(root/'config/gates.yaml', {'purpose': 'fixture'})
    write_json(root/'artifacts/design/prompts.json', [{'id': 'p0'}, {'id': 'p1'}])
    design = {'purpose': 'fixture', 'prompt_files': ['prompts.json'],
              'files': {'prompts.json': file_hash(root/'artifacts/design/prompts.json')}}
    write_json(root/'artifacts/design/design_manifest.json', design)
    members = []
    for index in range(4):
        name = f'fixture-{index}'
        model_path = f'config/models/{name}.yaml'
        write_json(root/model_path, {'purpose': 'fixture', 'id': name})
        members.append({'id': name, 'model_config_path': model_path, 'roles': ['screen', 'scale']})
    phases = []
    for phase in ('pilot-inference', 'profile-inference', 'train-validation-inference'):
        policy = f'config/joint/{phase}.json'
        write_json(root/policy, {'purpose': 'fixture'})
        phases.append({'name': phase, 'joint_policy': policy,
                       'split_manifest': 'artifacts/{model}/splits.json' if phase == 'train-validation-inference' else None})
    sweep = Sweep(schema_version=1, scope='proposal_behavioral_sweep',
        study_design='config/design.json', run_template='config/experiment/base.json',
        runtime_profile='config/runtime/fixture.json', output_path='artifacts/sweep',
        capture='off', models=members, phases=phases, conditions=['independent', 'joint'],
        required_families=['gain'])
    write_json(root/'config/experiment/full-sweep.yaml', sweep.model_dump())
    row = {'id':'p0','split':'pilot','condition':'independent','readout':{'logit_gap':1.25},
           'archive_records':[], 'prompt':{'labels':['A','B'],'candidates':[]}}
    identity = {'run':run.model_dump(exclude={'resume'}), 'stimuli_manifest': digest(design),
                'selection':{'selected_prompt_ids':['p0','p1']}}
    store = RecordStore(root/'artifacts'/'job'/'records', identity); store.put('p0',row)
    (root/'artifacts'/'pending.bin').write_bytes(b'pending capture')
    db = sqlite3.connect(root/'artifacts'/'upload.sqlite')
    db.execute('CREATE TABLE uploads (id TEXT,path TEXT,lease REAL,due REAL)')
    db.execute('INSERT INTO uploads VALUES (?,?,10,10)',('upload',str(root/'artifacts'/'pending.bin')))
    db.execute('CREATE TABLE reservations (id TEXT)'); db.execute("INSERT INTO reservations VALUES ('old')")
    db.execute('CREATE TABLE io_leases (id TEXT)'); db.execute("INSERT INTO io_leases VALUES ('old')")
    db.commit(); db.close()
    evidence = base/'acceptance.json'
    write_json(evidence, {'status':'TARGET_ACCEPTED','source_sha256':source_digest(root),
        'lock_sha256':file_hash(root/'requirements.lock'),'profile_sha256':'fixture-cpu',
        'ownership_accepted':True,'filesystem_exclusive_ownership_accepted':True})
    cfg = CheckpointConfig(run_id='fixture',phase='pilot-inference', include=['src','requirements.lock','artifacts'],
        destination=str(base/'durable'),ownership=str(base/'ownership'),acceptance=str(evidence),
        interval_seconds=60.,safe_point_seconds=2.,shutdown_seconds=5.,lease_seconds=30.,
        maximum_pending_generations=2,maximum_pending_bytes=10**7,maximum_manifest_bytes=10**6,
        path_mapping={},relaunch=['python','{root}/scripts/run_sweep.py','collect','--phase','pilot-inference'])
    bind_launch(root, cfg, launch_arguments(cfg.relaunch, root), sweep)
    owner = Ownership(Objects(cfg.ownership),cfg.run_id,cfg.maximum_manifest_bytes); owner.acquire(cfg.lease_seconds)
    return root,cfg,owner


class CheckpointTests(unittest.TestCase):
    def test_missing_launch_contract_still_blocks_publication(self):
        from econ_interp.shared.checkpoint_contract import CONTRACT
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg, owner = fixture(Path(tmp))
            (root/CONTRACT).unlink()
            with self.assertRaisesRegex(ValueError, 'Missing effective launch contract'):
                Checkpoints(root, cfg, owner=owner).checkpoint()
            self.assertIsNone(owner.read()[0]['latest'])

    def test_changed_bound_input_still_blocks_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, cfg, owner = fixture(Path(tmp))
            write_json(root/'config/models/fixture-0.yaml', {'purpose': 'fixture', 'changed': True})
            with self.assertRaisesRegex(ValueError, 'Saved phase input/configuration changed'):
                Checkpoints(root, cfg, owner=owner).checkpoint()
            self.assertIsNone(owner.read()[0]['latest'])

    def test_filesystem_restore_without_any_original_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); root,cfg,owner=fixture(base)
            result=Checkpoints(root,cfg,owner=owner).checkpoint()
            apparatus=base/'apparatus'; shutil.copytree(root,apparatus)
            shutil.rmtree(root); owner.release()
            destination=base/'restored'
            report=restore(result['checkpoint'],destination,cfg,owner=owner,apparatus_root=apparatus)
            self.assertEqual(report['recoverable_observations'],1)
            self.assertEqual(read_json(destination/'artifacts/job/records'/ (digest('p0')+'.json'))['record']['readout']['logit_gap'],1.25)
            with sqlite3.connect(destination/'artifacts/upload.sqlite') as db:
                self.assertEqual(db.execute('SELECT path,lease,due FROM uploads').fetchone(),(str(destination/'artifacts/pending.bin'),0.,0.))
                self.assertEqual(db.execute('SELECT COUNT(*) FROM reservations').fetchone()[0],0)
            store=RecordStore(destination/'artifacts/job/records',read_json(destination/'artifacts/job/records/identity.json')['inputs'])
            self.assertEqual(store.get('p0')['id'],'p0'); self.assertIsNone(store.get('p1'))
            self.assertFalse(report['phase_complete'])

    def test_stale_owner_cannot_publish_and_latest_is_retained(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);service=Checkpoints(root,cfg,owner=owner)
            first=service.checkpoint(); old=dict(owner.value)
            owner.release()
            new=Ownership(Objects(cfg.ownership),cfg.run_id,cfg.maximum_manifest_bytes);new.acquire(cfg.lease_seconds)
            owner.value=old
            with self.assertRaises(ValueError):owner.update(cfg.lease_seconds, {'bad':True})
            self.assertEqual(new.read()[0]['latest'],first['checkpoint'])

    def test_failed_publication_preserves_previous_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);service=Checkpoints(root,cfg,owner=owner)
            first=service.checkpoint()
            with patch.object(service.objects,'put',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):service.checkpoint()
            self.assertEqual(owner.read()[0]['latest'],first['checkpoint'])
            _,manifest,_=read_checkpoint(first['checkpoint'],cfg)
            self.assertEqual(manifest['frontier'],{'artifacts/job':['p0']})

    def test_corruption_blocks_restore_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);service=Checkpoints(root,cfg,owner=owner)
            result=service.checkpoint();owner.release()
            pointer=result['checkpoint']; path=Path(cfg.destination)/pointer['manifest']['key'];path.write_text('corrupt')
            with self.assertRaisesRegex(ValueError,'previous reference'):restore(pointer,base/'new',cfg,apparatus_root=root)
            self.assertFalse((base/'new').exists())

    def test_symlink_and_capacity_fail_before_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base)
            (root/'artifacts'/'escape').symlink_to(base/'acceptance.json')
            with self.assertRaisesRegex(ValueError,'Symlink'):Checkpoints(root,cfg,owner=owner).checkpoint()
            (root/'artifacts'/'escape').unlink()
            with self.assertRaisesRegex(ValueError,'capacity'):Checkpoints(root,cfg.model_copy(update={'maximum_pending_bytes':1}),owner=owner).checkpoint()
            self.assertIsNone(owner.read()[0]['latest'])

    def test_missing_capture_and_joint_parent_are_integrity_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base)
            path=root/'artifacts/job/records/identity.json';identity=read_json(path)['inputs'];identity['run']['capture']='components'
            write_json(path,{'hash':digest(identity),'inputs':identity})
            with self.assertRaisesRegex(ValueError,'capture'):validate_frontier(root)

    def test_sqlite_backup_contains_committed_wal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'live.sqlite'
            with sqlite3.connect(source) as db:
                db.execute('PRAGMA journal_mode=WAL');db.execute('CREATE TABLE state (value TEXT)');db.execute("INSERT INTO state VALUES ('committed')");db.commit()
                sqlite_backup(source,root/'copy.sqlite')
                with sqlite3.connect(root/'copy.sqlite') as copy:self.assertEqual(copy.execute('SELECT value FROM state').fetchone()[0],'committed')

    def test_unaccepted_profile_and_live_owner_block_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);result=Checkpoints(root,cfg,owner=owner).checkpoint()
            with self.assertRaisesRegex(ValueError,'previous writers'):restore(result['checkpoint'],base/'new',cfg,apparatus_root=root)
            owner.release();value=read_json(cfg.acceptance);value['profile_sha256']='different';write_json(cfg.acceptance,value)
            with self.assertRaisesRegex(ValueError,'runtime migration'):restore(result['checkpoint'],base/'new',cfg,apparatus_root=root)


class VersionedClient:
    """SDK-shaped S3 fixture with versions, conditional writes and lost responses."""
    def __init__(self): self.values={}; self.versions={}; self.lost=False
    def get_public_access_block(self,**kw):
        return {'PublicAccessBlockConfiguration':{k:True for k in ('BlockPublicAcls','IgnorePublicAcls','BlockPublicPolicy','RestrictPublicBuckets')}}
    def get_bucket_location(self,**kw):return {'LocationConstraint':'us-west-2'}
    def error(self,code):
        error=RuntimeError(code);error.response={'Error':{'Code':code}};raise error
    def put_object(self,**kw):
        key=kw['Key']; previous=self.values.get(key)
        if kw.get('IfNoneMatch')=='*' and previous:self.error('412')
        if 'IfMatch' in kw and (not previous or previous[1]!=kw['IfMatch']):self.error('412')
        body=kw['Body'].read();sha=hashlib.sha256(body).digest();etag='"'+sha.hex()+'"'
        if kw['ChecksumSHA256']!=base64.b64encode(sha).decode():self.error('BadDigest')
        version=str(len(self.versions)+1);value=(body,etag,version)
        self.values[key]=value;self.versions[key,version]=value
        if self.lost:self.lost=False;raise TimeoutError('lost response')
        return {'ETag':etag,'VersionId':version}
    def head_object(self,**kw):
        key=kw['Key'];value=self.versions.get((key,kw['VersionId'])) if kw.get('VersionId') else self.values.get(key)
        if value is None:self.error('404')
        body,etag,version=value
        return {'ContentLength':len(body),'ChecksumSHA256':base64.b64encode(hashlib.sha256(body).digest()).decode(),'ETag':etag,'VersionId':version}
    def get_object(self,**kw):
        from io import BytesIO
        head=self.head_object(**kw);value=self.versions[kw['Key'],head['VersionId']]
        return {**head,'Body':BytesIO(value[0])}


class S3CheckpointTests(unittest.TestCase):
    def test_s3_only_restore_and_cas_lost_response(self):
        from test_storage import policy
        from econ_interp.shared.storage_async import SDK
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,unused=fixture(base)
            client=VersionedClient();sdk=SDK(policy('s3'),client)
            cfg=cfg.model_copy(update={'destination':'s3://fixture-bucket/y1/private/checkpoints',
                'ownership':'s3://fixture-bucket/y1/private/owner','storage':policy('s3').model_dump()})
            objects=Objects(cfg.destination,cfg.storage,remote=sdk)
            owner=Ownership(Objects(cfg.ownership,cfg.storage,remote=sdk),cfg.run_id,cfg.maximum_manifest_bytes)
            client.lost=True;owner.acquire(cfg.lease_seconds)
            stale=owner.etag;owner.update(cfg.lease_seconds)
            with self.assertRaises(FileExistsError):owner.objects.cas(owner.name,owner.value,stale)
            result=Checkpoints(root,cfg,objects,owner).checkpoint()
            apparatus=base/'apparatus';shutil.copytree(root,apparatus);shutil.rmtree(root);owner.release()
            report=restore(result['checkpoint'],base/'new',cfg,objects=objects,owner=owner,apparatus_root=apparatus)
            self.assertEqual(report['recoverable_observations'],1)
            self.assertEqual((base/'new/artifacts/pending.bin').read_bytes(),b'pending capture')
            self.assertTrue(all('VersionId' in sdk.head(ref['key'],ref['version_id']) for ref in [result['checkpoint']['manifest']]))

    def test_version_mismatch_is_integrity_error(self):
        from test_storage import policy
        from econ_interp.shared.storage_async import SDK
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'value';path.write_bytes(b'capture');api=SDK(policy('s3'),VersionedClient())
            ref=api.put(path,'y1/private/object');ref['version_id']='nonexistent'
            with self.assertRaises(FileNotFoundError):api.get(ref,Path(tmp)/'download')


class LiveBarrierTests(unittest.TestCase):
    def test_enabled_writer_safe_point_and_epoch_fencing(self):
        import os
        import threading
        from econ_interp.shared.checkpoint import bind_runtime, admission
        import econ_interp.shared.checkpoint as recovery
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp));cfg_path=Path(tmp)/'controls.json';write_json(cfg_path,cfg.model_dump())
            write_json(root/'.recovery/owner-session.json',owner.value)
            with patch.dict(os.environ,{'Y1_ROOT':str(root),'Y1_CHECKPOINT_CONFIG':str(cfg_path)}),patch.object(recovery,'_runtime',None):
                service=bind_runtime(root,cfg)
                entered=threading.Event();release=threading.Event();errors=[]
                def forward():
                    try:
                        with admission():
                            entered.set();release.wait(5)
                            write_json(root/'artifacts/sealed.json',{'fixture':'admitted work committed'})
                    except Exception as exc:errors.append(exc)
                thread=threading.Thread(target=forward);thread.start();self.assertTrue(entered.wait(5))
                try:
                    with self.assertRaises(TimeoutError):
                        with admission(root,exclusive=True,timeout=.02):pass
                finally:release.set();thread.join(5)
                self.assertFalse(errors)
                result=service.checkpoint();self.assertEqual(result['status'],'CHECKPOINT_COMMITTED')
                owner.release()
                successor=Ownership(Objects(cfg.ownership),cfg.run_id,cfg.maximum_manifest_bytes);successor.acquire(cfg.lease_seconds)
                with self.assertRaisesRegex(ValueError,'ownership lost'):write_json(root/'artifacts/stale.json',{'bad':True})
                self.assertFalse((root/'artifacts/stale.json').exists())

    def test_joint_resume_after_removing_original_state_matches_reference(self):
        from types import SimpleNamespace
        from test_joint import fixtures,ChatTokenizer
        from econ_interp.shared.joint import validate_schedule,collect_sequences
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base)
            records,raw=fixtures();raw['independent_baseline']='artifacts/job'
            schedule=validate_schedule(raw,records)
            model=SimpleNamespace(chat_template='instruct',leading_space=False,revision='a'*40,tokenizer_revision='b'*40)
            run=SimpleNamespace(purpose='exploratory');calls=[]
            def evaluate(r,e,menus,key,existing):
                if existing:return
                calls.append(key)
                return ({'label_logits':[1.,0.],'conditional_probabilities':[.7,.3],'valid_label_mass':1.} if r['labels'] else {'summed_log_probabilities':[-2.,-1.],'probabilities':[.3,.7]}),[]
            identity=read_json(root/'artifacts/job/records/identity.json')['inputs']
            joint_run=RunConfig.model_validate({**identity['run'], 'context_mode':'joint',
                'output_path':'artifacts/joint', 'sequence_manifest':'artifacts/sequence.json'})
            identity={**identity, 'run':joint_run.model_dump(exclude={'resume'})}
            write_json(root/'artifacts/sequence.json', raw)
            expected=collect_sequences(records,schedule,ChatTokenizer(),model,run,RecordStore(base/'reference',identity),evaluate)
            store=RecordStore(root/'artifacts/joint/records',identity)
            def interrupted(count):
                if count==1:raise KeyboardInterrupt('after first committed turn')
            with self.assertRaises(KeyboardInterrupt):collect_sequences(records,schedule,ChatTokenizer(),model,run,store,evaluate,interrupted)
            result=Checkpoints(root,cfg,owner=owner).checkpoint()
            apparatus=base/'apparatus';shutil.copytree(root,apparatus);shutil.rmtree(root);owner.release()
            restore(result['checkpoint'],base/'new',cfg,owner=owner,apparatus_root=apparatus)
            calls.clear()
            actual=collect_sequences(records,schedule,ChatTokenizer(),model,run,RecordStore(base/'new/artifacts/joint/records',identity),evaluate)
            self.assertEqual(actual,expected);self.assertEqual(len(calls),1)


class FleetRecoveryTests(unittest.TestCase):
    def test_missing_host_uses_only_last_verified_frontier(self):
        from econ_interp.shared.config import FLEET_DEFAULTS
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp))
            # Pure orchestrator fixture: objects remain on a filesystem; live fleet
            # config validation requires S3 ownership and is tested separately.
            worker_cfg=cfg.model_copy(update={'host_id':'host-a'})
            worker=Checkpoints(root,worker_cfg,owner=owner)
            pointer=worker.checkpoint(local_only=True)['checkpoint']
            owner.update(cfg.lease_seconds,host_frontiers={'host-a':pointer})
            coordinator=Checkpoints(root,cfg.model_copy(update={'host_endpoints':{'host-a':'http://unavailable:9000'}}),owner=owner)
            with patch.dict(os.environ,{FLEET_DEFAULTS['token_environment']:'fixture'}),patch('econ_interp.shared.fleet.Client.call',side_effect=OSError('outage')):
                self.assertEqual(coordinator.host_frontiers(False),{'host-a':pointer})
                with self.assertRaisesRegex(ValueError,'shutdown'):coordinator.host_frontiers(True)
            # Updates merge host entries to avoid losing concurrent registrations.
            # A new epoch with no host export history exercises the missing case.
            owner.release();owner.acquire(cfg.lease_seconds)
            with patch.dict(os.environ,{FLEET_DEFAULTS['token_environment']:'fixture'}),patch('econ_interp.shared.fleet.Client.call',side_effect=OSError('outage')):
                with self.assertRaisesRegex(ValueError,'no previously verified'):coordinator.host_frontiers(False)

    def test_plan_or_database_conflict_rejected(self):
        from econ_interp.shared.checkpoint import validate_saved_plans
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);db=sqlite3.connect(root/'tasks.sqlite');db.close()
            with self.assertRaisesRegex(ValueError,'no saved plan'):validate_saved_plans(root,'pilot-inference')

    def test_configuration_has_no_implicit_engineering_limits(self):
        with self.assertRaises(ValueError):CheckpointConfig.model_validate({'run_id':'x'})
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp))
            with self.assertRaisesRegex(ValueError,'shared S3 ownership'):
                CheckpointConfig.model_validate({**cfg.model_dump(),'host_endpoints':{'host':'http://host:9000'}})


class RecoveryIntegrityTests(unittest.TestCase):
    def test_ebs_conflicting_committed_branch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp));service=Checkpoints(root,cfg,owner=owner);first=service.checkpoint()
            path=root/'artifacts/job/records'/(digest('p0')+'.json');obj=read_json(path)
            obj['record']['readout']['logit_gap']=99;obj['sha256']=digest(obj['record']);write_json(path,obj)
            with self.assertRaisesRegex(ValueError,'conflicts with committed'):service.checkpoint()
            self.assertEqual(owner.read()[0]['latest'],first['checkpoint'])

    def test_traversal_manifest_never_publishes_destination(self):
        from econ_interp.shared.io import canonical
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);service=Checkpoints(root,cfg,owner=owner);result=service.checkpoint()
            objects,manifest,pointer=read_checkpoint(result['checkpoint'],cfg)
            name=next(iter(manifest['files']));manifest['files']['../escape']=manifest['files'].pop(name)
            altered=base/'altered.json';write_json(altered,manifest)
            pointer={**pointer,'manifest':objects.put(altered,'generations/altered/manifest.json')};owner.release()
            with self.assertRaises(ValueError):restore(pointer,base/'new',cfg,apparatus_root=root)
            self.assertFalse((base/'new').exists());self.assertFalse((base/'escape').exists())

    def test_copied_filesystem_generation_relocates_object_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);result=Checkpoints(root,cfg,owner=owner).checkpoint()
            copied=base/'lambda-copy';shutil.copytree(cfg.destination,copied);shutil.rmtree(cfg.destination);owner.release()
            generation=copied/'generations'/result['checkpoint']['generation']
            report=restore(generation,base/'new',cfg,owner=owner,apparatus_root=root)
            self.assertEqual(report['recoverable_observations'],1)
            subsequent=Checkpoints(base/'new',cfg,owner=owner).checkpoint()
            self.assertEqual(subsequent['status'],'CHECKPOINT_COMMITTED')

    def test_legacy_storage_metadata_is_unchanged_when_ledger_relocates(self):
        from econ_interp.shared.checkpoint import operational_path
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base)
            archive=root/'artifacts/archive';archive.mkdir();write_json(archive/'storage.json',{'async_ledger':str(root/'artifacts/upload.sqlite')})
            original=(archive/'storage.json').read_bytes()
            result=Checkpoints(root,cfg,owner=owner).checkpoint();owner.release()
            restore(result['checkpoint'],base/'new',cfg,owner=owner,apparatus_root=root)
            self.assertEqual((base/'new/artifacts/archive/storage.json').read_bytes(),original)
            self.assertEqual(operational_path(base/'new/artifacts/archive',str(root/'artifacts/upload.sqlite')), (base/'new/artifacts/upload.sqlite').resolve())


class ShutdownTests(unittest.TestCase):
    def test_stop_marker_fences_other_process_binding(self):
        import os
        import econ_interp.shared.checkpoint as recovery
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp));config=Path(tmp)/'cfg.json';write_json(config,cfg.model_dump())
            write_json(root/'.recovery/owner-session.json',owner.value)
            with patch.dict(os.environ,{'Y1_ROOT':str(root),'Y1_CHECKPOINT_CONFIG':str(config)}),patch.object(recovery,'_runtime',None):
                service=recovery.bind_runtime(root,cfg)
                result=service.checkpoint(stop=True)
                self.assertEqual(result['status'],'CHECKPOINT_STOPPED')
                # A different worker has its own runtime object, but the same bound epoch.
                worker=Checkpoints(root,cfg,owner=owner)
                with patch.object(recovery,'_runtime',worker):
                    with self.assertRaisesRegex(ValueError,'stopped'):write_json(root/'artifacts/new-forward.json',{})
                self.assertFalse((root/'artifacts/new-forward.json').exists())

    def test_restore_is_independent_of_exported_runtime_environment(self):
        import os
        import econ_interp.shared.checkpoint as recovery
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);root,cfg,owner=fixture(base);result=Checkpoints(root,cfg,owner=owner).checkpoint();owner.release()
            config=base/'cfg.json';write_json(config,cfg.model_dump())
            with patch.dict(os.environ,{'Y1_ROOT':str(root),'Y1_CHECKPOINT_CONFIG':str(config)}),patch.object(recovery,'_runtime',None):
                report=restore(result['checkpoint'],base/'new',cfg,owner=owner,apparatus_root=root)
                self.assertEqual(report['status'],'RESTORED')


class InputClosureTests(unittest.TestCase):
    def test_missing_constructed_inputs_block_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp));path=root/'artifacts/job/records/identity.json'
            value=read_json(path);value['inputs']['run']['stimuli_path']='missing-inputs';value['hash']=digest(value['inputs']);write_json(path,value)
            with self.assertRaisesRegex(ValueError,'Missing constructed input'):Checkpoints(root,cfg,owner=owner).checkpoint()
            self.assertIsNone(owner.read()[0]['latest'])

    def test_target_dependency_lock_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,cfg,owner=fixture(Path(tmp))
            (root/'requirements').mkdir();(root/'requirements/linux-nvidia.lock').write_text('fixture-target==1\n')
            path=root/'artifacts/job/records/identity.json';value=read_json(path)
            value['inputs']['run']['dependency_lock_path']='requirements/linux-nvidia.lock'
            value['hash']=digest(value['inputs']);write_json(path,value)
            result=Checkpoints(root,cfg,owner=owner).checkpoint()
            _,manifest,_=read_checkpoint(result['checkpoint'],cfg)
            self.assertIn('requirements/linux-nvidia.lock',manifest['files'])

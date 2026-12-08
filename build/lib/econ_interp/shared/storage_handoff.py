# Wiring: Verifies job/score/archive dependencies for sweep model barriers; publishes immutable
# S3 handoffs and restores files for offline readers. Called by scripts/run_sweep.py,
# econ_interp.shared.handoff, among other consumers.
"""Declared collection closure and immutable model durability barriers."""
from econ_interp.shared.intact import entries as archive_entries
from pathlib import Path
from econ_interp.shared.io import canonical, digest, file_hash, read_json, read_parquet, write_json
from econ_interp.shared.storage import S3, contained, verify_object, StoragePolicy


def dependencies(chunk):
    return chunk['recipe']['inputs'] if 'recipe' in chunk else [chunk]


def job_closure(root, run, object_sink=None, *, verify_current_inputs=True):
    """Verify configured units and score/index joins without running inference."""
    root=Path(root); output=contained(root,run.output_path)
    complete=read_json(output/'complete.json')
    identity=read_json(output/'records/identity.json')
    if identity['hash']!=digest(identity['inputs']) or complete['identity']!=identity['hash']:
        raise ValueError('Completed job identity is corrupt')
    if identity['inputs'].get('run') != run.model_dump(exclude={'resume'}):
        raise ValueError('Completed identity configuration changed')
    if run.purpose=='study' and verify_current_inputs:
        from econ_interp.shared.collection import inputs
        _,_,current=inputs(root,run)  # metadata/eligibility only; no model load
        for field,value in current.items():
            if field!='git_commit' and identity['inputs'].get(field)!=value:
                raise ValueError('Completed job has stale source/input identity: '+field)
    if (complete['status']!=('PASS' if run.purpose=='study' else 'COMPLETE_EXPLORATORY') or complete['condition']!=run.context_mode
            or read_json(output/'resolved_config.json')!=run.model_dump(exclude={'resume'})):
        raise ValueError('Completed job does not match the configured run')
    files={}; objects={}
    def add(path):
        path=Path(path).resolve()
        if not path.is_relative_to(root.resolve()): raise ValueError('Escaping handoff file')
        files[str(path.relative_to(root.resolve()))]={'sha256':file_hash(path),'size_bytes':path.stat().st_size}
    for name in ('complete.json','resolved_config.json','records/identity.json'):
        add(output/name)
    rows=[]
    if not complete['results_sha256']: raise ValueError('No score files in completed job')
    for name,sha in complete['results_sha256'].items():
        path=contained(output,name)
        if file_hash(path)!=sha: raise ValueError('Score integrity mismatch')
        add(path); rows.extend(read_parquet(path))
    if complete.get('fleet_shards'):
        if complete['fleet_shards']!=identity['inputs'].get('fleet_shards'):
            raise ValueError('Fleet shard manifest identity changed')
        from econ_interp.shared.config import RunConfig
        child_rows={};locations={}
        for value in complete['fleet_shards']:
            child=RunConfig.model_validate(value)
            if child.context_mode!=run.context_mode or child.model_config_path!=run.model_config_path or child.phase!=run.phase:
                raise ValueError('Fleet reducer crosses model/condition/phase')
            closure=job_closure(root,child,object_sink,verify_current_inputs=verify_current_inputs)
            files.update(closure['files'])
            for obj in closure['objects']: objects[obj['key']]=obj
            child_output=contained(root,child.output_path)
            for name,sha in read_json(child_output/'complete.json')['results_sha256'].items():
                for row in read_parquet(contained(child_output,name)):
                    if row['id'] in child_rows: raise ValueError('Duplicate fleet shard observation')
                    child_rows[row['id']]=row
                    locations[row['id']]=str(Path(child.output_path)/('residuals' if run.context_mode=='independent' else str(Path('recordings')/row['id'])))
        if run.context_mode=='joint':
            from econ_interp.shared.joint import turn_key
            schedule=read_json(output/'sequence_manifest.json')
            expected={turn_key(s['id'],i,p) for s in schedule['sequences'] for i,p in enumerate(s['prompt_ids'])}
            from econ_interp.shared.release import verify_joint_handoff
            verify_joint_handoff(output)
            for name in ('sequence_manifest.json','transcripts.json','handoff.json'): add(output/name)
        else: expected=set(identity['inputs']['selection']['selected_prompt_ids'])
        if set(child_rows)!=expected or len(rows)!=len(expected) or complete['prompt_count']!=len(rows):
            raise ValueError('Fleet coverage is incomplete')
        for row in rows:
            if child_rows.pop(row['id'],None)!=row: raise ValueError('Fleet canonical score differs from shard')
            score_path=output/'records'/(('exploratory-' if row['id'].startswith('exploratory-') else '')+digest(row['id'])+'.json')
            score=read_json(score_path)
            if score['record']!=row or score['sha256']!=digest(row): raise ValueError('Fleet score join mismatch')
            add(score_path)
        if read_json(output/'fleet-archives.json')!=locations:raise ValueError('Fleet archive locations differ from shard provenance')
        add(output/'fleet-archives.json')
        return {'identity':complete['identity'],'condition':run.context_mode,'units':sorted(expected),'files':files,'objects':list(objects.values())}
    if run.context_mode=='joint':
        from econ_interp.shared.joint import turn_key
        schedule=read_json(output/'sequence_manifest.json')
        expected=[turn_key(s['id'],i,p) for s in schedule['sequences'] for i,p in enumerate(s['prompt_ids'])]
        from econ_interp.shared.release import verify_joint_handoff
        verify_joint_handoff(output)
        for name in ('sequence_manifest.json','transcripts.json','handoff.json'): add(output/name)
    else:
        expected=identity['inputs']['selection']['selected_prompt_ids']
    actual=[r['id'] for r in rows]
    if len(actual)!=len(set(actual)) or set(actual)!=set(expected) or complete['prompt_count']!=len(actual):
        raise ValueError('Completed job does not cover exactly the requested units')
    archives={}
    for row in rows:
        if row['split'] not in {'pilot-inference':{'pilot'},'profile-inference':{'profile'},'train-validation-inference':{'train','validation'}}[run.phase]:
            raise ValueError('Ineligible split in model handoff')
        record_id=('exploratory-' if run.purpose=='exploratory' and not row['id'].startswith('exploratory-') else '')+row['id']
        prefix='exploratory-' if record_id.startswith('exploratory-') else ''
        score_path=output/'records'/(prefix+digest(record_id)+'.json')
        score=read_json(score_path)
        if score['id']!=record_id or score['sha256']!=digest(row) or score['record']!=row:
            raise ValueError('Score record join mismatch')
        add(score_path)
        archive=output/'residuals' if run.context_mode=='independent' else output/'recordings'/row['id']
        refs=row['archive_records']
        if bool(refs)!=(run.capture!='off'): raise ValueError('Missing or undeclared capture')
        expected_count=1+(len(row['prompt']['candidates'] or row['prompt']['labels']) if run.recording.trajectories=='all_candidates' else 0)
        if refs and len(refs)!=expected_count: raise ValueError('Incomplete candidate trajectory coverage')
        for ref in refs:
            path=archive/'records'/(('exploratory-' if ref['id'].startswith('exploratory-') else '')+digest(ref['id'])+'.json')
            obj=read_json(path); record=obj['record']
            if obj['id']!=ref['id'] or obj['sha256']!=digest(record) or ref['sha256']!=digest(record):
                raise ValueError('Trajectory record join mismatch')
            if record['metadata']['prompt_id']!=row['id'] or record['metadata']['split']!=row['split']:
                raise ValueError('Trajectory metadata mismatch')
            from econ_interp.shared.cache.cache import verify_record
            verify_record(archive,record)
            add(path)
            archives.setdefault(archive,set()).add(ref['id'])
            for chunk in archive_entries(record):
                for dep in dependencies(chunk):
                    if 'object' in dep:
                        if object_sink is not None: object_sink(dep['object'])
                        else: objects[dep['object']['key']]=dep['object']
                    else: add(contained(archive,dep['file']))
    for archive, ids in archives.items():
        archive_identity=read_json(archive/'records/identity.json')
        if archive_identity['hash']!=digest(archive_identity['inputs']): raise ValueError('Archive identity mismatch')
        if archive_identity['inputs']['run_identity']!=complete['identity']:
            raise ValueError('Cross-run archive dependency')
        if run.storage is not None:
            from econ_interp.shared.storage import object_policy
            if object_policy(archive)!=run.storage: raise ValueError('Archive storage policy mismatch')
        if ids!={t['id'] for t in archive_identity['inputs']['trajectories']}:
            raise ValueError('Declared archive trajectory omitted from handoff')
        for name in ('records/identity.json','storage.json','cache_estimate.json'):
            if (archive/name).exists(): add(archive/name)
    if complete.get('response_format_summary_file'): add(contained(output,complete['response_format_summary_file']['path']))
    return {'identity':complete['identity'],'condition':run.context_mode,'units':actual,
            'files':files,'objects':list(objects.values())}


def _sync_model(root, policy, sweep_identity, phase, model, jobs, ledger, db, *, single_job=False):
    """A failed closure/upload never advances the next model or deletes metadata."""
    from econ_interp.shared.storage import destination, destination_uri
    root=Path(root).resolve(); remote=destination(policy) if policy.backend == 'filesystem' else S3(policy)
    parallel=any(getattr(j['run'],'parallel',None) is not None for j in jobs)
    if parallel or policy.transfer_interval_seconds is not None:
        from econ_interp.shared.storage_async import transport
        remote=transport(policy)
    key=f'{policy.prefix}/{sweep_identity}/{phase}/{model}/handoff.json'
    state_path=Path(ledger)/f'{model}-sync.json'
    def state(status, **extra):
        if single_job: status = status.replace('MODEL_', 'JOB_', 1)
        write_json(state_path,{'schema_version':1,'model':model,'phase':phase,'status':status,
                               'uri':destination_uri(policy,key),**extra})
    # The object graph can contain millions of refs; keep its deduplication
    # index on disk rather than retaining the whole graph in Python memory.
    db.execute('CREATE TABLE IF NOT EXISTS objects (key TEXT PRIMARY KEY, ref TEXT NOT NULL, size INTEGER NOT NULL)')
    db.execute('DELETE FROM objects'); db.commit()
    def remember(ref):
        db.execute('INSERT OR REPLACE INTO objects VALUES (?,?,?)',(ref['key'],canonical(ref).decode(),ref['size_bytes']))
    state('MODEL_COLLECTING')
    try:
        closure=[job_closure(root,j['run'],object_sink=remember) for j in jobs]
        db.commit()
    except BaseException:
        db.close()
        raise
    if not single_job and [c['condition'] for c in closure]!=['independent','joint']:
        raise ValueError('Model handoff requires independent then joint')
    state('MODEL_COLLECTION_COMPLETE')
    state('MODEL_SYNCING')
    files={}
    for job in closure:
        files.update(job['files'])
        for ref in job['objects']: remember(ref)
    # Explicit source/dependency allowlist. Never sweep caches, secrets, preflight
    # directories or unrelated outputs into the handoff.
    for directory in ('src','scripts','config','decisions','prereg','requirements'):
        for path in sorted((root/directory).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in {'.py','.yaml','.yml','.json','.md','.lock','.sh','.slurm'}:
                if not path.resolve().is_relative_to(root): raise ValueError('Escaping source dependency')
                files[str(path.relative_to(root))]={'sha256':file_hash(path),'size_bytes':path.stat().st_size}
    for name in ('requirements.lock','requirements.in','pyproject.toml','PLAN.md','AGENTS.md'):
        path=root/name
        files[name]={'sha256':file_hash(path),'size_bytes':path.stat().st_size}
    # Exact constructed inputs and split manifests are referenced by run config.
    for job in jobs:
        run=job['run']; design=contained(root,run.stimuli_path)
        manifest=read_json(design/'design_manifest.json')
        # Copy only declared construction dependencies byte-for-byte. This is
        # source preservation, never tokenization/scoring of protected inputs.
        identity=read_json(contained(root,run.output_path)/'records/identity.json')['inputs']
        if identity['stimuli_manifest'] != digest(manifest): raise ValueError('Source design changed')
        for name in ('design_manifest.json',*manifest['files']):
            path=contained(design,name)
            sha=file_hash(path)
            if name!='design_manifest.json' and sha!=manifest['files'][name]:
                raise ValueError('Construction dependency integrity mismatch')
            files[str(path.relative_to(root))]={'sha256':sha,'size_bytes':path.stat().st_size}
        if run.split_manifest:
            path=contained(root,run.split_manifest); files[str(path.relative_to(root))]={'sha256':file_hash(path),'size_bytes':path.stat().st_size}
    uploaded={}
    for name,ref in sorted(files.items()):
        path=contained(root,name)
        if path.stat().st_size!=ref['size_bytes'] or file_hash(path)!=ref['sha256']:
            raise ValueError('Artifact changed during handoff')
        # Large metadata/scores are byte-chunked as well, so uploads remain bounded.
        parts=[]
        with path.open('rb') as source:
            while True:
                payload=source.read(policy.max_object_bytes)
                if not payload: break
                sha=__import__('hashlib').sha256(payload).hexdigest()
                tmp=Path(ledger)/'handoff.part'
                from econ_interp.shared.io import atomic_bytes
                atomic_bytes(tmp,payload)
                try: part=remote.put(tmp,f'{policy.prefix}/artifacts/{sweep_identity}/{sha}')
                finally: tmp.unlink(missing_ok=True)
                parts.append(part); remember(part)
        uploaded[name]={**ref,'parts':parts}
    db.commit()
    count,total=db.execute('SELECT COUNT(*), COALESCE(SUM(size),0) FROM objects').fetchone()
    if total>policy.remote_budget_bytes:
        db.close()
        raise OSError('Verified model object closure exceeds the remote allowance')
    index=Path(ledger)/f'{model}-object-index.jsonl'
    try:
        with index.open('wb') as output:
            if parallel or policy.transfer_interval_seconds is not None:
                from econ_interp.shared.storage_async import audit_objects
                count=0;total=0
                for ref in audit_objects(remote,db):
                    count+=1;total+=ref['size_bytes']
                    if total>policy.remote_budget_bytes:raise OSError('Verified closure including receipts exceeds remote allowance')
                    output.write(canonical(ref)+b'\n')
            else:
                for (serialized,) in db.execute('SELECT ref FROM objects ORDER BY key'):
                    ref=__import__('json').loads(serialized); remote.verify(ref)
                    output.write(serialized.encode()+b'\n')
    finally:
        db.close()
    state('MODEL_REMOTE_VERIFIED',objects=count,bytes=total)
    index_parts=[]
    with index.open('rb') as stream:
        while payload:=stream.read(policy.max_object_bytes):
            from econ_interp.shared.io import atomic_bytes
            tmp=Path(ledger)/'index.part'; atomic_bytes(tmp,payload)
            try: index_parts.append(remote.put(tmp,f'{policy.prefix}/indexes/{sweep_identity}/{file_hash(tmp)}'))
            finally: tmp.unlink(missing_ok=True)
    manifest={'schema_version':1,'kind':'y1.remote_job_handoff' if single_job else 'y1.remote_model_handoff','sweep_identity':sweep_identity,
              'phase':phase,'model':model,'policy':policy.resolved(),
              'jobs':[{k:v for k,v in c.items() if k not in {'files','objects'}} for c in closure],
              'files':uploaded,'object_index':{'sha256':file_hash(index),'size_bytes':index.stat().st_size,'parts':index_parts},
              'scientific_analysis_authorized':False,
              'behavioral_fits':'pending','reconstruction_policy':'exact_stored_bytes_else_raw'}
    local=Path(ledger)/f'{model}-handoff.json'; write_json(local,manifest)
    # Refuse oversized manifest rather than an unbounded upload.
    # The small completion marker references a byte-chunked immutable manifest;
    # even a very large model index never needs an unbounded PUT.
    parts=[]
    with local.open('rb') as stream:
        while payload := stream.read(policy.max_object_bytes):
            from econ_interp.shared.io import atomic_bytes
            sha=__import__('hashlib').sha256(payload).hexdigest()
            tmp=Path(ledger)/'manifest.part'; atomic_bytes(tmp,payload)
            try: parts.append(remote.put(tmp,f'{policy.prefix}/manifests/{sweep_identity}/{sha}'))
            finally: tmp.unlink(missing_ok=True)
    marker_file=Path(ledger)/f'{model}-remote-marker.json'
    write_json(marker_file,{'schema_version':1,'kind':'y1.remote_job_marker' if single_job else 'y1.remote_model_marker',
        'sweep_identity':sweep_identity,'phase':phase,'model':model,'policy':policy.resolved(),
        'manifest':{'sha256':file_hash(local),'size_bytes':local.stat().st_size,'parts':parts}})
    marker=remote.put(marker_file,key)
    state('MODEL_HANDOFF_COMMITTED',marker=marker,objects=count,bytes=total)
    return {'status':'JOB_HANDOFF_COMMITTED' if single_job else 'MODEL_HANDOFF_COMMITTED','uri':destination_uri(policy,key),
            'marker':marker,'identities':[c['identity'] for c in closure],
            'objects':count,'bytes':total}


def sync_model(root, policy, sweep_identity, phase, model, jobs, ledger):
    from econ_interp.shared.checkpoint import commit_guard
    commit_guard()
    import sqlite3
    from contextlib import closing
    with closing(sqlite3.connect(Path(ledger)/f'{model}-objects.sqlite')) as db:
        return _sync_model(root,policy,sweep_identity,phase,model,jobs,ledger,db)


def sync_job(root, run):
    """The same verified closure for an explicitly selected single collection job."""
    import sqlite3
    from contextlib import closing
    output = contained(root, run.output_path)
    identity = read_json(output/'complete.json')['identity']
    ledger = Path(root)/'reports/transfers'/identity
    ledger.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(ledger/'job-objects.sqlite')) as db:
        result = _sync_model(root, run.storage, identity, run.phase, 'single-job',
                            [{'run': run}], ledger, db, single_job=True)
    write_json(ledger/'complete.json', result)
    return result


def materialize_handoff(manifest_path, destination):
    """Recover files and tensor objects into an empty, portable offline package."""
    manifest=read_json(manifest_path)
    if manifest.get('schema_version')==1 and manifest.get('kind') in {'y1.remote_model_marker','y1.remote_job_marker'}:
        import tempfile
        data=dict(manifest['policy']); data.pop('bucket_arn'); data.pop('object_arn')
        from econ_interp.shared.storage import destination as storage_destination
        policy=StoragePolicy.model_validate(data)
        remote=storage_destination(policy) if policy.backend == 'filesystem' else S3(policy)
        with tempfile.TemporaryDirectory() as work:
            path=Path(work)/'manifest.json'
            with path.open('wb') as output:
                for part in manifest['manifest']['parts']:
                    fragment=Path(work)/'part'; remote.get(part,fragment)
                    with fragment.open('rb') as stream: __import__('shutil').copyfileobj(stream,output)
                    fragment.unlink()
            if path.stat().st_size!=manifest['manifest']['size_bytes'] or file_hash(path)!=manifest['manifest']['sha256']:
                raise ValueError('Remote manifest checksum mismatch')
            decoded=read_json(path)
            if decoded.get('kind') != manifest['kind'].replace('_marker','_handoff'):
                raise ValueError('Remote marker/handoff kind mismatch')
            if any(decoded.get(k)!=manifest.get(k) for k in ('sweep_identity','phase','model','policy')):
                raise ValueError('Remote marker identity mismatch')
            return materialize_handoff(path,destination)
    if manifest.get('schema_version')!=1 or manifest.get('kind') not in {'y1.remote_model_handoff','y1.remote_job_handoff'}:
        raise ValueError('Unsupported remote handoff schema')
    destination=Path(destination)
    if destination.exists() and any(destination.iterdir()): raise ValueError('Materialize requires an empty destination')
    destination.mkdir(parents=True,exist_ok=True)
    data=dict(manifest['policy']); data.pop('bucket_arn'); data.pop('object_arn')
    from econ_interp.shared.storage import destination as storage_destination
    policy=StoragePolicy.model_validate(data)
    remote=storage_destination(policy) if policy.backend == 'filesystem' else S3(policy)
    for part in manifest.get('object_index',{}).get('parts',[]): remote.verify(part)
    for name,ref in manifest['files'].items():
        path=contained(destination,name); path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('wb') as output:
            for part in ref['parts']:
                tmp=destination/'download.partial'
                try:
                    remote.get(part,tmp)
                    with tmp.open('rb') as stream: __import__('shutil').copyfileobj(stream,output)
                finally: tmp.unlink(missing_ok=True)
        if path.stat().st_size!=ref['size_bytes'] or file_hash(path)!=ref['sha256']:
            raise ValueError('Materialized file integrity mismatch')
    # Recreate each referenced local object at its declared archive-relative path.
    for name in manifest['files']:
        if '/records/' not in name or not name.endswith('.json') or name.endswith('/identity.json'): continue
        obj=read_json(destination/name)
        if not archive_entries(obj.get('record',{})): continue
        archive=(destination/name).parent.parent
        for chunk in archive_entries(obj['record']):
            for ref in dependencies(chunk):
                if 'object' not in ref: continue
                path=contained(archive,ref['file']); path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists(): remote.get(ref['object'],path)
    from econ_interp.shared.cache.cache import verify_record
    for name in manifest['files']:
        if '/records/' in name and name.endswith('.json') and not name.endswith('/identity.json'):
            obj=read_json(destination/name)
            if archive_entries(obj.get('record',{})): verify_record((destination/name).parent.parent,obj['record'])
    return {'status':'MATERIALIZED','analysis_authorized':False}

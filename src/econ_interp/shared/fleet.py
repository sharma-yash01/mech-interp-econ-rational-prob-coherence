"""Phase-scoped fleet coordinator, fenced tasks and independently runnable workers.

No cloud provisioning. One authenticated coordinator owns SQLite on local disk;
remote hosts exchange immutable artifacts through the configured S3 backend.
"""
from contextlib import contextmanager, closing, nullcontext
from pathlib import Path
import hmac
import json
import os
import sqlite3
import threading
import time
import urllib.request
from urllib.error import HTTPError

from econ_interp.shared.config import FLEET_DEFAULTS, RunConfig, parallel_settings
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json, read_parquet, write_json, write_parquet, RecordStore, source_hash
from econ_interp.shared.storage import contained, single_writer


def settings(): return dict(FLEET_DEFAULTS)


class LeaseLost(ValueError):
    """The coordinator has fenced this attempt."""


class Ledger:
    def __init__(self, path, identity=None, capacity=None):
        self.path=Path(path).resolve(); self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.db() as db:
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS tasks (id TEXT PRIMARY KEY, model TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT NOT NULL, dependencies TEXT NOT NULL, cost REAL NOT NULL, state TEXT NOT NULL, attempt INTEGER NOT NULL, owner TEXT, expires REAL NOT NULL, result TEXT, error TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS io_leases (id TEXT PRIMARY KEY, expires REAL NOT NULL, kind TEXT NOT NULL)')
            if identity is not None:
                value=canonical({'identity':identity,'capacity':capacity}).decode()
                old=db.execute('SELECT value FROM metadata WHERE key=?',('identity',)).fetchone()
                if old is not None and old[0]!=value: raise ValueError('Fleet identity/capacity mismatch')
                db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)',('identity',value))

    @contextmanager
    def db(self, admission_required=True):
        from econ_interp.shared.checkpoint import admission
        with (admission() if admission_required else nullcontext()), closing(sqlite3.connect(self.path,timeout=settings()['sqlite_timeout_seconds'])) as db, db:
            db.row_factory=sqlite3.Row; db.execute('PRAGMA synchronous=FULL'); yield db

    def add(self, ident, model, kind, payload, dependencies, cost):
        values=(ident,model,kind,canonical(payload).decode(),canonical(dependencies).decode(),float(cost),'READY',0,None,0,None,None)
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO tasks VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',values)
            old=db.execute('SELECT * FROM tasks WHERE id=?',(ident,)).fetchone()
            if any(old[k]!=values[i] for i,k in enumerate(('id','model','kind','payload','dependencies','cost'))):
                raise ValueError('Fleet task definition changed')

    def claim(self, owner, resident=None, kinds=None, recovery_host=None):
        from econ_interp.shared.checkpoint import runtime
        if runtime() is not None and runtime().stopped: return None
        now=time.time()
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute("SELECT 1 FROM tasks WHERE state='FAILED' LIMIT 1").fetchone(): return None
            failed=list(db.execute("SELECT id,attempt FROM tasks WHERE state IN ('RUNNING','FINALIZING') AND expires<?",(now,)))
            for row in failed:
                db.execute('UPDATE tasks SET state=?,owner=NULL WHERE id=?',('FAILED' if row['attempt']>=settings()['attempts'] else 'READY',row['id']))
            capacity=json.loads(db.execute('SELECT value FROM metadata WHERE key=?',('identity',)).fetchone()[0])['capacity']
            active=db.execute("SELECT COUNT(*) FROM tasks WHERE state='RUNNING' AND kind='collect'").fetchone()[0]
            complete={r[0] for r in db.execute("SELECT id FROM tasks WHERE state='COMPLETE'")}
            active_models={r[0] for r in db.execute("SELECT model FROM tasks WHERE state='RUNNING' AND kind='collect'")}
            placements = {}
            if db.execute("SELECT 1 FROM sqlite_master WHERE name='recovery_task_hosts'").fetchone():
                placements = {r[0]: json.loads(r[1]) for r in db.execute('SELECT task_id,hosts FROM recovery_task_hosts')}
            recovery_host = 'host:'+recovery_host if recovery_host is not None else 'coordinator'
            ready=[dict(r) for r in db.execute("SELECT * FROM tasks WHERE state='READY'")
                   if set(json.loads(r['dependencies']))<=complete and (kinds is None or r['kind'] in kinds)
                   and (r['id'] not in placements or recovery_host in placements[r['id']])
                   and (r['kind']!='collect' or capacity is None or active<capacity)]
            if not ready: return None
            # Remaining work first, with affinity as deterministic tie breaker.
            remaining={r['model']:sum(v['cost'] for v in ready if v['model']==r['model']) for r in ready}
            task=min(ready,key=lambda r:(r['kind']=='collect' and r['model'] in active_models,r['model']!=resident,-remaining[r['model']],-r['cost'],r['id']))
            attempt=task['attempt']+1
            db.execute("UPDATE tasks SET state='RUNNING',attempt=?,owner=?,expires=? WHERE id=?",(attempt,owner,now+settings()['lease_seconds'],task['id']))
            task.update(attempt=attempt,owner=owner,payload=json.loads(task['payload']))
            return task

    def heartbeat(self, ident, owner, attempt):
        with self.db() as db:
            cursor=db.execute("UPDATE tasks SET expires=? WHERE id=? AND state IN ('RUNNING','FINALIZING') AND owner=? AND attempt=? AND expires>?",(time.time()+settings()['lease_seconds'],ident,owner,attempt,time.time()))
            if cursor.rowcount!=1: raise LeaseLost('Task lease was lost')

    def finish(self, ident, owner, attempt, result=None, error=None):
        state = 'FAILED' if error else 'COMPLETE'
        payload = canonical(result).decode() if result is not None else None
        with self.db() as db:
            cursor=db.execute("UPDATE tasks SET state=?,result=?,error=?,expires=0 WHERE id=? AND state IN ('RUNNING','FINALIZING') AND owner=? AND attempt=? AND expires>?",
                (state,payload,error,ident,owner,attempt,time.time()))
            if cursor.rowcount != 1:
                committed = db.execute("SELECT state,result,error FROM tasks WHERE id=? AND owner=? AND attempt=?",
                                       (ident,owner,attempt)).fetchone()
                # A reply can be lost after SQLite commits. Only an identical receipt is idempotent.
                if committed is None or tuple(committed) != (state, payload, error):
                    raise LeaseLost('Stale task attempt cannot commit')

    def produced(self,ident,owner,attempt):
        with self.db() as db:
            cursor=db.execute("UPDATE tasks SET state='FINALIZING' WHERE id=? AND state IN ('RUNNING','FINALIZING') AND owner=? AND attempt=? AND expires>?",(ident,owner,attempt,time.time()))
            if cursor.rowcount!=1:raise LeaseLost('Stale inference completion')

    def status(self,detail=True):
        with self.db() as db:
            counts={r[0]:r[1] for r in db.execute('SELECT state,COUNT(*) FROM tasks GROUP BY state')}
            rows=[dict(r) for r in db.execute('SELECT id,model,kind,state,attempt,owner,error FROM tasks ORDER BY id')] if detail else None
            meta=json.loads(db.execute('SELECT value FROM metadata WHERE key=?',('identity',)).fetchone()[0])
        result={'status':'FAILED' if counts.get('FAILED') else 'PHASE_COMPLETE' if counts and counts.get('COMPLETE')==sum(counts.values()) else 'RUNNING',
                'counts':counts,'elastic':meta['identity'].get('schema_version') == 2,'scientific_gate_evidence':False,'storage_policy':meta['identity'].get('sweep',{}).get('storage')}
        from econ_interp.shared.checkpoint import runtime
        if runtime() is not None:
            result['recovery']=runtime().status()
            if runtime().stopped: result['status']='CHECKPOINT_STOPPED'
        if detail:result['tasks']=rows
        return result

    def result(self, ident):
        with self.db() as db: row=db.execute("SELECT result FROM tasks WHERE id=? AND state='COMPLETE'",(ident,)).fetchone()
        if row is None: raise ValueError('Task dependency is not complete')
        return json.loads(row[0])

    def acquire_io(self,ident,kind):
        if kind not in {'payload','completion'}:raise ValueError('Unknown S3 request kind')
        # Authenticated transport accounting must remain available while the
        # collection barrier is held; fencing it would recursively request S3.
        with self.db(admission_required=False) as db:
            db.execute('BEGIN IMMEDIATE');db.execute('DELETE FROM io_leases WHERE expires<?',(time.time(),))
            total=db.execute('SELECT COUNT(*) FROM io_leases').fetchone()[0]
            payload=db.execute("SELECT COUNT(*) FROM io_leases WHERE kind='payload'").fetchone()[0]
            cfg=settings()
            if total>=cfg['maximum_s3_requests'] or kind=='payload' and payload>=cfg['maximum_s3_requests']-cfg['reserved_completion_requests']:return False
            db.execute('INSERT OR REPLACE INTO io_leases VALUES (?,?,?)',(ident,time.time()+cfg['lease_seconds'],kind))
        return True

    def release_io(self,ident):
        with self.db(admission_required=False) as db:db.execute('DELETE FROM io_leases WHERE id=?',(ident,))


def plan(root,sweep,phase,gpus):
    """Weight-free complete roster expansion into stable whole-dependency shards."""
    from econ_interp.shared.sweep import jobs,output_root,inspect,inside
    from econ_interp.shared.collection import inputs
    from econ_interp.shared.config import load
    from econ_interp.shared.sweep import JointPolicy
    if type(gpus) is not int or not 0<gpus<=settings()['maximum_gpus']: raise ValueError('Unsupported fleet size')
    groups_per = settings()["groups_per_shard"]
    if type(groups_per) is not int or groups_per < 1:
        raise ValueError("Elastic fleet requires a declared positive shard size")
    parallel = parallel_settings()
    if parallel["maximum_capture_bytes"] is None:
        parallel["maximum_capture_bytes"] = settings()["elastic_batch_bytes"]
    suffix=digest([2, parallel, groups_per, source_hash(), sweep.model_dump()])
    sweep=sweep.model_copy(update={'output_path':sweep.output_path+'-parallel-'+suffix})
    check=inspect(root,sweep,phase)
    if check['gaps']: raise Blocked('Fleet inputs are unresolved: '+str(check['gaps']))
    capacity=None
    if sweep.storage is not None and sweep.storage.remote and sweep.capture!='off':
        from econ_interp.shared.storage_estimate import estimate_sweep
        estimate=estimate_sweep(root,sweep,phase)
        required=sum(row[k]['raw_required_bytes'] for row in estimate['models'] for k in ('independent','joint_context_upper_bound'))
        if required>sweep.storage.remote_budget_bytes:
            raise OSError('Complete fleet phase raw-fallback bound exceeds the declared remote allowance')
        capacity={'raw_fallback_bytes':required,'remote_allowance_bytes':sweep.storage.remote_budget_bytes,'estimate_sha256':digest(estimate)}
    expanded=jobs(root,sweep,phase); tasks=[]
    for job in expanded:
        job['run']=RunConfig.model_validate({**job['run'].model_dump(),'parallel':parallel,
            'batch_size':parallel['maximum_batch_size'],'candidate_batch_size':parallel['candidate_batch_size']})
    bindings={}
    for j in expanded:
        if j['condition']=='independent':
            _,_,value=inputs(root,j['run']);bindings[j['model']]={k:v for k,v in value.items() if k!='git_commit'}
    identity={'sweep':sweep.model_dump(),'source_sha256':source_hash(),'phase':phase,'schema_version':2,'input_bindings':bindings,
        'parallel':parallel,'groups_per_shard':groups_per,'runs':[j['run'].model_dump() for j in expanded]}
    plan_hash=digest(identity)
    for member in sweep.models:
        pair=[j for j in expanded if j['model']==member.id]
        independent,joint=pair
        _,records,source=inputs(root,independent['run'])
        # Union the existing dependency units with the requested joint groups.
        from econ_interp.stage0.stimuli.subset import select_units
        policy=load(inside(root,joint['joint_policy']),JointPolicy)
        _,original=select_units(records)
        original_unit={p:key for key,u in original['units'].items() for p in u['problem_ids']}
        def group(row):
            if policy.group_by == "profile_dataset":
                formal = row.get("formal", {})
                return digest([row["family"], formal.get("dataset_id") or row["matched_set_id"],
                               row.get("wording_id", 0), row["template"], row["frame"], row["order"],
                               row.get("payout_arm"), formal.get("role")])
            return row[policy.group_by]
        augmented=[{**r,'matched_set_id':str(group(r)),'dependency_cluster_id':original_unit[r['problem_id']]} for r in records]
        _,selection=select_units(augmented)
        units=sorted(selection['units'].values(),key=lambda u:tuple(u['problem_ids']))
        size=groups_per
        shards=[sorted({p for u in units[i:i+size] for p in u['problem_ids']}) for i in range(0,len(units),size)]
        independent_ids=[]; joint_ids=[]
        base=str(output_root(sweep)/'_fleet'/plan_hash/member.id/phase)
        for condition,job,ids in [('independent',independent,independent_ids),('joint',joint,joint_ids)]:
            for problems in shards:
                ident=digest([plan_hash,member.id,condition,problems])
                raw=job['run'].model_dump(); raw.update(parallel=parallel,
                    batch_size=parallel['maximum_batch_size'],candidate_batch_size=parallel['candidate_batch_size'],
                    output_path=str(Path(base)/'shards'/ident),
                    shard={'id':ident,'problem_ids':problems,'plan_sha256':plan_hash})
                raw['sequence_manifest']=str(Path(base)/'sequence_manifest.json') if condition=='joint' else None
                run=RunConfig.model_validate(raw)
                ids.append(ident)
                tasks.append({'id':ident,'model':member.id,'kind':'collect','payload':{'run':run.model_dump(),'source_sha256':identity['source_sha256'],
                    'full_run':independent['run'].model_dump(),'input_binding':digest(bindings[member.id]),
                    'baseline_task':member.id+'/independent-reduce' if condition=='joint' else None},
                    'dependencies':[member.id+'/independent-reduce'] if condition=='joint' else [],
                    'cost':sum(len(r['body'])*(1+len(r['candidates'] or r['labels'])) for r in records if r['problem_id'] in problems)})
            tasks.append({'id':member.id+'/'+condition+'-reduce','model':member.id,'kind':'reduce',
                'payload':{'run':job['run'].model_dump(),'shards':ids,'joint_policy':joint['joint_policy'],'base':base},
                'dependencies':list(ids),'cost':len(ids)})
        tasks.append({'id':member.id+'/handoff','model':member.id,'kind':'handoff',
            'payload':{'jobs':[{**j,'run':j['run'].model_dump()} for j in pair]},
            'dependencies':[member.id+'/independent-reduce',member.id+'/joint-reduce'],'cost':0})
    return {'schema_version':2,'status':'FLEET_PLAN_ONLY','identity':identity,'plan_sha256':plan_hash,'gpus':gpus,'phase':phase,'tasks':tasks,'capacity':capacity,'scientific_gate_evidence':False}


def export_files(root,files,policy,namespace):
    """Bounded immutable artifact transfer; no bucket listing or recursive sync."""
    from econ_interp.shared.storage_async import transport
    from econ_interp.shared.io import atomic_bytes
    remote=transport(policy); result={}
    scratch=Path(root)/settings()['ledger_path']/'transfer'/namespace
    scratch.mkdir(parents=True,exist_ok=True)
    for name in sorted(files):
        path=contained(root,name); parts=[]
        with path.open('rb') as stream:
            while payload:=stream.read(policy.max_object_bytes):
                part=scratch/'part'; atomic_bytes(part,payload)
                ref=remote.put(part,f'{policy.prefix}/fleet-artifacts/{namespace}/{file_hash(part)}')
                parts.append(ref)
        result[name]={'sha256':file_hash(path),'size_bytes':path.stat().st_size,'parts':parts}
    # Chunk the manifest too; its size must not grow an unbounded PUT.
    manifest=scratch/'manifest.json'; write_json(manifest,result); parts=[]
    with manifest.open('rb') as stream:
        while payload:=stream.read(policy.max_object_bytes):
            part=scratch/'part'; atomic_bytes(part,payload)
            parts.append(remote.put(part,f'{policy.prefix}/fleet-manifests/{namespace}/{file_hash(part)}'))
    return {'manifest':{'sha256':file_hash(manifest),'parts':parts},'policy':policy.model_dump()}


def import_files(root,bundle):
    from econ_interp.shared.storage import StoragePolicy
    from econ_interp.shared.storage_async import transport
    import tempfile
    policy=StoragePolicy.model_validate(bundle['policy']); remote=transport(policy)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        manifest=Path(directory)/'manifest'
        with manifest.open('wb') as target:
            for i,ref in enumerate(bundle['manifest']['parts']):
                part=Path(directory)/str(i); remote.get(ref,part)
                with part.open('rb') as source: __import__('shutil').copyfileobj(source,target)
        if file_hash(manifest)!=bundle['manifest']['sha256']: raise ValueError('Fleet manifest checksum mismatch')
        files=read_json(manifest)
        for name,value in files.items():
            path=contained(root,name)
            if path.is_file():
                if file_hash(path)==value['sha256']: continue
                raise ValueError('Fleet artifact collides with existing bytes')
            path.parent.mkdir(parents=True,exist_ok=True)
            handle=tempfile.NamedTemporaryFile(dir=path.parent,prefix='.fleet-partial-',delete=False)
            tmp=Path(handle.name)
            with handle as target:
                for i,ref in enumerate(value['parts']):
                    part=Path(directory)/str(i); remote.get(ref,part)
                    with part.open('rb') as source: __import__('shutil').copyfileobj(source,target)
                target.flush();os.fsync(target.fileno())
            if tmp.stat().st_size!=value['size_bytes'] or file_hash(tmp)!=value['sha256']: raise ValueError('Fleet artifact checksum mismatch')
            os.replace(tmp,path)
            from econ_interp.shared.io import sync_directory
            sync_directory(path.parent)
    return list(files)


class Client:
    def __init__(self,endpoint,token,timeout=None):
        self.endpoint=endpoint.rstrip('/'); self.token=token
        self.timeout=settings()['request_timeout_seconds'] if timeout is None else timeout
    def call(self,action,**kwargs):
        request=urllib.request.Request(self.endpoint+'/'+action,data=canonical(kwargs),
            headers={'Authorization':'Bearer '+self.token,'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(request,timeout=self.timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code == 409:
                with exc:
                    detail = json.load(exc)
                if detail.get("code") == "lease_lost":
                    raise LeaseLost(detail["error"]) from exc
            raise


def lease_call(client, action, task, owner, lease, stop, **kwargs):
    """Retry transport failures while the most recent confirmed lease is still live."""
    while not stop.is_set():
        started = time.monotonic()
        if started >= lease[0]:
            break
        try:
            result = client.call(action, ident=task["id"], owner=owner, attempt=task["attempt"], **kwargs)
        except LeaseLost:
            raise
        except OSError as exc:
            if isinstance(exc, HTTPError) and exc.code not in {408, 429} and not 500 <= exc.code <= 599:
                raise
            remaining = lease[0] - time.monotonic()
            if remaining <= 0:
                break
            stop.wait(min(settings()["poll_seconds"], remaining))
        else:
            if action == "heartbeat":
                lease[0] = started + settings()["lease_seconds"]
            return result
    raise LeaseLost("Coordinator lease expired while waiting for " + action)


def serve(ledger,host,port,token,*, supervise=None):
    from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
    if not token: raise ValueError('Set the fleet authentication token outside source')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send_error(401); return
            try:
                length=int(self.headers['Content-Length'])
                if not 0<length<=settings()['http_max_body_bytes']: raise ValueError('Coordinator request exceeds configured bound')
                arguments=json.loads(self.rfile.read(length))
                from econ_interp.shared.checkpoint import runtime
                recovery=runtime()
                methods={} if recovery is None else {'checkpoint':recovery.checkpoint,'recovery-owner':recovery.owner.check}
                method={**methods,'claim':ledger.claim,'heartbeat':ledger.heartbeat,'produced':ledger.produced,'finish':ledger.finish,'status':ledger.status,'result':ledger.result,'acquire-io':ledger.acquire_io,'release-io':ledger.release_io}.get(self.path.lstrip('/'))
                if method is None: raise ValueError('Unknown coordinator action')
                from econ_interp.shared.checkpoint import _local
                _local.status_read=self.path in {'/status','/release-io','/acquire-io'}
                try: result=method(**arguments)
                finally: _local.status_read=False
                value=canonical(result)
                self.send_response(200); self.send_header('Content-Length',str(len(value))); self.end_headers(); self.wfile.write(value)
            except (ValueError,KeyError,TypeError) as exc:
                error = {"error": str(exc)}
                if isinstance(exc, LeaseLost):
                    error["code"] = "lease_lost"
                value=canonical(error); self.send_response(409); self.send_header('Content-Length',str(len(value))); self.end_headers(); self.wfile.write(value)
    class Server(ThreadingHTTPServer):
        def service_actions(self):
            if supervise is not None:
                supervise()
    with Server((host,port),Handler) as server:
        server.serve_forever(poll_interval=settings()['poll_seconds'])


def worker(root,client,owner,device,kind='gpu',draining=None):
    """One GPU worker or CPU reducer. Heartbeat loss fences canonical completion."""
    root=Path(root).resolve()
    from econ_interp.shared.batching import ModelSession
    from concurrent.futures import ThreadPoolExecutor
    session=ModelSession(); resident=None;pending=[]
    pool=ThreadPoolExecutor(max_workers=settings()['maximum_pending_finalizations'])
    try:
        while True:
            from econ_interp.shared.checkpoint import stop_requested
            if stop_requested():return {'status':'CHECKPOINT_STOPPED'}
            if draining is not None and draining.is_set():
                return {"status":"GPU_DRAINED"}
            for future in list(pending):
                if future.done():future.result();pending.remove(future)
            if len(pending)>=settings()['maximum_pending_finalizations']:
                pending.pop(0).result()
            status=client.call('status',detail=False)
            if status['status'] in {'FAILED','PHASE_COMPLETE','CHECKPOINT_STOPPED'}: return status
            if kind=='gpu' and status.get('storage_policy'):
                from econ_interp.shared.storage_async import UploadLedger,options
                policy=status['storage_policy']
                pending_bytes,failed=UploadLedger(Path(root)/options()['ledger_path']).pending()
                if failed:raise OSError('Host uploader failed; refusing new tasks')
                if pending_bytes>policy['spool_bytes']*options()['spool_high_fraction']:
                    time.sleep(settings()['poll_seconds']);continue
            from econ_interp.shared.checkpoint import runtime
            recovery_host = runtime().cfg.host_id if runtime() is not None else None
            claim_started = time.monotonic()
            task=client.call('claim',owner=owner,resident=resident,kinds=['collect'] if kind=='gpu' else ['reduce','handoff'],recovery_host=recovery_host)
            if task is None:
                time.sleep(settings()['poll_seconds']); continue
            stop=threading.Event(); lost=threading.Event()
            lease = [claim_started + settings()['lease_seconds']]
            session.cancelled=lost
            def heartbeat(task=task,stop=stop,lost=lost,lease=lease):
                while not stop.wait(settings()['heartbeat_seconds']):
                    try: lease_call(client, 'heartbeat', task, owner, lease, stop)
                    except Exception: lost.set(); return
            thread=threading.Thread(target=heartbeat,daemon=True); thread.start()
            delegated=False
            try:
                if kind=='gpu':
                    with task_lock(Path(root)/settings()['ledger_path']/'worker-locks'/digest(task['id'])):
                        result=run_task(Path(root),client,task,device,session)
                else:result=run_task(Path(root),client,task,device,session)
                if lost.is_set(): raise ValueError('Coordinator lease lost; result cannot commit')
                if kind=='gpu':
                    lease_call(client, 'produced', task, owner, lease, stop)
                    def finalize(task=task,result=result,stop=stop,lost=lost,thread=thread,lease=lease):
                        try:
                            result=finalize_collection(Path(root),task,result)
                            if lost.is_set():raise ValueError('Finalization lease lost')
                            lease_call(client, 'finish', task, owner, lease, stop, result=result)
                        except BaseException as exc:
                            try:client.call('finish',ident=task['id'],owner=owner,attempt=task['attempt'],error=type(exc).__name__)
                            except Exception:pass
                            raise
                        finally:stop.set();thread.join()
                    pending.append(pool.submit(finalize));delegated=True
                else:lease_call(client, 'finish', task, owner, lease, stop, result=result)
                resident=task['model']
            except BaseException as exc:
                from econ_interp.shared.checkpoint import stop_requested
                if stop_requested(): return {'status':'CHECKPOINT_STOPPED'}
                if draining is not None and draining.is_set():
                    return {"status":"GPU_DRAINED"}
                try: client.call('finish',ident=task['id'],owner=owner,attempt=task['attempt'],error=type(exc).__name__)
                except Exception: pass
                raise
            finally:
                if not delegated:stop.set();thread.join()
    finally:
        session.close();pool.shutdown(wait=True)
        from econ_interp.shared.checkpoint import stop_requested
        if not stop_requested():
            for future in pending:future.result()


def run_task(root,client,task,device,session):
    from econ_interp.shared.collection import execute
    from econ_interp.shared.storage_async import UploadLedger,options
    payload=task['payload']
    if task['kind']=='collect':
        if not __import__('econ_interp.shared.checkpoint',fromlist=['compatible_source']).compatible_source(root,payload['source_sha256']): raise ValueError('Worker source differs from fleet plan')
        from econ_interp.shared.collection import inputs
        _,_,binding=inputs(root,RunConfig.model_validate(payload['full_run']))
        if digest({k:v for k,v in binding.items() if k!='git_commit'})!=payload['input_binding']:
            raise ValueError('Worker model/design/lock/gates differ from fleet plan')
        if payload['baseline_task']:
            baseline=client.call('result',ident=payload['baseline_task'])
            bundle=baseline.get('baseline_bundle') or baseline['bundle']
            if bundle:import_files(root,bundle)
        raw={**payload['run'],'device':device}
        run=RunConfig.model_validate(raw)
        if run.context_mode=='joint':
            # The reducer publishes the full canonical schedule with the baseline.
            pass
        complete=root/run.output_path/'complete.json'
        if complete.exists():
            from econ_interp.shared.storage_handoff import job_closure
            job_closure(root,run);report=read_json(complete)
        else:
            execute(root,run,preflight=True,model_session=session)
            report=execute(root,run,model_session=session)
        return {'run':run.model_dump(),'report':report,'host':os.uname().nodename,'storage_status':'INFERENCE_LOCALLY_COMPLETE'}
    if task['kind']=='reduce': return reduce_job(root,client,task)
    if task['kind']=='handoff':
        from econ_interp.shared.storage_handoff import sync_model
        jobs=[{**j,'run':RunConfig.model_validate(j['run'])} for j in payload['jobs']]
        for job in jobs:
            result=client.call('result',ident=task['model']+'/'+job['condition']+'-reduce')
            if result['bundle']: import_files(root,result['bundle'])
        if jobs[0]['run'].storage and jobs[0]['run'].storage.remote:
            ledger=root/settings()['ledger_path']/'handoff'/digest(task['id']); ledger.mkdir(parents=True,exist_ok=True)
            return sync_model(root,jobs[0]['run'].storage,source_hash(),jobs[0]['phase'],task['model'],jobs,ledger)
        return {'status':'MODEL_LOCAL_HANDOFF_COMPLETE','scientific_gate_evidence':False}
    raise ValueError('Unknown fleet task kind')


@contextmanager
def task_lock(path):
    """A fenced attempt may resume local work only after the old writer exits."""
    deadline=time.monotonic()+settings()['lease_seconds']
    while True:
        lock=single_writer(path)
        try:lock.__enter__();break
        except ValueError:
            if time.monotonic()>=deadline:raise TimeoutError('Previous local task writer is still active')
            time.sleep(settings()['poll_seconds'])
    try:yield
    finally:lock.__exit__(None,None,None)


def finalize_collection(root,task,result):
    from econ_interp.shared.storage_async import UploadLedger,options
    run=RunConfig.model_validate(result['run']);report=result['report']
    if run.storage and run.storage.remote:
        UploadLedger(root/options()['ledger_path']).wait(scope=root/run.output_path)
        report['storage_status']='REMOTE_VERIFIED';write_json(root/run.output_path/'complete.json',report)
        from econ_interp.shared.storage_handoff import job_closure
        closure=job_closure(root,run)
        bundle=export_files(root,closure['files'],run.storage,task['id']+'/'+str(task['attempt']))
    else:bundle=None
    return {**result,'report':report,'bundle':bundle,'storage_status':'SHARD_REMOTE_VERIFIED' if bundle else 'SHARD_LOCAL_COMPLETE'}


def reduce_job(root,client,task):
    root=Path(root).resolve()
    from econ_interp.shared.collection import inputs
    from econ_interp.shared.config_data import parse_data
    from econ_interp.shared.response_protocol import ASSISTANT_PROTOCOLS, GRID_PROTOCOL, collection_summary

    payload=task['payload']; run=RunConfig.model_validate(payload['run'])
    if run.context_mode=='joint':
        baseline=client.call('result',ident=task['model']+'/independent-reduce')
        if baseline['bundle']: import_files(root,baseline.get('baseline_bundle') or baseline['bundle'])
    config,records,identity=inputs(root,run); output=contained(root,run.output_path)
    rows=[]; manifests=[]; files=set(); locations={};numerical_profile=None
    for ident in payload['shards']:
        result=client.call('result',ident=ident)
        if result['bundle']: import_files(root,result['bundle'])
        shard=RunConfig.model_validate(result['run'])
        profile={k:v for k,v in result['report'].get('runtime',{}).items() if k not in {'ram_bytes','os_release','device'}}
        if numerical_profile is not None and profile!=numerical_profile:
            raise ValueError('Shard numerical runtimes differ; explicit compatibility acceptance is required')
        numerical_profile=profile
        from econ_interp.shared.storage_handoff import job_closure
        closure=job_closure(root,shard)
        files.update(closure['files']); manifests.append(shard.model_dump())
        for name,sha in result['report']['results_sha256'].items():
            path=contained(root,shard.output_path)/name
            if file_hash(path)!=sha: raise ValueError('Shard scores changed')
            part=list(read_parquet(path)); rows.extend(part)
            for row in part:
                locations[row['id']]=str(Path(shard.output_path)/('residuals' if run.context_mode=='independent' else str(Path('recordings')/row['id'])))
    if run.context_mode=='joint':
        schedule=read_json(root/(Path(payload['base'])/'sequence_manifest.json'))
        from econ_interp.shared.joint import turn_key
        expected={turn_key(s['id'],i,p) for s in schedule['sequences'] for i,p in enumerate(s['prompt_ids'])}
    else: expected={r['id'] for r in records}
    if len(rows)!=len({r['id'] for r in rows}) or {r['id'] for r in rows}!=expected:
        raise ValueError('Reduced fleet job has missing/duplicate records')
    identity.update(fleet_shards=manifests)
    store=RecordStore(output/'records',identity)
    if run.context_mode=='joint':
        order={turn_key(s['id'],i,p):n for n,(s,i,p) in enumerate((s,i,p) for s in schedule['sequences'] for i,p in enumerate(s['prompt_ids']))}
        rows.sort(key=lambda r:order[r['id']])
    else:rows.sort(key=lambda r:r['id'])
    for row in rows: store.put(row['id'],row)
    write_json(output/'resolved_config.json',run.model_dump(exclude={'resume'}))
    write_json(output/'fleet-archives.json',locations)
    report={'status':'PASS','identity':store.identity,'condition':run.context_mode,'model':config.model_dump(),
        'prompt_count':len(rows),'scientific_gate_evidence':False,'fleet_shards':manifests,'results_sha256':{},
        'runtime':numerical_profile,'storage_status':'SHARDS_REMOTE_VERIFIED' if run.storage and run.storage.remote else 'LOCAL_COMPLETE'}
    if run.response_protocol in ASSISTANT_PROTOCOLS:
        floor = None
        if run.response_protocol == GRID_PROTOCOL:
            floor = parse_data((root/'config/gates.yaml').read_bytes())['behavior']['valid_label_mass_min']
        summary = collection_summary(rows, floor=floor)
        report['response_format_summary'] = summary
        name = 'exploratory-response-format-summary.json' if run.purpose == 'exploratory' else 'response-format-summary.json'
        write_json(output/name, summary)
        report['response_format_summary_file'] = {'path': name, 'sha256': file_hash(output/name)}
    for exploratory in (False,True):
        selected=[r for r in rows if (r['analysis']=='exploratory')==exploratory]
        if selected:
            name='scores_exploratory.parquet' if exploratory else 'scores.parquet'
            report['results_sha256'][name]=write_parquet(output/name,selected)
    if run.context_mode=='joint':
        write_json(output/'sequence_manifest.json',schedule)
        write_json(output/'transcripts.json',[{k:r[k] for k in ('id','joint','next_history','transcript_hash','selected_response')} for r in rows])
        from econ_interp.shared.release import write_joint_handoff
        report['handoff']=write_joint_handoff(output,identity,rows,report)
    write_json(output/'complete.json',report)
    if run.context_mode=='independent':
        from econ_interp.shared.joint import schedule_from_baseline
        from econ_interp.shared.config import load
        from econ_interp.shared.sweep import JointPolicy
        policy=load(root/payload['joint_policy'],JointPolicy)
        schedule=schedule_from_baseline(output,run.output_path,**policy.model_dump(exclude={'schema_version'}))
        schedule_path=Path(payload['base'])/'sequence_manifest.json'; write_json(root/schedule_path,schedule); files.add(str(schedule_path))
    files.update(str(p.relative_to(root)) for p in output.rglob('*') if p.is_file())
    bundle=export_files(root,files,run.storage,digest(task['id'])) if run.storage and run.storage.remote else None
    baseline_bundle=None
    if bundle and run.context_mode=='independent':
        names={str(Path(run.output_path)/name) for name in ('complete.json',*report['results_sha256'])}
        names.add(str(schedule_path))
        baseline_bundle=export_files(root,names,run.storage,digest([task['id'],'baseline']))
    return {'run':run.model_dump(),'report':report,'bundle':bundle,'baseline_bundle':baseline_bundle}

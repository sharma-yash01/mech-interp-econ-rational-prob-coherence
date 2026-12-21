from econ_interp.shared.paths import package_root
"""Portable inference recovery. No provisioning, model loading or gate approval.

A generation is immutable; the owner/epoch/latest tuple is ONE CAS object. This
avoids the race between testing ownership and publishing a separate latest key.
SQLite backups and file copies happen under a bounded host admission barrier.
"""
from econ_interp.shared.intact import entries as archive_entries
from contextlib import contextmanager, closing
from functools import wraps
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
import base64
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid

from econ_interp.shared.config import CheckpointConfig, FLEET_DEFAULTS
from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json, sync_directory
from econ_interp.shared.storage import contained, safe_relative, StoragePolicy

SCHEMA = 1
_local = threading.local()
_runtime = None


def control_json(path, value):
    # Internal recovery metadata is outside the observed run and admission barrier.
    from econ_interp.shared.io import _atomic_bytes
    _atomic_bytes(path, canonical(value)+b'\n')


def internal_operation(function):
    @wraps(function)
    def call(*args,**kwargs):
        previous=getattr(_local,'internal',False)
        _local.internal=True
        try:return function(*args,**kwargs)
        finally:_local.internal=previous
    return call


def load_config(path):
    return CheckpointConfig.model_validate(read_json(path))


def checked_path(root, name):
    """Reject even internal symlinks: a snapshot must not depend on link targets."""
    safe_relative(name)
    path = Path(root)
    for part in Path(name).parts:
        path /= part
        if path.is_symlink(): raise ValueError('Symlink in checkpoint path: '+name)
    return contained(root, name)


def private_name(name):
    parts = Path(name).parts
    return any(p.startswith('.') or p in {'__pycache__', 'venv', 'env', 'credentials', 'node_modules'}
               or p.endswith(('-wal', '-shm', '.pyc', '.partial', '.pem', '.key')) or p.endswith('.lock') and p != 'requirements.lock' and parts[0] != 'requirements'
               or 'token' == p.lower() or p.endswith('.env') for p in parts)


def source_digest(root):
    source = Path(root)/'src'
    return digest({str(p.relative_to(source)): file_hash(p) for p in sorted(source.rglob('*.py'))})


def sqlite_backup(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    # The backup API includes committed WAL pages, never a raw copy of a live WAL.
    with closing(sqlite3.connect(f'{source.as_uri()}?mode=ro', uri=True)) as old, closing(sqlite3.connect(target)) as new:
        old.backup(new, pages=1, progress=lambda *args: deadline_check(), sleep=0)
        new.set_progress_handler(lambda: int(deadline_expired()), 1000)
        if new.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('SQLite snapshot integrity failure')
        new.commit()
    with target.open('rb') as handle: os.fsync(handle.fileno())


class Objects:
    """Filesystem or existing SDK transport; no LIST and no garbage collection."""
    def __init__(self, locator, policy=None, remote=None):
        self.cas_lock = threading.RLock()
        self.locator = str(locator).rstrip('/')
        self.remote = remote
        if self.locator.startswith('s3://'):
            parsed = urlsplit(self.locator)
            self.prefix = parsed.path.lstrip('/')
            safe_relative(self.prefix)
            p = StoragePolicy.model_validate(policy)
            if parsed.netloc != p.bucket: raise ValueError('Checkpoint bucket differs from allowed policy')
            from econ_interp.shared.storage_async import transport
            if remote is None:
                from econ_interp.shared.storage_async import SDK
                self.remote = SDK(p)
                self.remote.check_private()
            else: self.remote = remote
            self.remote.validate_key(self.prefix+'/probe')
        else:
            self.root = Path(self.locator).resolve()
            self.root.mkdir(parents=True, exist_ok=True)

    def put(self, path, name):
        deadline_check()
        safe_relative(name)
        if self.remote: return self.remote.put(path, self.prefix+'/'+name)
        target = checked_path(self.root, name)
        sha = file_hash(path); size = Path(path).stat().st_size
        if target.exists():
            if file_hash(target) != sha or target.stat().st_size != size: raise ValueError('Immutable checkpoint collision')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=target.parent, prefix='.partial-')
            try:
                with os.fdopen(fd, 'wb') as out, open(path, 'rb') as source:
                    copy_stream(source, out); out.flush(); os.fsync(out.fileno()); deadline_check()
                os.link(tmp, target)  # atomic no-replace; same-directory temp, never a cross-mount link
                sync_directory(target.parent)
            except FileExistsError:
                if file_hash(target) != sha: raise ValueError('Immutable checkpoint collision')
            finally: Path(tmp).unlink(missing_ok=True)
        return {'key': name, 'sha256': sha, 'size_bytes': size}

    def verify(self, ref):
        if self.remote: return self.remote.verify(ref)
        path = checked_path(self.root, ref['key'])
        if path.stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
            raise ValueError('Checkpoint object checksum mismatch')

    def get(self, ref, target):
        self.verify(ref)
        if self.remote: self.remote.get(ref, target)
        else: copy_file(checked_path(self.root, ref['key']), target)

    def read(self, name, maximum, version=None):
        if not self.remote:
            path = checked_path(self.root, name)
            if not path.exists(): return None, None
            if path.stat().st_size > maximum: raise ValueError('Checkpoint metadata exceeds bound')
            data = path.read_bytes()
            return json.loads(data), hashlib.sha256(data).hexdigest()
        key = self.prefix+'/'+safe_relative(name)
        try: head = self.remote.head(key, version)
        except FileNotFoundError: return None, None
        if head['ContentLength'] > maximum: raise ValueError('Checkpoint metadata exceeds bound')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'value'
            self.remote.call('get-object', '--key', key, '--checksum-mode', 'ENABLED',
                *(['--version-id', head['VersionId']] if head.get('VersionId') else []), str(path))
            if (path.stat().st_size != head['ContentLength'] or
                base64.b64encode(bytes.fromhex(file_hash(path))).decode() != head.get('ChecksumSHA256')):
                raise ValueError('Checkpoint metadata checksum mismatch')
            return read_json(path), head['ETag']

    def cas(self, name, value, etag):
        # Independent publication lanes share this transport. Serialize local
        # CAS transactions without weakening the cross-process ownership lock.
        with self.cas_lock:
            return self._cas(name, value, etag)

    def _cas(self, name, value, etag):
        deadline_check()
        payload = canonical(value)+b'\n'
        if not self.remote:
            from econ_interp.shared.storage import single_writer
            with single_writer(self.root/'ownership.lock'):
                _, current = self.read(name, max(len(payload), 1 << 20))
                if current != etag: raise FileExistsError('Stale ownership/pointer CAS')
                control_json(checked_path(self.root, name), value)
            return hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'value'; path.write_bytes(payload)
            p = self.remote.policy
            try:
                response = self.remote.call('put-object', '--key', self.prefix+'/'+name,
                    '--body', str(path), '--if-match' if etag else '--if-none-match', etag or '*',
                    '--checksum-algorithm', 'SHA256', '--checksum-sha256', base64.b64encode(hashlib.sha256(payload).digest()).decode(),
                    '--server-side-encryption', p.encryption,
                    *(['--ssekms-key-id', p.kms_key_id] if p.kms_key_id else []))
                return response['ETag']
            except FileExistsError: raise
            except Exception:
                # Lost response: only exact readback establishes our commit.
                current, actual = self.read(name, len(payload))
                if current != value: raise
                return actual


class Ownership:
    def __init__(self, objects, run_id, maximum):
        self.objects = objects; self.run_id = run_id; self.maximum = maximum
        self.name = run_id+'/owner.json'; self.value = None; self.etag = None
        self.lock = threading.RLock()

    def read(self): return self.objects.read(self.name, self.maximum)

    def acquire(self, lease, expected_epoch=None, minimum_epoch=0):
        with self.lock:
            old, etag = self.read()
            if old and old['expires'] > time.time(): raise ValueError('Previous writer still owns an unexpired lease')
            if expected_epoch is not None and (old or {}).get('epoch', 0) != expected_epoch:
                raise ValueError('Ownership epoch changed during restore')
            value = {'schema_version': SCHEMA, 'run_id': self.run_id, 'epoch': max((old or {}).get('epoch', 0), minimum_epoch)+1,
                'owner': uuid.uuid4().hex, 'expires': time.time()+lease, 'latest': (old or {}).get('latest'),
                'previous': (old or {}).get('previous'),
                'checkpoint_reserved_bytes': (old or {}).get('checkpoint_reserved_bytes', 0)}
            self.etag = self.objects.cas(self.name, value, etag); self.value = value
            return value

    def check(self):
        current, etag = self.read()
        if not self.value or not current or any(current[k] != self.value[k] for k in ('run_id', 'epoch', 'owner')) or current['expires'] <= time.time():
            raise ValueError('Recovery ownership lost; publication fenced')
        self.value, self.etag = current, etag
        return current

    def update(self, lease, latest=None, transform=None, **fields):
        with self.lock:
            deadline = time.monotonic()+lease
            parent = self.value.get('latest') if self.value else None
            while True:
                deadline_check()
                self.check()
                if latest is not None and self.value['latest'] != parent:
                    if self.value['latest'] == latest: return self.value
                    raise ValueError('Checkpoint parent changed during publication')
                merged = dict(fields)
                if transform is not None: merged.update(transform(self.value))
                if 'restored_hosts' in merged:
                    merged['restored_hosts'] = sorted(set(self.value.get('restored_hosts', [])) | set(merged['restored_hosts']))
                if 'host_frontiers' in merged:
                    merged['host_frontiers'] = {**self.value.get('host_frontiers', {}), **merged['host_frontiers']}
                value = {**self.value, **merged, 'expires': time.time()+lease}
                if latest is not None: value.update(previous=value['latest'], latest=latest)
                try:
                    self.etag = self.objects.cas(self.name, value, self.etag)
                    self.value = value
                    return value
                except FileExistsError:
                    if time.monotonic() >= deadline: raise TimeoutError('Ownership update contention exceeded lease budget')
                    time.sleep(min(FLEET_DEFAULTS['poll_seconds'], max(0, deadline-time.monotonic())))

    def release(self):
        with self.lock:
            self.check()
            value = {**self.value, 'expires': 0}
            self.etag = self.objects.cas(self.name, value, self.etag); self.value = value

    def reserve_checkpoint(self, lease, charge, capture_bound, budget):
        def reserve(current):
            total = current.get('checkpoint_reserved_bytes', 0)+charge
            if total+capture_bound > budget:
                raise ValueError('Combined capture/checkpoint retention exceeds declared remote budget')
            return {'checkpoint_reserved_bytes': total}
        return self.update(lease, transform=reserve)

    def register_restore(self, lease, host, checkpoint, installation):
        def register(current):
            if current.get('restoring_checkpoint') != checkpoint:
                raise ValueError('Restore registration belongs to another checkpoint')
            key = 'host:'+host if host is not None else 'coordinator'
            installed = dict(current.get('restored_installations', {}))
            if key in installed and installed[key] != installation:
                raise ValueError('This host already registered a different installed recovery')
            if host is not None and host not in current.get('expected_hosts', []):
                raise ValueError('Unexpected restored host')
            installed[key] = installation
            result = {'restored_installations': installed}
            if host is None: result['coordinator_ready'] = True
            else: result['restored_hosts'] = sorted(set(current.get('restored_hosts', [])) | {host})
            return result
        return self.update(lease, transform=register)


@contextmanager
def admission(root=None, exclusive=False, timeout=None):
    root = Path(root or os.environ.get('Y1_ROOT', '.')).resolve()
    if not exclusive and (not os.environ.get('Y1_CHECKPOINT_CONFIG') or getattr(_local, 'depth', 0) or getattr(_local, 'internal', False)):
        yield; return
    directory = root/'.recovery'; directory.mkdir(exist_ok=True)
    deadline = None if timeout is None else time.monotonic()+timeout
    with (directory/'admission.lock').open('a') as handle:
        while True:
            if not exclusive and (directory/'pause.json').exists():
                request = read_json(directory/'pause.json')
                if request['until'] > time.time():
                    time.sleep(FLEET_DEFAULTS['poll_seconds']); continue
            try:
                fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB); break
            except BlockingIOError:
                if deadline is not None and time.monotonic() >= deadline: raise TimeoutError('Checkpoint safe-point deadline exceeded')
                time.sleep(FLEET_DEFAULTS['poll_seconds'])
        _local.depth = 1
        try:
            if not exclusive: fence()
            yield
            if not exclusive: fence()
        finally:
            _local.depth = 0; fcntl.flock(handle, fcntl.LOCK_UN)


@contextmanager
def borrowed_admission():
    """Background capture writes within an already-admitted foreground window.

    Caller must drain all callbacks before leaving that admission; otherwise a
    checkpoint pause can deadlock nested writer admission against its parent.
    This does not bypass ownership fencing or grant new experiment work.
    """
    depth=getattr(_local, 'depth', 0)
    _local.depth=max(1,depth)
    try:
        fence()
        yield
        fence()
    finally:
        _local.depth=depth


def units(iterable, rng_directory=None):
    """Keep admitted forward(s), captures and their score commits in one safe unit."""
    for value in iterable:
        from econ_interp.shared.checkpoint_rng import safe_unit
        with admission(), safe_unit(rng_directory): yield value


def guarded(function):
    @wraps(function)
    def call(*args, **kwargs):
        with admission(): return function(*args, **kwargs)
    return call


def fence():
    if not os.environ.get('Y1_CHECKPOINT_CONFIG') or getattr(_local, 'internal', False): return
    if _runtime is None: raise ValueError('Checkpoint-enabled writer has no bound owner epoch')
    _runtime.owner.check()
    if stop_requested() and not getattr(_local,'status_read',False): raise ValueError('Checkpoint admission stopped')
    if _runtime.stopped and not getattr(_local, 'status_read', False): raise ValueError('Checkpoint-and-stop fenced new work')


def files(root, includes):
    found = {}
    for name in includes:
        base = checked_path(root, name)
        if not base.exists(): raise ValueError('Missing checkpoint input: '+name)
        for path in sorted(base.rglob('*')) if base.is_dir() else [base]:
            rel = path.relative_to(root).as_posix()
            if private_name(rel): continue
            checked_path(root, rel)
            if path.is_file(): found[rel] = path
    return found


def validate_frontier(root):
    """Verify partial score/capture closure and exact committed joint parent chains."""
    root = Path(root).resolve(); frontier = {}; remote = {}; stores = {}
    if any(root.rglob('recovery-state/rng-unresolved.json')):
        raise ValueError('Unresolved stochastic state cannot enter a recovery checkpoint')
    for identity_path in sorted(root.rglob('records/identity.json')):
        identity = read_json(identity_path)
        if identity['hash'] != digest(identity['inputs']): raise ValueError('Corrupt record identity')
        records = {}
        for path in sorted(identity_path.parent.glob('*.json')):
            if path.name == 'identity.json': continue
            obj = read_json(path)
            if obj['sha256'] != digest(obj['record']) or obj['id'] in records: raise ValueError('Corrupt/duplicate committed record')
            if path.name != ('exploratory-' if obj['id'].startswith('exploratory-') else '')+digest(obj['id'])+'.json':
                raise ValueError('Record filename/ID mismatch')
            records[obj['id']] = obj
        stores[identity_path.parent.parent] = (identity, records)
    for output, (identity, records) in stores.items():
        run = identity['inputs'].get('run')
        if not run: continue
        selected = set(identity['inputs'].get('selection', {}).get('selected_prompt_ids', []))
        seqs = {}
        for key, obj in records.items():
            row = obj['record']
            if 'readout' not in row: continue
            allowed = {'pilot-inference': {'pilot'}, 'profile-inference': {'profile'}, 'train-validation-inference': {'train', 'validation'}}
            if row['split'] not in allowed[run['phase']]: raise ValueError('Ineligible observation in checkpoint')
            prompt_id = row.get('joint', {}).get('source_prompt_id', row['id'])
            if selected and prompt_id not in selected: raise ValueError('Observation outside saved selection')
            refs = row['archive_records']
            if bool(refs) != (run['capture'] != 'off'): raise ValueError('Score missing required capture')
            expected = 1 + (len(row['prompt']['candidates'] or row['prompt']['labels']) if run.get('recording', {}).get('trajectories') == 'all_candidates' else 0)
            if refs and len(refs) != expected: raise ValueError('Missing candidate capture')
            from econ_interp.shared.handoff import archive_location
            archive = archive_location(output,row['id'],row['condition'])
            if refs:
                aid, captures = stores[archive]
                expected_identity=identity['hash']
                if identity['inputs'].get('fleet_shards'):
                    child = archive.parent if row['condition']=='independent' else archive.parents[1]
                    child_identity,child_rows=stores[child]
                    if child_rows.get(key)!=obj: raise ValueError('Reducer/shard score mismatch')
                    expected_identity=child_identity['hash']
                if aid['inputs']['run_identity'] != expected_identity: raise ValueError('Cross-run capture')
                for ref in refs:
                    capture = captures[ref['id']]
                    if ref['sha256'] != capture['sha256']: raise ValueError('Score/capture join mismatch')
                    if capture['record']['metadata']['prompt_id'] != row['id'] or capture['record']['metadata']['split'] != row['split']: raise ValueError('Capture prompt/split mismatch')
            if 'joint' in row: seqs.setdefault(row['joint']['sequence_id'], []).append(row)
        for rows in seqs.values():
            history = []; parent = None
            for turn, row in enumerate(sorted(rows, key=lambda r:r['joint']['turn'])):
                binding = row['joint']
                if binding['turn'] != turn or binding['parent_transcript_hash'] != parent:
                    raise ValueError('Missing/conflicting joint parent')
                expected = history+[{'role':'user','content':row['prompt']['body'][:-len('\nAnswer:')]}, {'role':'assistant','content':row['history_answer']}]
                if row['next_history'] != expected or row['transcript_hash'] != digest(expected): raise ValueError('Corrupt joint transcript')
                if binding['encoding_sha256'] != digest(row['encoding']) or binding['candidate_encodings_sha256'] != digest(row['candidate_encodings']): raise ValueError('Joint encoding changed')
                history, parent = expected, row['transcript_hash']
        if not identity['inputs'].get('fleet_shards'):
            frontier[str(output.relative_to(root))] = sorted(k for k, v in records.items() if 'readout' in v['record'])
    # All retained trajectories, including captures from a partially committed batch.
    from econ_interp.shared.storage_handoff import dependencies
    for archive, (identity, records) in stores.items():
        for obj in records.values():
            for chunk in archive_entries(obj['record']):
                if 'recipe' in chunk and (chunk['recipe'].get('kind')!='projected_heads_v1' or chunk['recipe'].get('acceptance')!='exact_stored_bytes'):
                    raise ValueError('Unaccepted reconstruction recipe')
                for dep in dependencies(chunk):
                    if 'object' in dep:
                        policy = read_json(archive/'storage.json')['policy']
                        ref = dep['object']
                        key = digest([policy, ref])
                        remote[key] = {'policy': policy, 'ref': ref}
                        local = checked_path(archive, dep['file']) if dep.get('file') else None
                        if local and local.exists():
                            if file_hash(local) != ref['sha256']: raise ValueError('Local object checksum mismatch')
                    else:
                        path = checked_path(archive, dep['file'])
                        if file_hash(path) != dep['sha256']: raise ValueError('Missing/corrupt capture dependency')
    return frontier, list(remote.values())


def reconcile_databases(root, original_root, mappings):
    """Only operational upload paths move; immutable identities/configs do not."""
    root = Path(root)
    original_root = Path(original_root).resolve()
    for path in root.rglob('*.sqlite'):
        with closing(sqlite3.connect(path)) as db, db:
            if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok': raise ValueError('Corrupt restored database')
            tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'uploads' in tables:
                for ident, old in db.execute('SELECT id,path FROM uploads').fetchall():
                    source = Path(old).resolve()
                    if source.is_relative_to(original_root): new = root/source.relative_to(original_root)
                    else:
                        matches = [(a,b) for a,b in mappings.items() if source.is_relative_to(a)]
                        if len(matches) != 1: raise ValueError('Unmapped operational upload path')
                        a,b = matches[0]; new = root/safe_relative(b)/source.relative_to(a)
                    db.execute('UPDATE uploads SET path=?,lease=0,due=0 WHERE id=?', (str(new), ident))
                columns={r[1] for r in db.execute('PRAGMA table_info(uploads)')}
                if {'ref','policy','state','attempts','error'}<=columns:
                    from econ_interp.shared.storage_async import transport
                    for ident,name,serialized,policy,state in db.execute('SELECT id,path,ref,policy,state FROM uploads').fetchall():
                        ref=json.loads(serialized);local=Path(name)
                        if local.exists():
                            if local.stat().st_size!=ref['size_bytes'] or file_hash(local)!=ref['sha256']:
                                raise ValueError('Preserved upload payload is corrupt')
                        else:
                            # Reconcile a lost PUT response/eviction before permitting retry.
                            transport(StoragePolicy.model_validate(json.loads(policy))).verify({k:v for k,v in ref.items() if k!='receipt_key'})
                        if state!='LOCAL_EVICTABLE':
                            db.execute("UPDATE uploads SET state='LOCAL_SEALED',attempts=0,error=NULL WHERE id=?",(ident,))
                # Reservations are estimates for live producer attempts, not durable work.
                if 'reservations' in tables: db.execute('DELETE FROM reservations')
            if 'tasks' in tables:
                db.execute("UPDATE tasks SET state='READY',owner=NULL,expires=0,attempt=attempt+1 WHERE state IN ('RUNNING','FINALIZING')")
            if 'io_leases' in tables: db.execute('DELETE FROM io_leases')


def acceptance(root, cfg, source=None):
    evidence = read_json(cfg.acceptance)
    if evidence.get('status') != 'TARGET_ACCEPTED' or evidence.get('source_sha256') != source_digest(root):
        raise ValueError('Missing source-bound destination compatibility acceptance')
    if evidence.get('lock_sha256') != file_hash(Path(root)/'requirements.lock'):
        raise ValueError('Destination dependency lock differs from acceptance')
    if not evidence.get('profile_sha256') or not evidence.get('ownership_accepted'):
        raise ValueError('Runtime/profile or exclusive ownership not accepted')
    if source and source not in {evidence['source_sha256'], *evidence.get('adopted_source_sha256', [])}:
        raise ValueError('Source release requires explicit versioned adoption acceptance')
    if not cfg.ownership.startswith('s3://') and not evidence.get('filesystem_exclusive_ownership_accepted'):
        raise ValueError('Filesystem-only ownership requires accepted cross-host exclusion')
    return evidence


class Checkpoints:
    def __init__(self, root, cfg, objects=None, owner=None):
        self.root = Path(root).resolve(); self.cfg = cfg
        self.objects = objects or Objects(cfg.destination, cfg.storage)
        self.owner = owner or Ownership(Objects(cfg.ownership, cfg.storage), cfg.run_id, cfg.maximum_manifest_bytes)
        self.stopped = False; self.mutex = threading.Lock()

    def seal(self, stop=False):
        cfg = self.cfg
        from econ_interp.shared.storage_async import UploadLedger, options
        ledger = UploadLedger(self.root/options()['ledger_path'])
        pending = self.root/'.recovery'/'pending'; pending.mkdir(parents=True, exist_ok=True)
        if len(list(pending.iterdir())) >= cfg.maximum_pending_generations: raise ValueError('Pending checkpoint generation budget exhausted')
        generation = uuid.uuid4().hex; stage = pending/generation
        deadline=time.monotonic()+cfg.safe_point_seconds
        control_json(self.root/'.recovery'/'pause.json', {'until': time.time()+cfg.safe_point_seconds})
        with deadline_scope(deadline), admission(self.root, exclusive=True, timeout=cfg.safe_point_seconds):
            self.owner.check()
            required = [name for name in ('src','scripts','config','decisions','prereg','requirements','requirements.lock','requirements.in','pyproject.toml','PLAN.md','AGENTS.md') if (self.root/name).exists()]
            from econ_interp.shared.checkpoint_contract import inventory, completed_jobs, phase_contract
            inputs = {**files(self.root, [*cfg.include,*required]), **inventory(self.root, cfg)}
            if source_digest(self.root) != read_json(cfg.acceptance)['source_sha256'] and source_digest(self.root) not in read_json(cfg.acceptance).get('adopted_source_sha256', []):
                raise ValueError('Unaccepted checkpoint source release')
            size = cfg.maximum_manifest_bytes
            for p in inputs.values():
                if p.suffix == '.sqlite':
                    with closing(sqlite3.connect(f'{p.as_uri()}?mode=ro',uri=True)) as db:
                        size += db.execute('PRAGMA page_count').fetchone()[0]*db.execute('PRAGMA page_size').fetchone()[0]
                else: size += p.stat().st_size
            if self.objects.remote: size += min(size,self.objects.remote.policy.max_object_bytes)
            estimate = {'required_bytes': size, 'maximum_pending_bytes': cfg.maximum_pending_bytes,
                        'available_bytes': shutil.disk_usage(pending).free, 'generation': generation}
            print('Checkpoint cache estimate:', json.dumps(estimate), flush=True)
            write_json(self.root/'.recovery'/'cache_estimate.json', estimate)
            used = sum(p.stat().st_size for p in pending.rglob('*') if p.is_file())
            if size+used > cfg.maximum_pending_bytes or size > estimate['available_bytes']: raise ValueError('Checkpoint capacity exceeded')
            policy = StoragePolicy.model_validate(cfg.storage) if cfg.storage else None
            capacity = cfg.maximum_pending_bytes+(policy.spool_bytes if policy else 0)
            if not ledger.reserve_bytes('checkpoint:'+generation, size+used, capacity, policy.reserve_bytes if policy else 0):
                raise ValueError('Combined capture/checkpoint reservation exceeds local capacity')
            try:
                stage.mkdir()
                entries = {}
                for name, path in inputs.items():
                    if time.monotonic()>deadline: raise TimeoutError('Checkpoint sealing exceeded safe-point deadline')
                    out = checked_path(stage, name); out.parent.mkdir(parents=True, exist_ok=True)
                    if path.suffix == '.sqlite': sqlite_backup(path, out)
                    else:
                        copy_file(path, out)
                        with out.open('rb') as handle: os.fsync(handle.fileno())
                    entries[name] = {'sha256': file_hash(out), 'size_bytes': out.stat().st_size, 'mode': path.stat().st_mode & 0o777}
                if source_digest(stage) != source_digest(self.root): raise ValueError('Checkpoint include list omits source files')
                frontier, refs = validate_frontier(stage)
                validate_saved_plans(stage, cfg.phase)
                if self.owner.value['latest'] is not None and cfg.host_id is None:
                    parent_pointer=self.owner.value['latest']
                    parent_store=self.objects if parent_pointer['destination']==self.objects.locator else None
                    _,parent,_=read_checkpoint(parent_pointer,cfg,objects=parent_store)
                    for name,entry in parent['files'].items():
                        if '/records/' in name and (name not in entries or entries[name]['sha256']!=entry['sha256']):
                            raise ValueError('Local state conflicts with committed checkpoint branch: '+name)
                if time.monotonic()>deadline: raise TimeoutError('Checkpoint validation exceeded safe-point deadline')
                completion = completed_jobs(stage)
                manifest = {'schema_version': SCHEMA, 'kind': 'econ_interp.shared.checkpoint', 'run_id': cfg.run_id,
                    'phase': cfg.phase, 'generation': generation, 'parent': self.owner.value['latest'],
                    'epoch': self.owner.value['epoch'], 'timestamp': time.time(), 'original_root': str(self.root),
                    'source_sha256': source_digest(stage), 'lock_sha256': file_hash(stage/'requirements.lock'),
                    'profile_sha256': read_json(cfg.acceptance)['profile_sha256'],
                    'files': entries, 'frontier': frontier, 'remote_objects': refs,
                    'completed_jobs': completion,
                    'phase_contract': phase_contract(stage, cfg),
                    'relaunch': cfg.relaunch, 'phase_complete': False,
                    'host_id': cfg.host_id, 'hosts': {},
                    'prior_roots': read_json(self.root/'.recovery/relocation.json')['prior_roots'] if (self.root/'.recovery/relocation.json').exists() else [],
                    'adoption': read_json(self.root/'.recovery/adoption.json') if (self.root/'.recovery/adoption.json').exists() else None}
                write_json(stage/'checkpoint-manifest.json', manifest)
                for directory in sorted((p for p in stage.rglob('*') if p.is_dir()), reverse=True): sync_directory(directory)
                sync_directory(stage)
                if stop:
                    control_json(self.root/'.recovery/stopped.json',{'epoch':self.owner.value['epoch']})
                (self.root/'.recovery'/'pause.json').unlink(missing_ok=True)
                return stage, manifest
            except BaseException:
                ledger.release('checkpoint:'+generation)
                shutil.rmtree(stage, ignore_errors=True); raise

    def publish(self, stage, manifest, commit=True):
        from econ_interp.shared.storage_async import transport
        cfg = self.cfg
        # Copy closure first. Immutable content is reusable across generations.
        if self.objects.remote:
            self.owner.check()
            charge=sum(v['size_bytes'] for v in manifest['files'].values())+cfg.maximum_manifest_bytes
            from econ_interp.shared.checkpoint_contract import CONTRACT
            capture_bound = read_json(stage/CONTRACT)['capture_remote_bound']
            self.owner.reserve_checkpoint(cfg.lease_seconds, charge, capture_bound, self.objects.remote.policy.remote_budget_bytes)
        local_by_hash = {v['sha256']: stage/name for name,v in manifest['files'].items()}
        verified_remote = []
        for value in manifest['remote_objects']:
            remote = transport(StoragePolicy.model_validate(value['policy']))
            ref = value['ref']; local = local_by_hash.get(ref['sha256'])
            if self.objects.remote and local is not None:
                resolved = remote.put(local, ref['key'])
                if ref.get('receipt_key'):
                    receipt = stage/'checkpoint-receipt.json'; write_json(receipt, resolved)
                    remote.put(receipt, ref['receipt_key'])
            if self.objects.remote or local is None:
                resolved = remote.resolve_ref(ref)
                remote.verify(resolved)
                verified_remote.append({'policy': value['policy'], 'ref': resolved})
        manifest = {**manifest, 'verified_remote_objects': verified_remote}
        entries = {}
        remote_hashes = {v['ref']['sha256'] for v in verified_remote}
        for name, value in manifest['files'].items():
            entry = {**value, **publish_file(self.objects,stage/name,value)}
            if self.objects.remote and value['sha256'] in remote_hashes:
                entry['remote_payload'] = True
            entries[name] = entry
        manifest = {**manifest, 'files': entries}
        payload = canonical(manifest)
        if len(payload) > cfg.maximum_manifest_bytes: raise ValueError('Checkpoint manifest exceeds configured bound')
        path = stage/'checkpoint-manifest.json'; write_json(path, manifest)
        self.owner.check()
        ref = self.objects.put(path, 'generations/'+manifest['generation']+'/manifest.json')
        pointer = {'destination': self.objects.locator, 'manifest': ref, 'generation': manifest['generation']}
        if not commit:
            self.owner.check()
            self.owner.update(cfg.lease_seconds,host_frontiers={cfg.host_id:pointer})
            control_json(self.root/'.recovery/last-checkpoint.json', pointer)
            control_json(self.root/'.recovery/checkpoint-status.json', {
                'generation': manifest['generation'], 'timestamp': manifest['timestamp'],
                'recoverable_observations': sum(map(len, manifest['frontier'].values())),
                'source': 's3' if self.objects.remote else 'filesystem',
                'frontier': manifest['frontier'], 'phase_complete': False, 'hosts': {}})
            shutil.rmtree(stage)
            from econ_interp.shared.storage_async import UploadLedger, options
            UploadLedger(self.root/options()['ledger_path']).release('checkpoint:'+manifest['generation'])
            return {'status':'HOST_CHECKPOINT_SEALED','checkpoint':pointer}
        # A manifest is committed only by this owner-checked CAS. No independent latest race.
        self.owner.check()
        if self.owner.value['latest'] != manifest['parent']: raise ValueError('Conflicting checkpoint branch')
        tree = verified_tree(pointer, cfg, objects=self.objects)
        frontier, hosts, complete = tree_progress(tree)
        self.owner.update(cfg.lease_seconds, pointer, stop_admission=self.stopped)
        if not self.objects.remote:
            control_json(self.objects.root/'generations'/manifest['generation']/'commit.json', pointer)
        control_json(self.root/'.recovery'/'last-checkpoint.json', pointer)
        control_json(self.root/'.recovery'/'checkpoint-status.json', {
            'generation':manifest['generation'],'timestamp':manifest['timestamp'],
            'recoverable_observations':sum(map(len,frontier.values())), 'hosts': hosts, 'phase_complete': complete,
            'source':'s3' if self.objects.remote else 'filesystem','frontier':frontier})
        shutil.rmtree(stage)
        from econ_interp.shared.storage_async import UploadLedger, options
        UploadLedger(self.root/options()['ledger_path']).release('checkpoint:'+manifest['generation'])
        return {'status': 'CHECKPOINT_COMMITTED', 'checkpoint': pointer,
                'recoverable_observations': sum(map(len, frontier.values())),
                'phase_complete': complete, 'scientific_gate_evidence': False}

    def status(self):
        pending=self.root/'.recovery/pending'
        path=self.root/'.recovery/checkpoint-status.json'
        last=read_json(path) if path.exists() else None
        local_ids = set()
        for identity_path in self.root.rglob('records/identity.json'):
            if '.recovery' in identity_path.parts: continue
            identity = read_json(identity_path)['inputs']
            if identity.get('run', {}).get('phase') != self.cfg.phase or identity.get('fleet_shards'): continue
            for path in identity_path.parent.glob('*.json'):
                if path.name == 'identity.json': continue
                row = read_json(path)
                if 'readout' in row.get('record', {}):
                    local_ids.add((str(identity_path.parent.parent.relative_to(self.root)), row['id']))
        local = len(local_ids)
        protected=last['recoverable_observations'] if last else 0
        saved = {(name, ident) for name, ids in (last or {}).get('frontier', {}).items() for ident in ids}
        from econ_interp.shared.storage_async import UploadLedger, options
        upload_pending, failed = UploadLedger(self.root/options()['ledger_path']).pending()
        return {'local_progress':local,'pending_bytes':sum(p.stat().st_size for p in pending.rglob('*') if p.is_file()),
            'last_verified_generation':last['generation'] if last else None,
            'last_verified_age_seconds':time.time()-last['timestamp'] if last else None,
            'filesystem_checkpoint_progress':last['frontier'] if last and last['source']=='filesystem' else None,
            's3_checkpoint_progress':last['frontier'] if last and last['source']=='s3' else None,
            'recoverable_observations':protected,'unprotected_work':len(local_ids-saved),
            'local_progress_scope': 'this_host', 'upload_pending_bytes': upload_pending, 'upload_failed': failed,
            'hosts': (last or {}).get('hosts', {}),
            'unknowns': ['Other hosts live unprotected work requires their journals'] if self.cfg.host_endpoints else [],
            'owner_epoch':self.owner.value['epoch'],'admission_stopped':self.stopped,
            'phase_complete': bool(last and last.get('phase_complete')), 'scientific_gate_evidence': False}

    def host_frontiers(self, stop):
        from concurrent.futures import ThreadPoolExecutor, wait
        from econ_interp.shared.fleet import Client
        token = os.environ[FLEET_DEFAULTS['token_environment']]
        self.owner.check()
        previous = self.owner.value.get('host_frontiers', {})
        pool = ThreadPoolExecutor(max_workers=len(self.cfg.host_endpoints))
        futures = {name:pool.submit(Client(endpoint,token,timeout=self.cfg.safe_point_seconds).call,'checkpoint-host',stop=stop)
                   for name,endpoint in self.cfg.host_endpoints.items()}
        done,_ = wait(futures.values(),timeout=self.cfg.safe_point_seconds)
        previous=self.owner.check().get('host_frontiers',previous)
        result = {}
        try:
            for name,future in futures.items():
                pointer = previous.get(name)
                if future in done:
                    try: pointer=future.result()['checkpoint']
                    except Exception:
                        if stop: raise ValueError('Cannot confirm shutdown of host '+name)
                elif stop: raise TimeoutError('Host checkpoint-and-stop deadline exceeded: '+name)
                if pointer is None: raise ValueError('Host has no previously verified recoverable frontier: '+name)
                store,manifest,_=read_checkpoint(pointer,self.cfg)
                if manifest['host_id']!=name or manifest['epoch']>self.owner.value['epoch']:
                    raise ValueError('Host checkpoint identity/epoch mismatch')
                accepted = read_json(self.cfg.acceptance)
                sources = {source_digest(self.root), *accepted.get('adopted_source_sha256', [])}
                if manifest['source_sha256'] not in sources: raise ValueError('Host source differs from accepted coordinator releases')
                for entry in manifest['files'].values():
                    for ref in file_objects(entry): store.verify(ref)
                result[name]=pointer
            return result
        finally:
            # Transport deadlines bound outstanding requests; never wait indefinitely
            # for an absent host while other hosts continue collecting.
            pool.shutdown(wait=False,cancel_futures=True)

    def checkpoint(self, stop=False, local_only=False):
        if not self.mutex.acquire(blocking=False): raise ValueError('Checkpoint already pending')
        try:
            _local.internal = True
            _local.deadline = time.monotonic()+self.cfg.shutdown_seconds
            stage, manifest = self.seal(stop=stop)
            if not local_only and self.cfg.host_endpoints:
                manifest['hosts'] = self.host_frontiers(stop)
            if stop: self.stopped = True
            result = self.publish(stage, manifest, commit=not local_only)
            if stop: result['status'] = 'CHECKPOINT_STOPPED'
            return result
        finally:
            _local.internal = False
            _local.deadline = None
            self.mutex.release()


def read_checkpoint(reference, cfg, objects=None):
    if isinstance(reference, dict): pointer = reference
    elif str(reference).startswith('s3://'):
        parsed = urlsplit(str(reference)); query = parse_qs(parsed.query)
        locator = 's3://'+parsed.netloc+parsed.path.rsplit('/', 1)[0]
        store = Objects(locator, cfg.storage)
        value, _ = store.read(parsed.path.rsplit('/', 1)[1], cfg.maximum_manifest_bytes, query.get('versionId', [None])[0])
        if value is None: raise ValueError('Checkpoint locator is missing')
        if value.get('kind') == 'econ_interp.shared.checkpoint':
            sha = query.get('sha256', [None])[0]
            if not sha or not query.get('versionId'): raise ValueError('Explicit S3 manifests require sha256 and versionId')
            head = store.remote.head(parsed.path.lstrip('/'), query.get('versionId', [None])[0])
            pointer = {'destination': locator, 'manifest': {'key': parsed.path.lstrip('/'), 'sha256': sha, 'size_bytes': head['ContentLength'], 'version_id': head.get('VersionId')}}
        else: pointer = value.get('latest') or value
    else:
        selected = Path(reference)
        if selected.is_dir(): selected = selected/'commit.json'
        value = read_json(selected)
        pointer = value.get('latest') or value
        # A copied filesystem store is relocatable; object paths remain relative.
        if selected.name == 'commit.json' and selected.parent.parent.name == 'generations':
            pointer = {**pointer, 'destination': str(selected.parent.parent.parent.resolve())}
    store = objects or Objects(pointer['destination'], cfg.storage)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'manifest.json'
        if pointer['manifest']['size_bytes'] > cfg.maximum_manifest_bytes: raise ValueError('Manifest exceeds bound')
        try: store.get(pointer['manifest'], path)
        except Exception as exc:
            raise ValueError('Selected checkpoint is corrupt; select the owner record previous reference explicitly') from exc
        manifest = read_json(path)
    if manifest.get('schema_version') != SCHEMA or manifest.get('kind') != 'econ_interp.shared.checkpoint': raise ValueError('Unsupported checkpoint schema')
    if manifest['run_id'] != cfg.run_id or manifest['phase'] != cfg.phase: raise ValueError('Checkpoint scope mismatch')
    return store, manifest, pointer


@internal_operation
def restore(reference, destination, cfg, *, objects=None, owner=None, apparatus_root=None):
    from econ_interp.shared.storage import single_writer
    destination = Path(destination).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with single_writer(destination.parent/('.restore-'+digest(str(destination))+'.lock')):
        return _restore(reference, destination, cfg, objects=objects, owner=owner, apparatus_root=apparatus_root)


def _restore(reference, destination, cfg, *, objects=None, owner=None, apparatus_root=None):
    destination = Path(destination).absolute()
    if destination.is_symlink(): raise ValueError('Restore destination cannot be a symlink')
    store, manifest, pointer = read_checkpoint(reference, cfg, objects)
    aggregate_pointer = pointer
    aggregate_hosts = manifest.get('hosts', {})
    expected_hosts = sorted(manifest.get('hosts', {}))
    if sorted(cfg.host_endpoints) != expected_hosts:
        raise ValueError('Restore must preserve the saved host topology')
    if cfg.host_id is not None:
        if cfg.host_id not in manifest.get('hosts', {}): raise ValueError('Selected checkpoint has no verified frontier for host')
        store, manifest, pointer = read_checkpoint(manifest['hosts'][cfg.host_id],cfg)
    evidence = acceptance(apparatus_root or package_root(), cfg, manifest['source_sha256'])
    if evidence['profile_sha256'] != manifest['profile_sha256'] and manifest['profile_sha256'] not in evidence.get('compatible_profile_sha256', []):
        raise ValueError('Unaccepted runtime migration')
    owner = owner or Ownership(Objects(cfg.ownership, cfg.storage), cfg.run_id, cfg.maximum_manifest_bytes)
    old, _ = owner.read()
    installed = destination/'.recovery/installed.json'
    if destination.exists() and any(destination.iterdir()):
        if not installed.is_file(): raise ValueError('Restore destination must be empty or the same installed recovery')
        receipt = read_json(installed)
        if receipt['checkpoint_sha256'] != digest(aggregate_pointer) or receipt['host_id'] != cfg.host_id:
            raise ValueError('Installed recovery belongs to another checkpoint/host')
        owner.value = read_json(destination/'.recovery/owner-session.json')
        owner.check()
        for name, sha in receipt['files'].items():
            if file_hash(checked_path(destination, name)) != sha:
                raise ValueError('Installed recovery changed before readiness registration')
        owner.register_restore(cfg.lease_seconds, cfg.host_id, digest(aggregate_pointer), digest(receipt))
        return receipt['result']
    joining = cfg.host_id is not None and old and old.get('restoring_checkpoint') == digest(aggregate_pointer)
    if old and old['expires'] > time.time() and not joining: raise ValueError('Stop previous writers and let their ownership lease expire')
    if joining and cfg.host_id in old.get('restored_hosts', []): raise ValueError('Host was already installed elsewhere in this epoch')
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.restore-', dir=destination.parent))
    lease_stop = threading.Event(); lease_errors = []; lease_thread = None
    try:
        if joining:
            owner.value = old
            owner.update(cfg.lease_seconds)
            def renew_restore():
                while not lease_stop.wait(cfg.lease_seconds/3):
                    try:
                        with deadline_scope(time.monotonic()+cfg.lease_seconds/3):
                            owner.update(cfg.lease_seconds)
                    except Exception as exc:
                        lease_errors.append(exc); return
            lease_thread = threading.Thread(target=renew_restore, daemon=True)
            lease_thread.start()
        local_bytes = sum(entry['size_bytes'] for entry in manifest['files'].values() if not entry.get('remote_payload'))
        part_bytes = max((ref['size_bytes'] for entry in manifest['files'].values()
                          if not entry.get('remote_payload') for ref in file_objects(entry)), default=0)
        if local_bytes+part_bytes > shutil.disk_usage(stage).free:
            raise ValueError('Insufficient destination capacity for restored metadata and temporary parts')
        for name, entry in manifest['files'].items():
            if private_name(name): raise ValueError('Forbidden checkpoint path')
            target = checked_path(stage, name); target.parent.mkdir(parents=True, exist_ok=True)
            refs=file_objects(entry)
            if sum(ref['size_bytes'] for ref in refs)!=entry['size_bytes']: raise ValueError('File/object length mismatch')
            if entry.get('remote_payload'):
                if entry['sha256'] not in {v['ref']['sha256'] for v in manifest['verified_remote_objects']}:
                    raise ValueError('Lazy payload has no verified remote dependency')
                continue
            restore_file(store,entry,target)
            target.chmod(entry['mode'] & 0o777)
        if source_digest(stage) != manifest['source_sha256'] or file_hash(stage/'requirements.lock') != manifest['lock_sha256']:
            raise ValueError('Restored source/lock mismatch')
        from econ_interp.shared.checkpoint_contract import CONTRACT, adopt_launch
        if not (stage/CONTRACT).exists():
            if manifest['source_sha256'] not in evidence.get('adopted_source_sha256', []):
                raise ValueError('Legacy checkpoint requires explicit source adoption before binding its launch')
            adopt_launch(stage, cfg, manifest['relaunch'], manifest['original_root'])
        frontier, refs = validate_frontier(stage)
        validate_saved_plans(stage, cfg.phase)
        if frontier != manifest['frontier'] or refs != manifest['remote_objects']: raise ValueError('Restored frontier mismatch')
        from econ_interp.shared.storage_async import transport
        for value in manifest['verified_remote_objects']: transport(StoragePolicy.model_validate(value['policy'])).verify(value['ref'])
        from econ_interp.shared.checkpoint_contract import reconcile_tasks, relaunch_command, completed_jobs
        if 'completed_jobs' in manifest and completed_jobs(stage) != manifest['completed_jobs']:
            raise ValueError('Restored completion proofs differ from manifest')
        tree = verified_tree(aggregate_pointer, cfg, objects=objects)
        tree_progress(tree)  # Reject conflicting host branches before installation.
        reconcile_tasks(stage, [value[1] for value in tree])
        adopted_sources = {manifest['source_sha256'], *evidence.get('adopted_source_sha256', [])}
        if manifest.get('adoption'):
            if not set(manifest['adoption']['adopted_source_sha256']) <= adopted_sources:
                raise ValueError('Destination must accept the original adopted release too')
        if manifest['source_sha256'] != evidence['source_sha256']:
            current = Path(apparatus_root or package_root())
            if file_hash(current/'requirements.lock') != manifest['lock_sha256']:
                raise ValueError('Adoption with changed dependencies is not accepted')
            for folder in ('src', 'scripts'):
                shutil.rmtree(stage/folder, ignore_errors=True)
                shutil.copytree(current/folder, stage/folder, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        control_json(stage/'.recovery'/'adoption.json', {'schema_version': 1,
            'original_checkpoint': pointer, 'recovery_source_sha256': evidence['source_sha256'],
            'adopted_source_sha256': sorted(adopted_sources),
            'observation_source_sha256': (manifest.get('adoption') or {}).get('observation_source_sha256',manifest['source_sha256']),
            'runtime_mappings': evidence.get('runtime_mappings', {})})
        control_json(stage/'.recovery/relocation.json', {'prior_roots':sorted({manifest['original_root'],*manifest.get('prior_roots',[])})})
        reconcile_databases(stage, manifest['original_root'], cfg.path_mapping)
        # Paths must refer to the published destination, not the temporary staging root.
        for path in stage.rglob('*.sqlite'):
            with closing(sqlite3.connect(path)) as db, db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='uploads'").fetchone():
                    for ident, name in db.execute('SELECT id,path FROM uploads').fetchall():
                        db.execute('UPDATE uploads SET path=? WHERE id=?', (str(destination/Path(name).relative_to(stage)), ident))
        command = [arg.replace(str(stage), str(destination)) for arg in relaunch_command(stage, manifest, cfg)]
        control_json(stage/'.recovery/config.json', {**cfg.model_dump(), 'relaunch': command})
        if '--phase' in command and command[command.index('--phase')+1] != cfg.phase:
            raise ValueError('Relaunch command crosses phase')
        if joining:
            if lease_errors: raise lease_errors[0]
            owner.check()
        else:
            if cfg.host_id is not None: raise ValueError('Restore the coordinator first to acquire the new fleet epoch')
            owner.acquire(cfg.lease_seconds, (old or {}).get('epoch', 0),
                          minimum_epoch=max(value[1]['epoch'] for value in tree))
            owner.update(cfg.lease_seconds,aggregate_pointer,
                restoring_checkpoint=digest(aggregate_pointer),expected_hosts=expected_hosts,restored_hosts=[],
                coordinator_ready=False,host_frontiers=aggregate_hosts)
        write_json(stage/'.recovery'/'owner-session.json', owner.value)
        write_json(stage/'.recovery'/'restored.json', {'checkpoint': pointer, 'profile_sha256': evidence['profile_sha256']})
        result = {'status': 'RESTORED', 'destination': str(destination), 'owner_epoch': owner.value['epoch'],
            'recoverable_observations': sum(map(len, frontier.values())), 'relaunch_argv': command,
            'phase_complete': False, 'scientific_gate_evidence': False}
        receipt = {
            'checkpoint_sha256': digest(aggregate_pointer), 'host_id': cfg.host_id, 'result': result,
            'files': {str(p.relative_to(stage)): file_hash(p) for p in stage.rglob('*')
                      if p.is_file() and '.recovery' not in p.relative_to(stage).parts
                      and not private_name(str(p.relative_to(stage)))}}
        control_json(stage/'.recovery/installed.json', receipt)
        for directory in sorted((p for p in stage.rglob('*') if p.is_dir()), reverse=True): sync_directory(directory)
        sync_directory(stage)
        if destination.exists(): destination.rmdir()
        os.replace(stage, destination); sync_directory(destination.parent)
        # Readiness is published only after installation and directory durability.
        owner.register_restore(cfg.lease_seconds, cfg.host_id, digest(aggregate_pointer), digest(receipt))
        return result
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True); raise
    finally:
        lease_stop.set()
        if lease_thread is not None: lease_thread.join(cfg.shutdown_seconds)


def bind_runtime(root, cfg, acquire=False):
    """Bind each process once. A stale process never reloads a newer owner epoch."""
    global _runtime
    service = Checkpoints(root, cfg)
    acceptance(root, cfg)
    session = Path(root)/'.recovery'/'owner-session.json'
    if acquire:
        if session.exists():
            service.owner.value = read_json(session)
            service.owner.check()
        else:
            service.owner.acquire(cfg.lease_seconds)
            control_json(session, service.owner.value)
    else:
        if not session.exists():
            endpoint = os.environ.get(FLEET_DEFAULTS['endpoint_environment'])
            if not endpoint: raise ValueError('Worker requires restored ownership session or coordinator endpoint')
            from econ_interp.shared.fleet import Client
            value = Client(endpoint, os.environ[FLEET_DEFAULTS['token_environment']]).call('recovery-owner')
            if value['run_id'] != cfg.run_id: raise ValueError('Worker recovery scope differs from coordinator')
            control_json(session,value)
        service.owner.value = read_json(session)
        service.owner.check()
    value=service.owner.value
    if value.get('restoring_checkpoint') and not value.get('coordinator_ready'):
        raise ValueError('Coordinator recovery must be durably installed before launch')
    if set(value.get('expected_hosts', [])) != set(value.get('restored_hosts', [])):
        raise ValueError('Restore all saved fleet hosts before launching any forward')
    _runtime = service
    return service


def runtime(): return _runtime


@contextmanager
def supervision(root, cfg):
    """Bounded single pending export; renew ownership independently of publication."""
    global _runtime
    service = bind_runtime(root, cfg, acquire=True)
    stop = threading.Event(); errors = []
    def renew():
        while not stop.wait(cfg.lease_seconds/3):
            try: service.owner.update(cfg.lease_seconds)
            except Exception as exc: errors.append(exc); service.stopped = True; return
    def periodic():
        while not stop.wait(cfg.interval_seconds):
            try: service.checkpoint()
            except Exception as exc:
                errors.append(exc)
                # Do not silently accumulate unprotected work after failed publication.
                service.stopped = True; return
    threads = [threading.Thread(target=renew, daemon=True), threading.Thread(target=periodic, daemon=True)]
    for thread in threads: thread.start()
    try:
        yield service
        if errors: raise errors[0]
        if not service.stopped: service.checkpoint(stop=True)
    except KeyboardInterrupt:
        service.checkpoint(stop=True)
        raise
    finally:
        stop.set()
        deadline = time.monotonic()+cfg.shutdown_seconds
        for thread in threads: thread.join(max(0, deadline-time.monotonic()))
        if any(thread.is_alive() for thread in threads):
            service.stopped = True
            raise TimeoutError('Checkpoint shutdown deadline exceeded; last committed generation remains usable')
        _runtime = None


def verified_tree(reference, cfg, objects=None, seen=None):
    """Verify every selected host generation and all its referenced dependencies."""
    from econ_interp.shared.storage_async import transport
    from econ_interp.shared.checkpoint_contract import verify_completed_jobs
    seen = set() if seen is None else seen
    store, manifest, pointer = read_checkpoint(reference, cfg, objects)
    key = digest(pointer)
    if key in seen: raise ValueError('Repeated/cyclic checkpoint host reference')
    seen.add(key)
    verify_completed_jobs(manifest)
    for entry in manifest['files'].values():
        for ref in file_objects(entry): store.verify(ref)
    for value in manifest['verified_remote_objects']:
        transport(StoragePolicy.model_validate(value['policy'])).verify(value['ref'])
    result = [(store, manifest, pointer)]
    for host, child in manifest.get('hosts', {}).items():
        branch = verified_tree(child, cfg, seen=seen)
        child_manifest = branch[0][1]
        if child_manifest.get('host_id') != host or child_manifest['epoch'] > manifest['epoch']:
            raise ValueError('Host generation differs from selected fleet identity')
        if child_manifest['source_sha256'] != manifest['source_sha256']:
            evidence = read_json(cfg.acceptance)
            sources = {evidence['source_sha256'], *evidence.get('adopted_source_sha256', [])}
            if not {child_manifest['source_sha256'], manifest['source_sha256']} <= sources:
                raise ValueError('Host source differs from explicitly accepted fleet releases')
        result.extend(branch)
    return result


def tree_progress(tree):
    from econ_interp.shared.storage_async import transport
    frontier = {}; proofs = {}; record_hashes = {}; hosts = {}
    for store, manifest, pointer in tree:
        label = 'host:'+manifest['host_id'] if manifest.get('host_id') is not None else 'coordinator'
        hosts[label] = {'generation': manifest['generation'], 'timestamp': manifest['timestamp'],
                        'frontier': manifest['frontier'], 'source': 's3' if store.remote else 'filesystem'}
        for name, ids in manifest['frontier'].items():
            frontier.setdefault(name, set()).update(ids)
            for ident in ids:
                filename = ('exploratory-' if ident.startswith('exploratory-') else '')+digest(ident)+'.json'
                entry = manifest['files'].get(str(Path(name)/'records'/filename))
                if entry is None: raise ValueError('Frontier record absent from manifest')
                key = (name, ident)
                if key in record_hashes and record_hashes[key] != entry['sha256']:
                    raise ValueError('Conflicting host observation branches')
                record_hashes[key] = entry['sha256']
        proofs.update(manifest.get('completed_jobs', {}))
    contract = tree[0][1].get('phase_contract')
    complete = bool(contract and contract['expected_jobs'] and set(contract['expected_jobs']) <= proofs.keys())
    if complete and contract['remote_required']:
        remote = transport(StoragePolicy.model_validate(contract['policy']))
        for model in set(contract['expected_jobs'].values()):
            handoff = contract['handoffs'].get(model)
            expected = {proofs[name]['identity'] for name, member in contract['expected_jobs'].items() if member == model}
            if not handoff or set(handoff.get('identities', [])) != expected:
                complete = False; break
            remote.verify(handoff['marker'])
    return {name: sorted(ids) for name, ids in frontier.items()}, hosts, complete


def checkpoint_status(reference, cfg, root=None):
    tree = verified_tree(reference, cfg)
    store, manifest, pointer = tree[0]
    frontier, hosts, complete = tree_progress(tree)
    owner = Ownership(Objects(cfg.ownership, cfg.storage), cfg.run_id, cfg.maximum_manifest_bytes)
    state, _ = owner.read()
    result = {'status': 'CHECKPOINT_VERIFIED', 'checkpoint': pointer, 'generation': manifest['generation'],
        'age_seconds': max(0, time.time()-manifest['timestamp']), 'recoverable_observations': sum(map(len, frontier.values())),
        'filesystem_checkpoint_progress': frontier if not store.remote else None,
        's3_checkpoint_progress': frontier if store.remote else None,
        'hosts': hosts, 'frontier': frontier,
        'local_progress': None, 'pending_bytes': None, 'unprotected_work': None,
        'unknowns': ['Live local progress, pending bytes and unprotected work require the active host journals'],
        'ownership': state, 'phase_complete': complete, 'scientific_gate_evidence': False}
    if root is not None:
        root = Path(root)
        session = root/'.recovery/owner-session.json'
        if state is not None and session.exists() and read_json(session).get('run_id') == cfg.run_id:
            owner.value = state
            live = Checkpoints(root, cfg, objects=store, owner=owner).status()
            for key in ('local_progress', 'local_progress_scope', 'pending_bytes', 'upload_pending_bytes', 'upload_failed'):
                result[key] = live[key]
            selected = root/'.recovery/last-checkpoint.json'
            local_pointer = manifest.get('hosts', {}).get(cfg.host_id, pointer) if cfg.host_id else pointer
            if selected.exists() and digest(read_json(selected)) == digest(local_pointer):
                result['unprotected_work'] = live['unprotected_work']
                result['unknowns'] = live['unknowns']
            else: result['unknowns'] = ['Unprotected work is unknown for a checkpoint other than the live host latest reference']
    return result


@internal_operation
def import_run(source, destination, cfg, apparatus_root):
    """Stopped retained-EBS/Lambda tree import. Never merges conflicting branches."""
    source = Path(source).resolve()
    evidence = acceptance(apparatus_root, cfg, source_digest(source))
    # Older writers do not participate in v2.3 fencing; explicit stopped-writer evidence
    # is required for adoption, rather than mistaking a local lock for remote fencing.
    if evidence.get('stopped_run_root') != str(source): raise ValueError('Import needs acceptance naming the stopped original run root')
    from econ_interp.shared.checkpoint_contract import CONTRACT, adopt_launch
    if not (source/CONTRACT).exists():
        adopt_launch(source, cfg, cfg.relaunch)
    owner = Ownership(Objects(cfg.ownership, cfg.storage), cfg.run_id, cfg.maximum_manifest_bytes)
    owner.acquire(cfg.lease_seconds)
    service = Checkpoints(source, cfg, owner=owner)
    result = service.checkpoint()
    owner.release()
    return restore(result['checkpoint'], destination, cfg, apparatus_root=apparatus_root)


def adopted_identity(root, identity):
    """Explicit versioned mapping; never rewrite an existing identity file."""
    path = Path(root)/'.recovery'/'adoption.json'
    if not path.exists(): return identity
    value = read_json(path)
    if value['schema_version'] != 1 or value['recovery_source_sha256'] != source_digest(root):
        raise ValueError('Recovery implementation changed since adoption')
    output = identity.get('run', {}).get('output_path')
    if not output: return identity
    old_path = checked_path(root, output)/'records'/'identity.json'
    if not old_path.exists():
        return {**identity,'source_sha256':value['observation_source_sha256']} if 'source_sha256' in identity else identity
    old = read_json(old_path)
    if old['hash'] != digest(old['inputs']) or old['inputs'].get('source_sha256') not in value['adopted_source_sha256']:
        raise ValueError('Unaccepted old observation identity')
    ignored = {'source_sha256', 'git_commit'}
    for key, item in identity.items():
        if key in ignored: continue
        if item == old['inputs'].get(key): continue
        if key == 'runtime' and value.get('runtime_mappings', {}).get(digest(item)) == digest(old['inputs'].get(key)):
            continue
        raise ValueError('Adoption changes immutable observation input: '+key)
    # inputs() also serves fleet planning before runtime/authorization is attached.
    return {k: old['inputs'].get(k, v) for k,v in identity.items()}


def compatible_source(root, expected):
    from econ_interp.shared.io import source_hash
    if expected == source_hash(): return True
    path = Path(root)/'.recovery'/'adoption.json'
    if not path.exists(): return False
    value = read_json(path)
    return value['recovery_source_sha256'] == source_digest(root) and expected in value['adopted_source_sha256']


def commit_guard():
    # Callable immediately before external manifest/completion publication.
    fence()


def capacity_allowance(report):
    path = os.environ.get('Y1_CHECKPOINT_CONFIG')
    if not path or 'checkpoint_pending_allowance_bytes' in report: return report
    cfg = load_config(path)
    return {**report, 'checkpoint_pending_allowance_bytes': cfg.maximum_pending_bytes,
            'required_bytes': report['required_bytes']+cfg.maximum_pending_bytes}


def validate_saved_plans(root, phase):
    """Reject lost or conflicting task definitions and changed persisted batches."""
    for path in Path(root).rglob('records/identity.json'):
        identity=read_json(path)['inputs']
        run=identity.get('run')
        if run and run.get('phase') != phase: raise ValueError('Checkpoint input selection crosses phase')
        if run:
            if str(path.parent.parent.relative_to(root)) != run['output_path']:
                raise ValueError('Saved run output path differs from its record location')
            for field in ('model_config_path','dependency_lock_path','split_manifest','sequence_manifest'):
                if run.get(field) and not checked_path(root,run[field]).is_file():
                    raise ValueError('Missing checkpoint input dependency: '+run[field])
            from econ_interp.shared.config import load, ModelConfig
            if 'model' in identity and load(checked_path(root, run['model_config_path']), ModelConfig).model_dump() != identity['model']:
                raise ValueError('Saved model/tokenizer revision or configuration changed')
            bindings = [('dependency_lock_path', 'dependency_lock_sha256'), ('split_manifest', 'splits_sha256')]
            for field, binding in bindings:
                if identity.get(binding) and file_hash(checked_path(root, run[field])) != identity[binding]:
                    raise ValueError('Saved dependency binding changed: '+field)
            if identity.get('gates_sha256') and file_hash(checked_path(root, 'config/gates.yaml')) != identity['gates_sha256']:
                raise ValueError('Checkpoint study gates differ from observation identity')
            if run.get('stimuli_path'):
                inputs=checked_path(root,run['stimuli_path'])
                manifest_path=inputs/'design_manifest.json'
                if not manifest_path.is_file(): raise ValueError('Missing constructed input manifest')
                manifest=read_json(manifest_path)
                identity=read_json(path)['inputs']
                if identity.get('stimuli_manifest')!=digest(manifest): raise ValueError('Constructed inputs differ from original identity')
                for name,sha in manifest['files'].items():
                    if file_hash(checked_path(inputs,name))!=sha: raise ValueError('Constructed input dependency checksum mismatch')
    for path in Path(root).rglob('tasks.sqlite'):
        plan_path = path.parent/'plan.json'
        if not plan_path.exists(): raise ValueError('Fleet database has no saved plan')
        plan = read_json(plan_path)
        if plan['plan_sha256'] != digest(plan['identity']) or plan['phase'] != phase: raise ValueError('Fleet plan identity/scope mismatch')
        definitions = {t['id']:t for t in plan['tasks']}
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            rows = list(db.execute('SELECT * FROM tasks'))
            if {r['id'] for r in rows} != set(definitions): raise ValueError('Fleet task coverage mismatch')
            for row in rows:
                task = definitions[row['id']]
                if json.loads(row['payload']) != task['payload'] or json.loads(row['dependencies']) != task['dependencies']:
                    raise ValueError('Fleet task definition mismatch')
                if not set(task['dependencies']) <= definitions.keys(): raise ValueError('Missing fleet task dependency')
    for path in Path(root).rglob('batch-plan.json'):
        plan = read_json(path); flat = [item for batch in plan for item in batch]
        if not flat or any(type(i) is not int or i<0 for i in flat) or len(flat) != len(set(flat)):
            raise ValueError('Invalid persisted batch membership')
        identity = read_json(path.parent/'records/identity.json')['inputs']
        if sorted(flat) != list(range(len(identity['selection']['selected_prompt_ids']))):
            raise ValueError('Saved batch plan does not cover selection')


@contextmanager
def host_server(service):
    """Authenticated host export endpoint; active databases remain host-local."""
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    import hmac
    if service.cfg.host_id is None:
        yield; return
    endpoint = urlsplit(service.cfg.host_endpoints[service.cfg.host_id])
    if endpoint.scheme != 'http' or not endpoint.hostname or endpoint.port is None:
        raise ValueError('Supply an explicit private host checkpoint HTTP endpoint and port')
    token = os.environ.get(FLEET_DEFAULTS['token_environment'])
    if not token: raise ValueError('Host checkpoint endpoint requires fleet authentication')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args): pass
        def do_POST(self):
            if not hmac.compare_digest(self.headers.get('Authorization',''),'Bearer '+token):
                self.send_error(401); return
            try:
                if self.path != '/checkpoint-host': raise ValueError('Unknown host recovery action')
                length=int(self.headers.get('Content-Length',0))
                if not 0<length<=FLEET_DEFAULTS['http_max_body_bytes']: raise ValueError('Invalid host checkpoint request size')
                request=json.loads(self.rfile.read(length))
                value=service.checkpoint(stop=request.get('stop',False),local_only=True)
                payload=canonical(value);self.send_response(200)
            except (ValueError,OSError,KeyError,RuntimeError) as exc:
                payload=canonical({'status':'BLOCKED','reason':str(exc)});self.send_response(409)
            self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    server=ThreadingHTTPServer((endpoint.hostname,endpoint.port),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try: yield
    finally:
        server.shutdown();server.server_close();thread.join(service.cfg.shutdown_seconds)


def operational_path(archive, name):
    """Resolve old absolute ledger locators without altering hashed archive metadata."""
    path=Path(name).resolve()
    for root in (Path(archive).resolve(),*Path(archive).resolve().parents):
        marker=root/'.recovery/relocation.json'
        if marker.exists():
            for old in read_json(marker)['prior_roots']:
                if path.is_relative_to(old): return root/path.relative_to(old)
            break
    return path


def continuation_source(root, current):
    path=Path(root)/'.recovery/adoption.json'
    if not path.exists(): return current
    binding=read_json(path)
    if binding['recovery_source_sha256']!=source_digest(root): raise ValueError('Recovery source changed after adoption')
    return binding['observation_source_sha256']


def deadline_expired():
    deadline=getattr(_local,'deadline',None)
    return deadline is not None and time.monotonic()>=deadline


@contextmanager
def deadline_scope(deadline):
    previous = getattr(_local, 'deadline', None)
    _local.deadline = min(previous, deadline) if previous is not None else deadline
    try: yield
    finally: _local.deadline = previous


def deadline_check():
    if deadline_expired():
        raise TimeoutError('Checkpoint-and-stop deadline exceeded; prior committed checkpoint retained')


def remaining_seconds(maximum):
    deadline_check()
    deadline = getattr(_local, 'deadline', None)
    return maximum if deadline is None else min(maximum, deadline-time.monotonic())


def copy_stream(source, target):
    while True:
        deadline_check()
        chunk = source.read(1024*1024)
        if not chunk: break
        target.write(chunk)
    deadline_check()


def copy_file(source, target):
    with open(source, 'rb') as src, open(target, 'wb') as dst:
        copy_stream(src, dst)


def file_objects(entry):
    return entry['parts'] if 'parts' in entry else [entry['object']]


def publish_file(store, path, entry):
    if not store.remote or entry['size_bytes']<=store.remote.policy.max_object_bytes:
        return {'object':store.put(path,'objects/'+entry['sha256'])}
    parts=[]
    # The part file is temporary local storage, not an unbounded in-memory buffer.
    with open(path,'rb') as source, tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        while True:
            part=Path(tmp)/'part';remaining=store.remote.policy.max_object_bytes
            with part.open('wb') as out:
                while remaining:
                    deadline_check()
                    data=source.read(min(remaining,1024*1024))
                    if not data:break
                    out.write(data);remaining-=len(data)
            if not part.stat().st_size:break
            parts.append(store.put(part,'objects/'+file_hash(part)))
    return {'parts':parts}


def restore_file(store, entry, target):
    refs=file_objects(entry)
    if len(refs)==1:store.get(refs[0],target)
    else:
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp, target.open('wb') as out:
            for ref in refs:
                part=Path(tmp)/'part';store.get(ref,part)
                with part.open('rb') as source:copy_stream(source,out)
    if target.stat().st_size!=entry['size_bytes'] or file_hash(target)!=entry['sha256']:
        raise ValueError('Restored file checksum mismatch')
    with target.open('rb') as handle:os.fsync(handle.fileno())


def stop_requested():
    if _runtime is None:return False
    if _runtime.stopped or (_runtime.owner.value or {}).get('stop_admission'):return True
    marker=_runtime.root/'.recovery/stopped.json'
    return marker.exists() and read_json(marker)['epoch']==_runtime.owner.value['epoch']

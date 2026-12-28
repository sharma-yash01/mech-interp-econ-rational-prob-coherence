"""Durable producer/consumer upload ledger. GPU producers never call S3.

SQLite is local to a host; only file locators cross process boundaries. The
uploader can outlive GPU workers and recover after any upload/receipt transition.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, closing
from pathlib import Path
import base64
import json
import os
import random
import shutil
import sqlite3
import threading
import time

from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json, atomic_bytes
from econ_interp.shared.storage import StoragePolicy, ObjectWriter, S3, contained, destination
from econ_interp.shared.storage_lifetime import object_lock, locked_path


def options():
    from econ_interp.shared.config import UPLOAD_DEFAULTS
    value=dict(UPLOAD_DEFAULTS)
    for name in ('workers','verification_workers','audit_workers','attempts','http_pool_connections','maximum_host_requests','audit_page_objects'):
        if type(value[name]) is not int or value[name]<=0:raise ValueError('Invalid upload control: '+name)
    if not 0<=value['reserved_completion_requests']<value['maximum_host_requests']:
        raise ValueError('Completion request reserve must fit the host request budget')
    if not 0<value['spool_low_fraction']<value['spool_high_fraction']<1:
        raise ValueError('Spool watermarks must be ordered fractions')
    return value


class SDK(S3):
    """Thread-safe low-level client, created in its owning process; no nested pool."""
    def __init__(self, policy, client=None):
        super().__init__(policy)
        self.session = None
        if client is None:
            import boto3
            from botocore.config import Config
            cfg = options()
            self.session = boto3.session.Session()
            client = self.session.client('s3', region_name=policy.region,
                config=Config(max_pool_connections=cfg['http_pool_connections'],
                    connect_timeout=cfg['request_timeout_seconds'], read_timeout=cfg['request_timeout_seconds'],
                    retries={'total_max_attempts': cfg['sdk_request_attempts']}))
        self.client = client
        self.io_ledger=UploadLedger(Path(os.environ['Y1_ROOT'])/options()['ledger_path']) if os.environ.get('Y1_ROOT') else None

    def call(self, operation, *args):
        key=args[args.index('--key')+1] if '--key' in args else ''
        kind='payload' if operation=='put-object' and '/objects/' in key else 'completion'
        with request_slot(self.io_ledger,kind):return self._call(operation,*args)

    def _call(self, operation, *args):
        # Keep the established transport contract, including versioned GETs.
        flags = dict(zip(args[::2], args[1::2])) if operation != 'get-object' else dict(zip(args[:-1:2], args[1:-1:2]))
        kwargs = {'Bucket': self.policy.bucket, 'ExpectedBucketOwner': self.policy.owner}
        mapping = {'--key': 'Key', '--version-id': 'VersionId', '--checksum-mode': 'ChecksumMode',
            '--if-match': 'IfMatch', '--if-none-match': 'IfNoneMatch', '--checksum-algorithm': 'ChecksumAlgorithm',
            '--checksum-sha256': 'ChecksumSHA256', '--server-side-encryption': 'ServerSideEncryption',
            '--ssekms-key-id': 'SSEKMSKeyId'}
        kwargs.update({mapping[k]: v for k, v in flags.items() if k in mapping})
        from econ_interp.shared.checkpoint import remaining_seconds, deadline_check, copy_stream, _local
        deadline_check()
        client = self.client
        if self.session is not None and getattr(_local, 'deadline', None) is not None:
            from botocore.config import Config
            remaining = remaining_seconds(options()['request_timeout_seconds'])
            client = self.session.client('s3', region_name=self.policy.region,
                config=Config(connect_timeout=remaining, read_timeout=remaining,
                              retries={'total_max_attempts': 1}, max_pool_connections=1))
        try:
            if operation == 'put-object':
                with open(flags['--body'], 'rb') as body:
                    response = client.put_object(**kwargs, Body=body)
                    deadline_check()
                    return response
            response = getattr(client, operation.replace('-', '_'))(**kwargs)
            if operation == 'get-object':
                with response['Body'] as stream, open(args[-1], 'wb') as out:
                    copy_stream(stream, out)
                response.pop('Body', None)
            deadline_check()
            return response
        except Exception as exc:
            error = getattr(exc, 'response', {}).get('Error', {}).get('Code')
            if error in {'404', 'NoSuchKey', 'NotFound'}: raise FileNotFoundError('Missing S3 object') from exc
            if error in {'412', 'PreconditionFailed'}: raise FileExistsError('Immutable S3 object exists') from exc
            raise
        finally:
            if client is not self.client: client.close()

    def check_private(self):
        config = self.call('get-public-access-block')['PublicAccessBlockConfiguration']
        if not config or not all(config.get(k) is True for k in ('BlockPublicAcls','IgnorePublicAcls','BlockPublicPolicy','RestrictPublicBuckets')):
            raise ValueError('All S3 public-access blocks must be enabled')
        region = self.call('get-bucket-location').get('LocationConstraint') or 'us-east-1'
        if ('eu-west-1' if region == 'EU' else region) != self.policy.region: raise ValueError('S3 region mismatch')
        return {'private_access_verified': True, 'transport': 'sdk'}

    def put(self,path,key):
        self.validate_key(key);size=Path(path).stat().st_size
        if size>self.policy.max_object_bytes:raise ValueError('Object exceeds bounded PUT policy')
        sha=file_hash(path);ref={'schema_version':self.policy.schema_version,'key':key,'sha256':sha,'size_bytes':size}
        try:
            self.call('put-object','--key',key,'--body',str(path),'--if-none-match','*',
                '--checksum-algorithm','SHA256','--checksum-sha256',base64.b64encode(bytes.fromhex(sha)).decode(),
                '--server-side-encryption',self.policy.encryption,
                *(['--ssekms-key-id',self.policy.kms_key_id] if self.policy.kms_key_id else []))
        except FileExistsError:pass
        except Exception as original:
            # A timed-out response does not establish whether PUT committed.
            try:h=self.verify(ref)
            except Exception:raise original
            return {**ref,'version_id':h.get('VersionId')}
        h=self.verify(ref)
        return {**ref,'version_id':h.get('VersionId')}


_CLIENTS={}
_CLIENTS_LOCK=threading.Lock()


def transport(policy):
    key=(os.getpid(),options()['transport'],digest(policy.model_dump()))
    with _CLIENTS_LOCK:
        if key not in _CLIENTS:
            client=(destination(policy) if policy.backend == 'filesystem' else
                    SDK(policy) if options()['transport']=='sdk' else S3(policy))
            client.check_private()
            _CLIENTS[key]=client
        return _CLIENTS[key]


class UploadLedger:
    def __init__(self, path):
        self.path = Path(path).resolve(); self.path.parent.mkdir(parents=True, exist_ok=True)
        with object_lock(self.path), self.db() as db:
            if db.execute('PRAGMA journal_mode').fetchone()[0] != 'wal':
                db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE IF NOT EXISTS uploads (id TEXT PRIMARY KEY, path TEXT NOT NULL, policy TEXT NOT NULL, ref TEXT NOT NULL, state TEXT NOT NULL, attempts INTEGER NOT NULL, due REAL NOT NULL, lease REAL NOT NULL, error TEXT, created REAL NOT NULL, updated REAL NOT NULL, evict INTEGER NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS reservations (id TEXT PRIMARY KEY, bytes INTEGER NOT NULL, pid INTEGER NOT NULL, birth REAL NOT NULL)')
            db.execute('CREATE INDEX IF NOT EXISTS upload_state_due ON uploads(state,due,lease)')
            db.execute('CREATE TABLE IF NOT EXISTS io_leases (id TEXT PRIMARY KEY, expires REAL NOT NULL, kind TEXT NOT NULL)')

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.path, timeout=options()['sqlite_timeout_seconds'])) as db, db:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA synchronous=FULL')
            yield db

    @locked_path
    def enqueue(self, path, policy, ref, evict=False):
        path = Path(path).resolve()
        old = self.lookup(policy, ref)
        if old is not None:
            original = old['ref']
            if any(original.get(k) != ref.get(k) for k in ('key', 'sha256', 'size_bytes', 'schema_version', 'receipt_key')) or old['policy'] != canonical(policy.model_dump()).decode():
                raise ValueError('Upload key/policy collision')
            if old['state'] in {'MANIFEST_COMMITTED', 'LOCAL_EVICTABLE'}:
                receipt = Path(old['path']).parent/(digest(ref['key'])+'.receipt.json')
                saved = read_json(receipt)
                if any(saved.get(k) != original.get(k) for k in ('key', 'sha256', 'size_bytes', 'schema_version', 'version_id')):
                    raise ValueError('Upload receipt mismatch')
                if path.exists() and (file_hash(path) != ref['sha256'] or path.stat().st_size != ref['size_bytes']):
                    raise ValueError('Corrupt existing content object')
                return old['id']
        if not path.is_file() or file_hash(path) != ref['sha256'] or path.stat().st_size != ref['size_bytes']:
            raise ValueError('Only sealed checksummed files can enter upload ledger')
        ident = self.object_id(policy, ref); now = time.time()
        due = now + (policy.transfer_interval_seconds or 0)
        with self.db() as db:
            db.execute('INSERT OR IGNORE INTO uploads VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                (ident, str(path), canonical(policy.model_dump()).decode(), canonical(ref).decode(),
                 'LOCAL_SEALED', 0, due, 0, None, now, now, int(evict)))
            old = db.execute('SELECT * FROM uploads WHERE id=?', (ident,)).fetchone()
            original = json.loads(old['ref'])
            if (original['sha256'], original['size_bytes']) != (ref['sha256'], ref['size_bytes']) or old['policy'] != canonical(policy.model_dump()).decode():
                raise ValueError('Upload key/policy collision')
        return ident

    @staticmethod
    def object_id(policy, ref):
        # Preserve historical S3 IDs, but isolate different filesystem mounts.
        owner = ['filesystem', policy.filesystem_root] if policy.backend == 'filesystem' else policy.bucket
        return digest([owner, ref['key']])

    def expedite(self, scope=None):
        """Drain/pressure may start newly sealed transfers before their timer.

        Failed attempts retain retry backoff; this never clears terminal errors.
        """
        with self.db() as db:
            sql = "UPDATE uploads SET due=MIN(due,?) WHERE state='LOCAL_SEALED' AND attempts=0"
            args = [time.time()]
            if scope is not None:
                prefix = str(Path(scope).resolve())+os.sep
                sql += ' AND substr(path,1,?)=?'; args += [len(prefix), prefix]
            db.execute(sql, args)

    def reserve(self, ident, size, policy):
        extra = 0
        if os.environ.get('Y1_CHECKPOINT_CONFIG'):
            from econ_interp.shared.checkpoint import load_config
            extra = load_config(os.environ['Y1_CHECKPOINT_CONFIG']).maximum_pending_bytes
        return self.reserve_bytes(ident, size, policy.spool_bytes+extra, policy.reserve_bytes,
                                  capture_capacity=policy.spool_bytes)

    def reserve_bytes(self, ident, size, capacity, reserve_bytes, *, capture_capacity=None):
        import psutil
        if size < 0: raise ValueError('Negative spool reservation')
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            for row in db.execute('SELECT id,pid,birth FROM reservations').fetchall():
                try:alive=psutil.Process(row['pid']).create_time()==row['birth']
                except psutil.NoSuchProcess:alive=False
                if not alive:db.execute('DELETE FROM reservations WHERE id=?',(row['id'],))
            other = db.execute('SELECT COALESCE(SUM(bytes),0) FROM reservations WHERE id!=?', (ident,)).fetchone()[0]
            pending = sum(json.loads(r['ref'])['size_bytes'] for r in db.execute("SELECT ref FROM uploads WHERE state!='LOCAL_EVICTABLE'"))
            if capture_capacity is not None:
                capture = db.execute("SELECT COALESCE(SUM(bytes),0) FROM reservations WHERE id!=? AND id NOT LIKE 'checkpoint:%'", (ident,)).fetchone()[0]
                if size+capture+pending > capture_capacity: return False
            free = shutil.disk_usage(self.path.parent).free
            if size+other+pending > capacity or free < size+other+reserve_bytes:
                return False
            db.execute('INSERT OR REPLACE INTO reservations VALUES (?,?,?,?)', (ident, size,os.getpid(),psutil.Process().create_time()))
        return True

    def release(self, ident):
        with self.db() as db: db.execute('DELETE FROM reservations WHERE id=?', (ident,))

    def acquire_io(self,ident,kind):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE');db.execute('DELETE FROM io_leases WHERE expires<?',(time.time(),))
            total=db.execute('SELECT COUNT(*) FROM io_leases').fetchone()[0]
            payload=db.execute("SELECT COUNT(*) FROM io_leases WHERE kind='payload'").fetchone()[0]
            cfg=options()
            if total>=cfg['maximum_host_requests'] or kind=='payload' and payload>=cfg['maximum_host_requests']-cfg['reserved_completion_requests']:return False
            db.execute('INSERT OR REPLACE INTO io_leases VALUES (?,?,?)',(ident,time.time()+cfg['lease_seconds'],kind))
        return True

    def release_io(self,ident):
        with self.db() as db:db.execute('DELETE FROM io_leases WHERE id=?',(ident,))

    def lookup(self, policy, ref):
        with self.db() as db:
            row = db.execute('SELECT * FROM uploads WHERE id=?', (self.object_id(policy, ref),)).fetchone()
        if row is None: return None
        value = dict(row); value['ref'] = json.loads(value['ref'])
        if value['ref']['sha256'] != ref['sha256'] or value['ref']['size_bytes'] != ref['size_bytes']:
            raise ValueError('Ledger checksum mismatch')
        return value

    def claim(self, stage, scope=None):
        now = time.time()
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            # Expired tasks resume the same immutable operation, never infer success.
            allowed = ('LOCAL_SEALED', 'UPLOADING') if stage == 'upload' else ('REMOTE_VERIFIED', 'MANIFEST_COMMITTED')
            sql = 'SELECT * FROM uploads WHERE state IN (?,?) AND due<=? AND lease<=?'
            args = [*allowed, now, now]
            if scope is not None:
                prefix = str(Path(scope).resolve())+os.sep
                sql += ' AND substr(path,1,?)=?'; args += [len(prefix), prefix]
            row = db.execute(sql+' ORDER BY created LIMIT 1', args).fetchone()
            if row is None: return None
            db.execute('UPDATE uploads SET lease=?, updated=? WHERE id=?', (now+options()['lease_seconds'], now, row['id']))
            return dict(row)

    def update(self, ident, state, ref=None, release=True):
        with self.db() as db:
            lease = 0 if release else time.time()+options()['lease_seconds']
            if ref is None:
                db.execute('UPDATE uploads SET state=?, lease=?, updated=?, error=NULL WHERE id=?', (state, lease, time.time(), ident))
            else:
                db.execute('UPDATE uploads SET state=?, ref=?, lease=?, updated=?, error=NULL WHERE id=?', (state, canonical(ref).decode(), lease, time.time(), ident))

    def failed(self, row, exc):
        count = row['attempts']+1; cfg = options()
        code = getattr(exc, 'response', {}).get('Error', {}).get('Code')
        terminal = isinstance(exc, (ValueError, PermissionError)) or code in {'AccessDenied', 'InvalidAccessKeyId', 'InvalidRequest', 'BadDigest'} or count >= cfg['attempts']
        # Infrastructure jitter must not advance the experimental Python RNG.
        delay = random.SystemRandom().uniform(0, min(cfg['retry_max_seconds'], cfg['retry_base_seconds']*2**row['attempts']))
        with self.db() as db:
            db.execute('UPDATE uploads SET state=CASE WHEN ? THEN ? ELSE state END, attempts=?, due=?, lease=0, error=?, updated=? WHERE id=?',
                (terminal, 'FAILED', count, time.time()+delay, type(exc).__name__, time.time(), row['id']))

    def status(self,scope=None):
        with self.db() as db:
            if scope is None: rows=list(db.execute('SELECT state,ref,created,error FROM uploads'))
            else:
                prefix=str(Path(scope).resolve())+os.sep
                rows=list(db.execute('SELECT state,ref,created,error FROM uploads WHERE substr(path,1,?)=?',(len(prefix),prefix)))
        counts = {}; pending = 0; oldest = None
        for row in rows:
            counts[row['state']] = counts.get(row['state'], 0)+1
            if row['state'] != 'LOCAL_EVICTABLE':
                pending += json.loads(row['ref'])['size_bytes']
                oldest = row['created'] if oldest is None else min(oldest, row['created'])
        return {'states': counts, 'pending_bytes': pending, 'oldest_pending_seconds': time.time()-oldest if oldest else None,
                'status': 'FAILED' if counts.get('FAILED') else 'REMOTE_VERIFIED' if not pending else 'UPLOADS_PENDING'}

    def pending(self):
        with self.db() as db:
            rows=db.execute("SELECT state,ref FROM uploads WHERE state IN ('LOCAL_SEALED','UPLOADING','REMOTE_VERIFIED','MANIFEST_COMMITTED','FAILED')")
            size=0;failed=False
            for row in rows:
                size+=json.loads(row['ref'])['size_bytes'];failed=failed or row['state']=='FAILED'
        return size,failed

    def wait(self, timeout=None,scope=None):
        self.expedite(scope)
        deadline = time.monotonic()+(options()['wait_timeout_seconds'] if timeout is None else timeout)
        while True:
            value = self.status(scope)
            if value['status'] == 'FAILED': raise OSError('Upload ledger contains terminal failures; inspect status')
            if value['status'] == 'REMOTE_VERIFIED': return value
            if time.monotonic() >= deadline: raise TimeoutError('Uploads are still pending')
            time.sleep(options()['poll_seconds'])


class UploadService:
    def __init__(self, ledger, factory=transport, *, scope=None):
        self.scope = scope
        self.ledger = ledger; self.factory = factory; self.clients = {}; self.lock = threading.Lock()

    def client(self, policy):
        key = digest(policy.model_dump())
        with self.lock:
            if key not in self.clients:
                client = self.factory(policy); client.check_private(); self.clients[key] = client
            return self.clients[key]

    def step(self, stage):
        from econ_interp.shared.checkpoint import admission
        with admission(): return self._step(stage)

    def _step(self, stage, row=None):
        if row is None:
            row = self.ledger.claim(stage, self.scope)
            if row is None: return False
            with object_lock(row['path']):
                return self._step(stage, row)
        try:
            policy = StoragePolicy.model_validate(json.loads(row['policy'])); ref = json.loads(row['ref'])
            remote = self.client(policy); path = Path(row['path'])
            if stage == 'upload':
                self.ledger.update(row['id'], 'UPLOADING', release=False)
                if not path.exists():
                    # Crash after remote publication/local eviction: reconcile by HEAD.
                    remote.verify({k:v for k,v in ref.items() if k!='receipt_key'})
                else:
                    if path.stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
                        raise ValueError('Sealed source changed before transfer')
                    result = remote.put(path, ref['key'])
                    if any(result[k] != ref[k] for k in ('key', 'sha256', 'size_bytes')):
                        raise ValueError('Transfer result differs from queued object')
                    ref.update(result)
                # The established put() contract includes service checksum HEAD.
                self.ledger.update(row['id'], 'REMOTE_VERIFIED', ref)
            else:
                remote.verify({k:v for k,v in ref.items() if k!='receipt_key'})
                receipt = path.parent/(digest(ref['key'])+'.receipt.json')
                write_json(receipt, {k:v for k,v in ref.items() if k!='receipt_key'})
                from econ_interp.shared.checkpoint import commit_guard
                commit_guard()
                remote.put(receipt, ref['receipt_key'])
                self.ledger.update(row['id'], 'MANIFEST_COMMITTED', ref, release=False)
                if row['evict']:
                    with object_lock(path):
                        if path.exists():
                            if file_hash(path) != ref['sha256'] or path.stat().st_size != ref['size_bytes']:
                                raise ValueError('Refusing eviction of changed source')
                            path.unlink()
                self.ledger.update(row['id'], 'LOCAL_EVICTABLE', ref)
            return True
        except BaseException as exc:
            if isinstance(exc, (KeyboardInterrupt, SystemExit)): raise
            import logging
            logging.getLogger(__name__).exception(
                'Storage operation=%s object=%s path=%s ledger_state=%s',
                stage, row['id'], row['path'], row['state'])
            self.ledger.failed(row, exc)
            return True

    def run(self, stop):
        cfg = options()
        def loop(stage):
            while not stop.is_set():
                from econ_interp.shared.checkpoint import stop_requested
                if stop_requested():return
                try:
                    if not self.step(stage): stop.wait(cfg['poll_seconds'])
                except ValueError:
                    if stop_requested():return
                    raise
        with ThreadPoolExecutor(max_workers=cfg['workers']+cfg['verification_workers']) as pool:
            futures = [pool.submit(loop, stage) for stage, n in [('upload',cfg['workers']),('verify',cfg['verification_workers'])] for _ in range(n)]
            for future in futures: future.result()


class AsyncObjectWriter(ObjectWriter):
    """Same archive API; persistent ledger, not network futures, owns the uploads."""
    asynchronous = True

    def __init__(self, root, policy, namespace, *, study_root, object_pool=None):
        if policy.backend == 'filesystem' and Path(study_root).resolve().is_relative_to(Path(policy.filesystem_root).resolve()):
            raise ValueError('Live upload ledger must remain outside the destination filesystem')
        previous=read_json(Path(root)/'storage.json').get('async_ledger') if (Path(root)/'storage.json').exists() else None
        super().__init__(root, policy, namespace, object_pool)
        self.remote = None  # Parent only serializes locally.
        self.ledger = UploadLedger(Path(study_root)/options()['ledger_path'])
        value = read_json(self.root/'storage.json')
        # Preserve hashed historical storage metadata; readers relocate operational paths.
        value['async_ledger'] = previous or str(self.ledger.path)
        write_json(self.root/'storage.json', value)

    def begin(self): pass

    def room(self):
        pending,failed = self.ledger.pending()
        if failed: raise OSError('Background upload failed; sealed local data retained')
        if not getattr(self,'reservation_id',None) and pending+self.policy.max_object_bytes > self.policy.spool_bytes*options()['spool_high_fraction']:
            self.ledger.expedite()
            deadline = time.monotonic()+options()['wait_timeout_seconds']
            while self.ledger.pending()[0] > self.policy.spool_bytes*options()['spool_low_fraction']:
                if time.monotonic() >= deadline: raise TimeoutError('Upload spool remains full')
                if self.ledger.pending()[1]: raise OSError('Upload failed while applying backpressure')
                time.sleep(options()['poll_seconds'])
        if shutil.disk_usage(self.root).free<self.policy.reserve_bytes+self.policy.max_object_bytes:
            raise OSError('Reserved local disk headroom exhausted')

    def _sealed(self, ref):
        if 'object' not in ref:
            from econ_interp.shared.io import sync_directory
            sync_directory(self.root/'shards')
            remote = {'schema_version': self.policy.schema_version, 'key': f'{self.policy.prefix}/objects/{self.namespace}/{ref["sha256"]}',
                      'sha256': ref['sha256'], 'size_bytes': ref['size_bytes'],
                      'receipt_key': f'{self.policy.prefix}/receipts/{self.namespace}/{ref["sha256"]}.json'}
            ref['object'] = remote
            self.ledger.enqueue(self.root/ref['file'], self.policy, remote, evict=True)
            if cached_verification(self.root,remote): (self.root/ref['file']).unlink(missing_ok=True)

    def drain(self): self.ledger.wait(scope=self.root)
    def flush_local(self): pass  # tensor(), indexes and enqueue() fsync before return.

    def publish(self, path, kind):
        # Object receipts protect chunks before trajectory closure. The model
        # handoff later publishes canonical score/index files after dependency audit.
        if self.policy.transfer_interval_seconds is not None:
            # Immutable trajectory indexes travel with the payload stream. Full
            # scores/source/input closure is published by the final handoff.
            path = Path(path)
            if path.stat().st_size > self.policy.max_object_bytes:
                raise ValueError('Trajectory metadata exceeds the transfer object bound')
            sha = file_hash(path)
            ref = {'schema_version': 1, 'key': f'{self.policy.prefix}/{kind}/{self.namespace}/{sha}.json',
                   'sha256': sha, 'size_bytes': path.stat().st_size,
                   'receipt_key': f'{self.policy.prefix}/receipts/{self.namespace}/{sha}.json'}
            self.ledger.enqueue(path, self.policy, ref)
        return {'local_path': str(path), 'sha256': file_hash(path), 'remote_pending': True}


def cached_verification(root, ref):
    value = read_json(Path(root)/'storage.json')
    path = value.get('async_ledger')
    if path:
        from econ_interp.shared.checkpoint import operational_path
        path=operational_path(root,path)
    if not path or not Path(path).is_file(): return False
    row = UploadLedger(path).lookup(StoragePolicy.model_validate(value['policy']), ref)
    return row is not None and row['state'] in {'MANIFEST_COMMITTED', 'LOCAL_EVICTABLE'}


@contextmanager
def reserve_capture(ledger, policy, size):
    """Acquire shared spool space before forwarding a trajectory."""
    from uuid import uuid4

    slot = 'step6:'+uuid4().hex
    if not 0 < size <= policy.spool_bytes:
        raise OSError('A Step 6 trajectory exceeds the capture spool')
    config = options()
    deadline = time.monotonic()+config['wait_timeout_seconds']
    try:
        while True:
            if ledger.pending()[1]:
                raise OSError('Upload failure blocks new Step 6 capture')
            if ledger.reserve(slot, size, policy):
                break
            ledger.expedite()
            if time.monotonic() >= deadline:
                raise TimeoutError('Step 6 capture spool remains full')
            time.sleep(config['poll_seconds'])
        yield slot
    finally:
        ledger.release(slot)


def queue_file(ledger, policy, path, key):
    size = path.stat().st_size
    if size > policy.max_object_bytes:
        raise ValueError('Archive metadata exceeds the single-object limit')
    ref = {'schema_version': 1, 'key': key, 'sha256': file_hash(path), 'size_bytes': size,
           'receipt_key': f'{policy.prefix}/receipts/metadata/{digest(key)}.json'}
    ledger.enqueue(path, policy, ref)
    return ref


@contextmanager
def request_slot(ledger,kind):
    from econ_interp.shared.config import FLEET_DEFAULTS
    import uuid
    ident=uuid.uuid4().hex;client=None;global_slot=False;local_slot=False
    endpoint=os.environ.get(FLEET_DEFAULTS['endpoint_environment'])
    from econ_interp.shared.checkpoint import runtime, remaining_seconds, deadline_check
    if endpoint and runtime() is not None:
        from econ_interp.shared.fleet import Client
        client=Client(endpoint,os.environ[FLEET_DEFAULTS['token_environment']], timeout=remaining_seconds(FLEET_DEFAULTS['request_timeout_seconds']))
    deadline=time.monotonic()+remaining_seconds(options()['request_timeout_seconds'])
    try:
        while True:
            deadline_check()
            local_slot=ledger is None or ledger.acquire_io(ident,kind)
            global_slot=local_slot and (client is None or client.call('acquire-io',ident=ident,kind=kind))
            if global_slot:break
            if local_slot and ledger:ledger.release_io(ident);local_slot=False
            if time.monotonic()>=deadline:raise TimeoutError('S3 request concurrency budget is busy')
            time.sleep(options()['poll_seconds'])
        yield
    finally:
        if global_slot and client:
            try:client.call('release-io',ident=ident)
            except OSError:pass  # Expiring lease recovers a lost release.
        if local_slot and ledger:ledger.release_io(ident)


def audit_objects(remote,db):
    """Bounded unique-object audit; versioned receipts are journaled for recovery."""
    db.execute('CREATE TABLE IF NOT EXISTS audit (key TEXT PRIMARY KEY, ref TEXT NOT NULL, verified REAL NOT NULL)')
    def check(serialized):
        ref=json.loads(serialized)
        result=remote.resolve_ref(ref)
        remote.verify(result)
        receipt=None
        if ref.get('receipt_key'):
            h=remote.head(ref['receipt_key'])
            receipt={'schema_version':options()['schema_version'],'key':ref['receipt_key'],
                'size_bytes':h['ContentLength'],'sha256':base64.b64decode(h['ChecksumSHA256']).hex(),'version_id':h.get('VersionId')}
        return result,receipt
    last=''
    with ThreadPoolExecutor(max_workers=options()['audit_workers']) as pool:
        while True:
            rows=list(db.execute('SELECT key,ref FROM objects WHERE key>? ORDER BY key LIMIT ?', (last,options()['audit_page_objects'])))
            if not rows: break
            cached={};pending=[]
            for key,serialized in rows:
                audit_key=digest([remote.policy.model_dump(),key,json.loads(serialized)])
                old=db.execute('SELECT ref,verified FROM audit WHERE key=?',(audit_key,)).fetchone()
                if old and options()['audit_revalidate_after_seconds']>0 and time.time()-old[1]<options()['audit_revalidate_after_seconds']:
                    value=json.loads(old[0])
                    if value.get('object',{}).get('version_id') and (not value.get('receipt') or value['receipt'].get('version_id')):
                        cached[key]=(value['object'],value.get('receipt'));continue
                pending.append((key,serialized))
            checked=dict(zip((r[0] for r in pending),pool.map(check,[r[1] for r in pending])))
            for key,serialized in rows:
                ref,receipt=cached.get(key) or checked[key]
                audit_key=digest([remote.policy.model_dump(),key,json.loads(serialized)])
                if key not in cached:db.execute('INSERT OR REPLACE INTO audit VALUES (?,?,?)',(audit_key,canonical({'object':ref,'receipt':receipt}).decode(),time.time()))
                yield ref
                if receipt: yield receipt
            db.commit(); last=rows[-1][0]

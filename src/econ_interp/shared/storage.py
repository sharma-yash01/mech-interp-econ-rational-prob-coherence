# Wiring: Resolves exact local/S3 policy and ARN; supplies checksummed object I/O, bounded
# uploads, journals, eviction and lazy reads to archives. Called by scripts/run_sweep.py,
# econ_interp.shared.cache.cache, among other consumers.
"""Versioned exact-object storage. AWS CLI v2 supplies renewable credentials.

Only bounded single-PUT objects are supported: no multipart ETag is a checksum.
Pending object manifests make per-shard eviction recoverable before a trajectory
completes. They are never garbage-collected by the collector.
"""
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Literal
import base64
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import time

from pydantic import BaseModel, ConfigDict, Field, model_validator, model_serializer
from econ_interp.shared.io import canonical, digest, file_hash, read_json, write_json
from econ_interp.shared.storage_lifetime import object_lock, locked_path


class StoragePolicy(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal[1] = 1
    backend: Literal['local', 's3', 'filesystem']
    representation: Literal['exact_chunks_v1', 'intact_tensor_v1'] = 'exact_chunks_v1'
    chunk_tokens: int = Field(gt=0)
    max_object_bytes: int = Field(gt=4096, le=5_000_000_000)
    spool_bytes: int = Field(gt=0)
    reserve_bytes: int = Field(ge=0)
    reader_cache_bytes: int = Field(gt=0)
    workers: int = Field(gt=0)
    queue_objects: int = Field(gt=0)
    attempts: int = Field(gt=0)
    retry_seconds: float = Field(ge=0)
    timeout_seconds: int = Field(gt=0)
    remote_budget_bytes: int = Field(gt=0)
    bucket: str | None = None
    partition: Literal['aws', 'aws-cn', 'aws-us-gov'] | None = None
    region: str | None = None
    owner: str | None = None
    prefix: str | None = None
    encryption: Literal['AES256', 'aws:kms'] | None = None
    kms_key_id: str | None = None
    filesystem_root: str | None = None
    transfer_interval_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    @model_serializer(mode='wrap')
    def legacy_identity(self, handler):
        value = handler(self)
        # Existing local/S3 archives keep their exact policy identity.
        for name in ('filesystem_root', 'transfer_interval_seconds'):
            if value[name] is None: value.pop(name)
        return value

    @property
    def remote(self):
        return self.backend in {'s3', 'filesystem'}

    @model_validator(mode='after')
    def validate_policy(self):
        if self.backend == 'filesystem':
            if not self.filesystem_root or not Path(self.filesystem_root).is_absolute():
                raise ValueError('Filesystem storage requires an absolute mounted filesystem_root')
            if not self.prefix or self.transfer_interval_seconds is None:
                raise ValueError('Filesystem storage requires prefix and explicit transfer_interval_seconds')
            safe_relative(self.prefix)
        elif self.filesystem_root is not None:
            raise ValueError('filesystem_root is only valid for filesystem storage')
        if self.backend == 'local' and self.transfer_interval_seconds is not None:
            raise ValueError('Periodic transfer requires a durable destination')
        if self.queue_objects < self.workers:
            raise ValueError('queue_objects must cover workers')
        if self.spool_bytes < (self.queue_objects + 1)*self.max_object_bytes:
            raise ValueError('Spool must cover queue plus one sealing object')
        if self.reader_cache_bytes < self.max_object_bytes:
            raise ValueError('Reader cache must hold one maximum object')
        if self.backend == 's3':
            if not all((self.bucket, self.partition, self.region, self.owner, self.prefix, self.encryption)):
                raise ValueError('S3 requires bucket, partition, region, owner, prefix and encryption')
            if (not re.fullmatch(r'[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]', self.bucket)
                    or '..' in self.bucket or '.-' in self.bucket or '-.' in self.bucket
                    or re.fullmatch(r'\d+\.\d+\.\d+\.\d+', self.bucket)
                    or self.bucket.endswith(('--x-s3', '--ol-s3', '.mrap'))):
                raise ValueError('Expected a general-purpose S3 bucket name, not a URI/ARN')
            if not re.fullmatch(r'\d{12}', self.owner):
                raise ValueError('Expected 12-digit AWS bucket-owner account')
            if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)+-\d+', self.region):
                raise ValueError('Invalid AWS region')
            partition = 'aws-cn' if self.region.startswith('cn-') else 'aws-us-gov' if self.region.startswith('us-gov-') else 'aws'
            if partition != self.partition:
                raise ValueError('AWS partition and region disagree')
            safe_relative(self.prefix)
            if (self.encryption == 'aws:kms') != bool(self.kms_key_id):
                raise ValueError('Specify a KMS key exactly when using aws:kms')
        return self

    @property
    def bucket_arn(self):
        return f'arn:{self.partition}:s3:::{self.bucket}' if self.backend == 's3' else None

    def resolved(self):
        return {**self.model_dump(), 'bucket_arn': self.bucket_arn,
                'object_arn': f'{self.bucket_arn}/{self.prefix}/*' if self.bucket_arn else None}


def safe_relative(value):
    p = PurePosixPath(value)
    if (not value or p.is_absolute() or '..' in p.parts or p.as_posix() != value
            or value == '.' or any(c in value for c in '\\:*?\x00\n\r')):
        raise ValueError('Expected a normalized relative object/path locator')
    return value


def contained(root, name):
    safe_relative(name)
    root = Path(root).resolve(); path = (root/name).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Escaping storage path')
    return path


def policy_from_env(environ=None):
    env = os.environ if environ is None else environ
    fields = {'backend': 'Y1_STORAGE_BACKEND'}
    integers = ('chunk_tokens', 'max_object_bytes', 'spool_bytes', 'reserve_bytes',
                'reader_cache_bytes', 'workers', 'queue_objects', 'attempts',
                'timeout_seconds', 'remote_budget_bytes')
    for name in integers + ('retry_seconds',):
        fields[name] = 'Y1_STORAGE_' + name.upper()
    value = {}
    for name, variable in fields.items():
        if not env.get(variable):
            raise ValueError('Required storage environment argument: '+variable)
        value[name] = int(env[variable]) if name in integers else float(env[variable]) if name == 'retry_seconds' else env[variable]
    if env.get('Y1_STORAGE_REPRESENTATION'):
        value['representation'] = env['Y1_STORAGE_REPRESENTATION']
    if value['backend'] == 's3':
        for name in ('bucket', 'partition', 'region', 'owner', 'prefix', 'encryption', 'kms_key_id'):
            value[name] = env.get('Y1_S3_' + name.upper())
    if value['backend'] == 'filesystem':
        value['filesystem_root'] = env.get('Y1_STORAGE_FILESYSTEM_ROOT')
        value['prefix'] = env.get('Y1_STORAGE_PREFIX')
    if env.get('Y1_STORAGE_TRANSFER_INTERVAL_SECONDS'):
        value['transfer_interval_seconds'] = float(env['Y1_STORAGE_TRANSFER_INTERVAL_SECONDS'])
    return StoragePolicy.model_validate(value)


def destination(policy):
    if policy.backend == 'filesystem':
        from econ_interp.shared.storage_filesystem import Filesystem
        return Filesystem(policy)
    if policy.backend == 's3': return S3(policy)
    raise ValueError('Local storage has no transfer destination')


def destination_uri(policy, key):
    return (str(contained(policy.filesystem_root, key)) if policy.backend == 'filesystem'
            else f's3://{policy.bucket}/{key}')


class S3:
    """No shell, credentials, ACL changes or bucket provisioning."""
    def __init__(self, policy):
        self.policy = policy
        self.retries=0
        self.uploaded_bytes=0
        self.upload_seconds=0.0
        self.reused_objects=0

    def call(self, operation, *args):
        p = self.policy
        cmd = ['aws', '--region', p.region, '--no-cli-pager', '--output', 'json',
               '--cli-connect-timeout', str(p.timeout_seconds), '--cli-read-timeout', str(p.timeout_seconds),
               's3api', operation, '--bucket', p.bucket, '--expected-bucket-owner', p.owner, *map(str, args)]
        # Bound retries here; subprocess timeouts also bound credential-provider stalls.
        env = {**os.environ, 'AWS_MAX_ATTEMPTS': '1', 'AWS_PAGER': ''}
        for attempt in range(p.attempts):
            try:
                result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=p.timeout_seconds)
                if result.returncode == 0:
                    return json.loads(result.stdout or '{}')
                if any(code in result.stderr for code in ('(404)', '(NoSuchKey)', '(NotFound)')):
                    raise FileNotFoundError('S3 object is missing')
                if '(PreconditionFailed)' in result.stderr or '(412)' in result.stderr:
                    raise FileExistsError('Immutable S3 object already exists')
            except subprocess.TimeoutExpired:
                pass
            if attempt + 1 < p.attempts:
                self.retries += 1
                time.sleep(p.retry_seconds)
        # Provider stderr can include configuration/credential details; keep it out of journals.
        raise OSError(f'S3 {operation} failed after {p.attempts} attempts; check AWS identity, permissions and connectivity')

    def head(self, key, version=None):
        self.validate_key(key)
        return self.call('head-object', '--key', key, '--checksum-mode', 'ENABLED',
                         *(['--version-id', version] if version else []))

    def validate_key(self, key):
        safe_relative(key)
        if not key.startswith(self.policy.prefix + '/'):
            raise ValueError('Object outside configured S3 prefix')

    def verify(self, ref):
        ref = self.resolve_ref(ref)
        h = self.head(ref['key'], ref.get('version_id'))
        checksum = base64.b64encode(bytes.fromhex(ref['sha256'])).decode()
        if h.get('ContentLength') != ref['size_bytes'] or h.get('ChecksumSHA256') != checksum:
            raise ValueError('Remote length or service-validated SHA256 mismatch')
        if ref.get('version_id') and h.get('VersionId') != ref['version_id']:
            raise ValueError('Remote object version mismatch')
        return h

    def resolve_ref(self, ref):
        if not ref.get('receipt_key'): return ref
        key=ref['receipt_key']; self.validate_key(key)
        head=self.head(key)
        if head.get('ContentLength',self.policy.max_object_bytes+1)>self.policy.max_object_bytes:
            raise ValueError('Remote receipt exceeds the bounded-object policy')
        with __import__('tempfile').TemporaryDirectory() as directory:
            path=Path(directory)/'receipt.json'
            self.call('get-object','--key',key,'--checksum-mode','ENABLED',
                      *(['--version-id',head['VersionId']] if head.get('VersionId') else []),str(path))
            checksum=base64.b64encode(bytes.fromhex(file_hash(path))).decode()
            if path.stat().st_size!=head['ContentLength'] or checksum!=head.get('ChecksumSHA256'):
                raise ValueError('Remote receipt integrity mismatch')
            value=read_json(path)
        if any(value.get(k)!=ref[k] for k in ('key','sha256','size_bytes')):
            raise ValueError('Remote receipt refers to different bytes')
        return value

    def put(self, path, key):
        from econ_interp.shared.checkpoint import commit_guard
        commit_guard()
        self.validate_key(key)
        p = self.policy
        size = Path(path).stat().st_size
        if size > p.max_object_bytes:
            raise ValueError('Object exceeds bounded single-PUT policy; split it before upload')
        sha = file_hash(path)
        ref = {'schema_version': 1, 'key': key, 'sha256': sha, 'size_bytes': size}
        try:
            h = self.verify(ref)
            self.reused_objects += 1
        except FileNotFoundError:
            started=time.monotonic()
            try:
                self.call('put-object', '--key', key, '--body', str(path), '--if-none-match', '*',
                          '--checksum-algorithm', 'SHA256', '--checksum-sha256', base64.b64encode(bytes.fromhex(sha)).decode(),
                          '--server-side-encryption', p.encryption,
                          *(['--ssekms-key-id', p.kms_key_id] if p.kms_key_id else []))
                self.uploaded_bytes += size
                self.upload_seconds += time.monotonic()-started
            except FileExistsError:
                pass
            h = self.verify(ref)
        ref['version_id'] = h.get('VersionId')
        return ref

    def get(self, ref, path):
        ref = self.resolve_ref(ref)
        self.verify(ref)
        self.call('get-object', '--key', ref['key'], '--checksum-mode', 'ENABLED',
                  *(['--version-id', ref['version_id']] if ref.get('version_id') else []), str(path))
        if Path(path).stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
            Path(path).unlink(missing_ok=True)
            raise ValueError('Downloaded object checksum mismatch')

    def check_private(self):
        version=subprocess.run(['aws','--version'],capture_output=True,text=True,timeout=self.policy.timeout_seconds)
        if version.returncode or not (version.stdout+version.stderr).startswith('aws-cli/2.'):
            raise OSError('Install AWS CLI v2 with conditional PUT and SHA256 checksum support')
        config = self.call('get-public-access-block')['PublicAccessBlockConfiguration']
        if not all(config.get(k) is True for k in ('BlockPublicAcls', 'IgnorePublicAcls', 'BlockPublicPolicy', 'RestrictPublicBuckets')):
            raise ValueError('S3 bucket must retain all four Block Public Access settings')
        location = self.call('get-bucket-location').get('LocationConstraint') or 'us-east-1'
        if ('eu-west-1' if location == 'EU' else location) != self.policy.region:
            raise ValueError('Configured S3 region differs from bucket location')
        return {'aws_cli_version':(version.stdout+version.stderr).strip(),'bucket_arn':self.policy.bucket_arn,'private_access_verified':True}


def storage_budget(report, policy, *, metadata_bytes, temporary_bytes):
    """Credit zero unmeasured dedup/recipe savings; retain the raw remote bound."""
    from econ_interp.shared.checkpoint import capacity_allowance
    report = capacity_allowance(report)
    if policy is None:
        return report
    p = policy if isinstance(policy, StoragePolicy) else StoragePolicy.model_validate(policy)
    result = {**report, 'storage_policy': p.resolved(), 'raw_required_bytes': report['required_bytes'],
              'assumed_deduplication_savings_bytes': 0, 'remote_budget_bytes': p.remote_budget_bytes,
              'metadata_retained_bytes': metadata_bytes}
    if p.remote:
        if report['required_bytes'] > p.remote_budget_bytes:
            raise OSError('Raw fallback bound exceeds declared remote storage allowance')
        result['required_bytes'] = metadata_bytes + temporary_bytes + p.spool_bytes + p.reader_cache_bytes + p.reserve_bytes + report.get('checkpoint_pending_allowance_bytes',0)
        if p.backend == 'filesystem':
            target = destination(p)
            target.check_private()
            result['destination_available_bytes'] = shutil.disk_usage(p.filesystem_root).free
            if report['required_bytes'] > result['destination_available_bytes']:
                raise OSError('Filesystem destination cannot hold the raw capture bound')
    return result


@contextmanager
def single_writer(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Another storage supervisor owns this output') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class ObjectWriter:
    """One bounded archive queue. Durable pending manifests precede any eviction."""
    def __init__(self, root, policy, namespace, object_pool=None):
        self.root = Path(root)
        self.object_pool=Path(object_pool) if object_pool is not None and policy.backend=="local" else None
        self.policy = policy
        self.namespace = namespace
        self.remote = destination(policy) if policy.remote else None
        if policy.backend == 'filesystem' and self.root.resolve().is_relative_to(Path(policy.filesystem_root).resolve()):
            raise ValueError('Active archive and transfer state must remain outside the destination filesystem')
        self.pending = []
        self.objects = OrderedDict()
        self.recovered = False
        self.pool = None
        self.lock = threading.Lock()
        self.started=time.monotonic()
        self.stats = {'sealed_bytes': 0, 'verified_bytes': 0, 'committed_bytes': 0,
                      'pending_bytes': 0, 'spool_high_water_bytes': 0, 'objects_reused': 0}
        path = self.root/'storage.json'
        value = {'schema_version': 1, 'policy': policy.model_dump(), 'namespace': namespace}
        if path.exists() and {k:v for k,v in read_json(path).items() if k!='async_ledger'} != value:
            raise ValueError('Archive storage identity mismatch')
        write_json(path, value)
        (self.root/'shards').mkdir(exist_ok=True)
        (self.root/'journal').mkdir(exist_ok=True)

    def begin(self):
        if self.remote and not self.recovered:
            self.recovered = True
            for journal in sorted((self.root/'journal').glob('*.json')):
                if journal.name.endswith('.pending.json'): continue
                value=read_json(journal)
                if 'state' not in value or value.get('object') is None: continue
                if value['state'] != 'LOCAL_EVICTABLE':
                    self._commit(contained(self.root,value['file']),value['object'])
        if self.remote and self.pool is None:
            self.pool = ThreadPoolExecutor(max_workers=self.policy.workers)

    def room(self):
        while len(self.pending) >= self.policy.queue_objects:
            self.pending.pop(0).result()
        def usage():
            total=0
            for path in (self.root/'shards').iterdir():
                try: total += path.stat().st_size
                except FileNotFoundError: pass
            return total
        used = usage()
        if self.remote and used + self.policy.max_object_bytes > self.policy.spool_bytes:
            for f in self.pending: f.result()
            self.pending.clear()
            used = usage()
            if used + self.policy.max_object_bytes > self.policy.spool_bytes:
                raise OSError('Spool full of retained/pending payloads; resume journal before collecting')
        if shutil.disk_usage(self.root).free < self.policy.reserve_bytes + self.policy.max_object_bytes:
            raise OSError('Reserved disk headroom exhausted; collection stopped before sealing')

    def tensor(self, tensor, name='activation'):
        """Canonical shape/dtype-aware safetensors bytes are the object identity."""
        from safetensors.torch import save_file
        self.room()
        tmp = self.root/'shards/sealing.partial'
        write_json(self.root/'journal/local-partial.json',{'schema_version':1,'state':'LOCAL_PARTIAL','object':None,'file':'shards/sealing.partial'})
        save_file({name: tensor.contiguous()}, str(tmp))
        with tmp.open('rb') as f: os.fsync(f.fileno())
        size = tmp.stat().st_size
        if size > self.policy.max_object_bytes:
            tmp.unlink()
            raise ValueError('Tensor chunk exceeds max_object_bytes')
        sha = file_hash(tmp)
        cache_key = (self.namespace, sha)
        if cache_key in self.objects:
            tmp.unlink()
            self.stats['objects_reused'] += 1
            self.objects.move_to_end(cache_key)
            return self.objects[cache_key]
        path = self.root/'shards'/(self.namespace+'-'+sha+'.safetensors')
        return self._seal(path, tmp, sha, size, cache_key)

    @locked_path
    def _seal(self, path, tmp, sha, size, cache_key):
        if path.exists():
            if file_hash(path) != sha: raise ValueError('Corrupt existing content object')
            tmp.unlink()
        else:
            if self.object_pool is not None:
                self.object_pool.mkdir(parents=True,exist_ok=True)
                pooled=self.object_pool/path.name
                if pooled.exists():
                    if file_hash(pooled)!=sha: raise ValueError('Corrupt shared local object')
                    tmp.unlink()
                else: os.replace(tmp,pooled)
                os.link(pooled,path)
            else: os.replace(tmp, path)
        from econ_interp.shared.io import sync_directory
        sync_directory(self.root/'shards')
        ref = {'file': 'shards/'+path.name, 'sha256': sha, 'size_bytes': size}
        self.objects[cache_key] = ref
        while len(self.objects)>self.policy.queue_objects+1:
            self.objects.popitem(last=False)
        self.stats['sealed_bytes'] += size
        self.stats['spool_high_water_bytes'] = max(self.stats['spool_high_water_bytes'], (len(self.pending)+1)*self.policy.max_object_bytes)
        if self.remote:
            self.begin()
            remote = {'schema_version': 1, 'key': f'{self.policy.prefix}/objects/{self.namespace}/{sha}',
                      'sha256': sha, 'size_bytes': size}
            ref['object'] = remote
            # A separate logical reference is updated only after its task completes.
            self.pending.append(self.pool.submit(self._commit, path, remote))
        try:
            self._sealed(ref)
        except BaseException:
            self.objects.pop(cache_key, None)
            raise
        return ref

    def _sealed(self, ref):
        pass

    @locked_path
    def _commit(self, path, ref):
        namespace=ref['key'].split('/')[-2]
        journal = self.root/'journal'/(digest(ref['key'])+'.json')
        old = read_json(journal) if journal.exists() else None
        if old and old['state'] == 'LOCAL_EVICTABLE':
            self.remote.verify(old['object']); ref.update(old['object'])
            path.unlink(missing_ok=True)
            self.stats['objects_reused'] += 1
            return
        def state(name):
            write_json(journal, {'schema_version': 1, 'state': name, 'object': ref,
                                'file': 'shards/'+path.name})
        state('LOCAL_SEALED'); state('UPLOADING')
        with self.lock: self.stats['pending_bytes'] += ref['size_bytes']
        ref.update(self.remote.put(path, ref['key']))
        state('REMOTE_VERIFIED')
        # Immutable per-object pending manifest is the durable dependency
        # root until the full trajectory index is committed.
        pending = self.root/'journal'/(digest(ref['key'])+'.pending.json')
        write_json(pending, {'schema_version': 1, 'namespace': namespace, 'object': ref})
        self.remote.put(pending, f'{self.policy.prefix}/pending/{namespace}/{ref["sha256"]}.json')
        state('MANIFEST_COMMITTED'); state('LOCAL_EVICTABLE')
        path.unlink(missing_ok=True)
        with self.lock:
            self.stats['pending_bytes'] -= ref['size_bytes']
            self.stats['verified_bytes'] += ref['size_bytes']
            self.stats['committed_bytes'] += ref['size_bytes']
            self.stats['upload_attempt_retries'] = getattr(self.remote,'retries',0)
            self.stats['uploaded_bytes'] = getattr(self.remote,'uploaded_bytes',0)
            self.stats['upload_bytes_per_second'] = self.stats['uploaded_bytes']/max(getattr(self.remote,'upload_seconds',0.0),1e-9)
            elapsed=max(time.monotonic()-self.started,1e-9)
            self.stats['verified_bytes_per_second']=self.stats['verified_bytes']/elapsed
            write_json(self.root/'storage-progress.json', self.stats)

    def drain(self):
        try:
            for future in self.pending: future.result()
        finally:
            if self.pool: self.pool.shutdown(wait=True)
            self.pool = None
            self.pending.clear()

    def flush_local(self):
        """Legacy writers finish synchronously; async writers override this."""
        self.drain()

    def publish(self, path, kind):
        self.drain()
        if self.remote:
            sha=file_hash(path); key=f'{self.policy.prefix}/{kind}/{self.namespace}/{sha}.json'
            if Path(path).stat().st_size<=self.policy.max_object_bytes:
                return self.remote.put(path,key)
            parts=[]
            from econ_interp.shared.io import atomic_bytes
            with Path(path).open('rb') as source:
                while payload:=source.read(self.policy.max_object_bytes):
                    self.room()
                    tmp=self.root/'shards/manifest.partial'; atomic_bytes(tmp,payload)
                    try:
                        parts.append(self.remote.put(tmp,f'{self.policy.prefix}/manifest-parts/{self.namespace}/{file_hash(tmp)}'))
                    finally: tmp.unlink(missing_ok=True)
            marker=self.root/'journal'/(sha+'.manifest.json')
            write_json(marker,{'schema_version':1,'kind':'byte_chunks','sha256':sha,
                               'size_bytes':Path(path).stat().st_size,'parts':parts})
            return self.remote.put(marker,key)


def object_policy(root):
    value = read_json(Path(root)/'storage.json')
    if value.get('schema_version') != 1:
        raise ValueError('Unsupported storage schema')
    return StoragePolicy.model_validate(value['policy'])


def verify_object(root, ref):
    path = contained(root, ref['file'])
    if 'object' in ref:
        remote = ref['object']
        if remote.get('schema_version') != 1 or remote['sha256'] != ref['sha256'] or remote['size_bytes'] != ref['size_bytes']:
            raise ValueError('Invalid remote object reference')
        policy=object_policy(root)
        if not policy.remote: raise ValueError('Remote reference with local-only policy')
        if not path.is_file():
            from econ_interp.shared.storage_async import cached_verification
            if not cached_verification(root,remote):
                if read_json(Path(root)/'storage.json').get('async_ledger'):
                    from econ_interp.shared.storage_async import transport
                    transport(policy).verify(remote)
                else:destination(policy).verify(remote)
    elif not path.is_file():
        raise ValueError('Missing local object')
    try:
        if path.is_file() and (file_hash(path) != ref['sha256'] or ('size_bytes' in ref and path.stat().st_size != ref['size_bytes'])):
            raise ValueError('Corrupt local object')
    except FileNotFoundError:
        from econ_interp.shared.storage_async import cached_verification
        if 'object' not in ref or not cached_verification(root,ref['object']):raise


@contextmanager
def materialized_object(root, ref, *, on_download=None):
    """A bounded, verified one-object cache; never changes the logical index."""
    path = contained(root, ref['file'])
    with object_lock(path):
        verify_object(root, ref)
        if path.is_file():
            yield path
            return
    policy = object_policy(root)
    if ref['size_bytes'] > policy.reader_cache_bytes:
        raise OSError('Object exceeds reader cache budget')
    cache = Path(root)/'reader-cache'; cache.mkdir(exist_ok=True)
    with single_writer(cache/'reader.lock'):
        path = cache/'object.safetensors'
        path.unlink(missing_ok=True)
        if shutil.disk_usage(cache).free < ref['size_bytes'] + policy.reserve_bytes:
            raise OSError('Insufficient reserved space for remote read')
        try:
            if read_json(Path(root)/'storage.json').get('async_ledger'):
                from econ_interp.shared.storage_async import transport
                transport(policy).get(ref['object'],path)
            else:destination(policy).get(ref['object'], path)
            if on_download is not None:
                on_download(ref['size_bytes'])
            yield path
        finally:
            path.unlink(missing_ok=True)


def chunk_count(tensor_shape, token_axis, shard_bytes, dtype_bytes, policy):
    """Upper bound for actual token-window objects, including partial windows."""
    import math
    if policy is None:
        return math.ceil(math.prod(tensor_shape)*dtype_bytes/shard_bytes)
    if policy.representation == 'intact_tensor_v1':
        from econ_interp.shared.intact import check_shape
        check_shape(tensor_shape, dtype_bytes, policy)
        return 1
    length=tensor_shape[token_axis]
    row=math.prod(tensor_shape)//length
    limit=min(shard_bytes,policy.max_object_bytes-4096)//dtype_bytes
    if limit<1: raise ValueError('Object cannot contain one value')
    rows=max(1,min(policy.chunk_tokens,limit//row))
    full,last=divmod(length,rows)
    return full*math.ceil(rows*row/limit)+(math.ceil(last*row/limit) if last else 0)


def reserve_remote(output, report, policy):
    """Cumulative raw-fallback reservation across models/phases, persisted locally.

    This is an operator allowance, not a claim to have queried an AWS quota.
    Actual S3 retained bytes and billing still require deployment acceptance.
    """
    if policy is None or not policy.remote: return
    output=Path(output).resolve()
    owner=next((p for p in [output,*output.parents] if (p/'_supervisor.lock').exists()),None)
    if owner is None:
        # Preflight must leave the future run directory empty/unbound. Direct
        # collectors share a reservation ledger beside their sibling run roots.
        owner = output.parent
        path = owner/'.storage-reservations'/(digest(policy.model_dump())+'.json')
    else: path=owner/'remote-reservations.json'
    with single_writer(path.with_suffix('.lock')):
        old=read_json(path) if path.exists() else {'policy_sha256':digest(policy.model_dump()),'jobs':{}}
        if old['policy_sha256']!=digest(policy.model_dump()): raise ValueError('Reservation policy changed')
        jobs={**old['jobs'],str(output.relative_to(owner)):report['raw_required_bytes']}
        required=sum(jobs.values())
        if required>policy.remote_budget_bytes:
            raise OSError('Cumulative raw-fallback storage reservations exceed remote allowance')
        write_json(path,{'policy_sha256':old['policy_sha256'],'jobs':jobs,'reserved_bytes':required})

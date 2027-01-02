"""Bind a reference-solver analyzer to an immutable legacy D76 capture."""
from contextlib import closing
from base64 import b64decode
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import shutil
import sqlite3
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, canonical, digest, file_hash, read_json, sync_directory, write_json
from econ_interp.shared.reports.review import _publish
from econ_interp.shared.storage_async import UploadLedger
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.stage1 import packed_archive, packed_probe
from econ_mechanistic.stage1.archive_probe import BaselineFits


def verify_capture(directory, ledger_path, policy, capture):
    """Resolve original, versioned upload references without opening a writable ledger."""
    if capture.get('batches') or capture.get('status') != 'CAPTURE_VERIFIED':
        raise Blocked('Resume reader requires a verified legacy packed capture')
    objects = {}
    database = f'{ledger_path.as_uri()}?mode=ro'
    with closing(sqlite3.connect(database, uri=True)) as db:
        for ref in capture['objects']:
            name = Path(ref['key']).name
            if name in objects or ref['key'] != f"{policy.prefix}/objects/{name}":
                raise Blocked('Capture object inventory contains duplicate or out-of-scope keys')
            row = db.execute('SELECT path, policy, state, ref FROM uploads WHERE id = ?',
                             (UploadLedger.object_id(policy, ref),)).fetchone()
            if (row is None or row[0] != str(directory/name) or json.loads(row[1]) != policy.model_dump()
                    or row[2] != 'LOCAL_EVICTABLE'):
                raise Blocked(f'Missing verified original ledger entry for {name}')
            final = json.loads(row[3])
            receipt = read_json(safe_path(directory, digest(ref['key'])+'.receipt.json'))
            if (any(final.get(key) != value for key, value in ref.items())
                    or receipt != {key: value for key, value in final.items() if key != 'receipt_key'}):
                raise Blocked(f'Changed original object receipt for {name}')
            objects[name] = final
    indexes = []
    for name, ref in objects.items():
        if not name.endswith('.index.json'):
            continue
        path = safe_path(directory, name)
        if path.stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
            raise Blocked(f'Changed packed index {name}')
        index = read_json(path)
        packed_archive.verify_index(index, expected_run=capture['run_sha256'])
        payload = index['payload']
        stored = objects.get(payload['file'], {})
        if any(stored.get(key) != payload[key] for key in ('sha256', 'size_bytes')):
            raise Blocked(f'Packed payload differs from its receipt for {name}')
        moments = index['moments']
        sidecar = safe_path(directory, moments['file'])
        if sidecar.stat().st_size != moments['size_bytes'] or file_hash(sidecar) != moments['sha256']:
            raise Blocked(f'Changed packed moments for {name}')
        indexes.append(index)
    prompts = [prompt['id'] for index in indexes for prompt in index['prompts']]
    if (not indexes or len(prompts) != capture['records'] or len(set(prompts)) != len(prompts)
            or len({index['payload']['file'] for index in indexes}) != len(indexes)):
        raise Blocked('Packed capture inventory is empty, incomplete, or duplicated')
    return {**capture, 'objects': list(objects.values())}, indexes


def solver_runtime():
    import scipy.linalg
    # Initialize NumPy and SciPy's BLAS libraries before recording their thread settings.
    scipy.linalg.blas.ddot(np.ones(1), np.ones(1))
    return {'packages': {name: version(name) for name in ('numpy', 'scipy', 'scikit-learn', 'torch')},
            'thread_environment': {name: os.environ.get(name) for name in
                                   ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
            'blas': sorted([{key: entry.get(key) for key in
                            ('prefix', 'version', 'internal_api', 'num_threads', 'architecture')}
                           for entry in threadpool_info() if entry['user_api'] == 'blas'],
                          key=canonical)}


def _record_id(store, site):
    return f'exploratory-site-{digest([store.identity, site])}'


class SiteBackup:
    """Publish immutable site results synchronously to the separate analysis prefix."""

    def __init__(self, transport, policy, run_id):
        self.transport, self.policy = transport, policy
        self.prefix = f'{policy.prefix}/site-results-v1/{run_id}'

    def publish(self, name, value):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'result.json'
            write_json(path, value)
            return self.transport.put(path, f'{self.prefix}/{name}.json')

    def restore(self, name):
        key = f'{self.prefix}/{name}.json'
        try:
            header = self.transport.head(key)
        except FileNotFoundError:
            return None
        size = header['ContentLength']
        checksum = b64decode(header['ChecksumSHA256'], validate=True)
        if len(checksum) != 32 or not 0 < size <= self.policy.max_object_bytes:
            raise Blocked(f'Invalid archived Step 6 result metadata for {name}')
        ref = {'key': key, 'size_bytes': size, 'sha256': checksum.hex(),
               'version_id': header.get('VersionId')}
        with TemporaryDirectory() as temporary:
            path = Path(temporary)/'result.json'
            self.transport.get(ref, path)
            return read_json(path)


def _rss_bytes():
    from sys import platform
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if platform == 'darwin' else 1024)


def _save_array(path, matrix):
    with NamedTemporaryFile(dir=path.parent, prefix='.partial-feature-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, matrix, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)
    return {'file': path.name, 'sha256': file_hash(path)}


def _load_features(store, item):
    refs = store.get(_record_id(store, item['site']))
    if refs is None:
        return None
    matrices = []
    for ref in refs:
        path = safe_path(store.root, ref['file'])
        if file_hash(path) != ref['sha256']:
            raise Blocked('Retained probe matrix changed')
        matrices.append(np.load(path, mmap_mode='c', allow_pickle=False))
    left, right, baseline_left, baseline_right, geometry = matrices
    return {'site': item['site'], 'features': (left, right), 'baseline': (baseline_left, baseline_right),
            'geometry': geometry, 'geometry_rows': item['geometry_rows']}


def replay(directory, capture, output, bundle, sites, remote, *, feature_store, width, policy):
    start = perf_counter()
    # The per-model action lock excludes other readers of these temporary files.
    for partial in output.glob('.read-*'):
        if partial.is_dir() and not partial.is_symlink():
            shutil.rmtree(partial)
    train, validation = bundle['train'], bundle['validation']
    plan = packed_probe.plan_feature_reads(train, validation, sites)
    cached = {}
    if feature_store is not None:
        for partial in feature_store.root.glob('.partial-feature-*'):
            partial.unlink()
        for item in plan:
            saved = _load_features(feature_store, item)
            if saved is not None:
                cached[digest(item['site'])] = saved
    pending = [item for item in plan if digest(item['site']) not in cached]
    transfers = {'objects': 0, 'bytes': 0}
    if pending:
        largest_pack = capture['estimate']['maximum_pack_bytes']
        retained_bytes = 0
        if feature_store is not None:
            retained_bytes = sum((sum(map(len, item['features'] + item['baseline']))
                                  + len(item['geometry'])) * width * 4 + 5*4096 for item in pending)
        estimate = {'largest_replay_pack_bytes': largest_pack, 'retained_matrix_bytes': retained_bytes,
                    'reserve_bytes': policy.reserve_bytes}
        print('Step 6 replay disk estimate', canonical(estimate).decode(), flush=True)
        if shutil.disk_usage(output).free < sum(estimate.values()):
            raise Blocked('Insufficient disk for verified pack replay and selected feature retention')
        # The restored ledger and receipts already supply the original S3 version.
        pinned = {**capture, 'objects': [{key: value for key, value in ref.items() if key != 'receipt_key'}
                                         for ref in capture['objects']]}
        replayed, transfers = packed_probe.features(directory, pinned, train, validation,
                                                    [item['site'] for item in pending], remote, replay_dir=output)
        for item in replayed:
            if feature_store is not None:
                ident = _record_id(feature_store, item['site'])
                arrays = (*item['features'], *item['baseline'], item['geometry'])
                refs = [_save_array(feature_store.root/f'{ident}-{i}.npy', matrix)
                        for i, matrix in enumerate(arrays)]
                feature_store.put(ident, refs)
            cached[digest(item['site'])] = item
    performance = {**transfers, 'seconds': perf_counter()-start, 'peak_rss_bytes': _rss_bytes(),
                   'restored_feature_sites': len(plan)-len(pending)}
    print('Step 6 replay', canonical(performance).decode(), flush=True)
    return [cached[digest(site)] for site in sites], performance


def analyze(action, output, identity, capture, directory, bundle, gates, settings, sites, remote, *,
            width, policy, publish_span, backup_transport=None):
    store = RecordStore(output/'exploratory-site-results', identity)
    feature_store = (RecordStore(output/'exploratory-features', identity)
                     if identity['retain_features'] else None)
    path = output/'exploratory-cpu-acceptance.json'
    backup = SiteBackup(backup_transport, policy, store.identity) if backup_transport is not None else None
    seed = identity['seed']

    def evaluate(items, **options):
        return packed_probe.analyze(items, bundle['train'], bundle['validation'], bundle, gates, settings,
                                    seed=seed, **options)

    def read_sites(selected):
        return replay(directory, capture, output, bundle, selected, remote, feature_store=feature_store,
                      width=width, policy=policy)

    def acceptance():
        if backup:
            saved = backup.restore('cpu-acceptance')
            if saved is not None:
                _publish(path, canonical(saved)+b'\n')
        record = read_json(safe_path(output, path.name))
        if (record['sha256'] != digest(record['record'])
                or record['record']['identity_sha256'] != store.identity
                or record['record']['status'] != 'EXACT_MATCH'):
            raise Blocked('CPU acceptance belongs to another analyzer, environment or capture')
        return record

    if action == 'benchmark':
        if path.exists():
            sealed = acceptance()
            if backup:
                backup.publish('cpu-acceptance', sealed)
            return sealed
        if backup and (saved := backup.restore('cpu-acceptance')) is not None:
            _publish(path, canonical(saved)+b'\n')
            return acceptance()
        # With retention, keep the full development replay so the production run can use it.
        replayed, performance = read_sites(sites if feature_store else sites[:1])
        first = replayed[:1]
        start = perf_counter()
        reference = evaluate(first, publish_span=lambda *_: None)
        reference_seconds = perf_counter()-start
        start = perf_counter()
        cache = BaselineFits()
        candidate = evaluate(first, publish_span=lambda *_: None, baseline_fits=cache)
        candidate_seconds = perf_counter()-start
        if canonical(reference) != canonical(candidate):
            raise Blocked('CPU candidate differs from the reference report')
        record = {'status': 'EXACT_MATCH', 'analysis': 'exploratory', 'site': sites[0],
                  'identity_sha256': store.identity, 'diagnostics_sha256': digest(reference),
                  'replay': performance, 'reference_seconds': reference_seconds,
                  'candidate_seconds': candidate_seconds, 'peak_rss_bytes': _rss_bytes(),
                  'baseline_probe_calls': len(cache.results), 'baseline_cache_hits': cache.hits}
        sealed = {'sha256': digest(record), 'record': record}
        _publish(path, canonical(sealed)+b'\n')
        if backup:
            backup.publish('cpu-acceptance', sealed)
        return sealed

    accepted = acceptance()
    saved = {ident: store.get(ident) for ident in (_record_id(store, site) for site in sites)}
    for site in sites:
        ident = _record_id(store, site)
        item = saved[ident]
        restored = backup.restore(ident) if backup else None
        if restored is not None:
            if item is not None and item != restored:
                raise Blocked('Local and archived Step 6 results differ')
            item = restored
        if item is not None:
            if item.get('site') != site:
                raise Blocked('Checkpoint site differs from the original routed site')
            if backup and restored is None:
                backup.publish(ident, item)
            if restored is not None:
                store.put(ident, item)
            saved[ident] = item
    pending = [site for site in sites if saved[_record_id(store, site)] is None]
    cache = BaselineFits()

    def publish_progress():
        if backup:
            write_json(output/'step06-partial.json', {
                'analysis_sha256': store.identity,
                'finished': [site for site in sites if saved[_record_id(store, site)] is not None],
                'missing': [site for site in sites if saved[_record_id(store, site)] is None],
            })

    def checkpoint(result):
        ident = _record_id(store, result['site'])
        store.put(ident, result)
        if backup:
            backup.publish(ident, result)
        saved[ident] = result
        publish_progress()
        print('Step 6 site complete', canonical(result['site']).decode(), flush=True)

    publish_progress()
    replayed, performance = read_sites(pending)
    start = perf_counter()
    evaluate(replayed, publish_span=publish_span, baseline_fits=cache, checkpoint=checkpoint)
    fits_per_probe = (settings['outer_folds']+1) * (settings['inner_folds']*len(settings['alpha_grid'])+1)
    return {'sites': [saved[_record_id(store, site)] for site in sites], 'probe_downloads': {
                key: performance[key] for key in ('bytes', 'objects')},
            'cpu_acceptance_sha256': accepted['sha256'],
            'performance_this_invocation': {'replay': performance, 'analysis_seconds': perf_counter()-start,
                                            'peak_rss_bytes': _rss_bytes(), 'resumed_sites': len(sites)-len(pending),
                                            'baseline_probe_calls': len(cache.results),
                                            'baseline_cache_hits': cache.hits,
                                            'ridge_fits_avoided': cache.hits*fits_per_probe}}

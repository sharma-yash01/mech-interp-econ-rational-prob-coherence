"""Capture sealed D76 batches and enqueue them on the scoped upload ledger."""
from contextlib import contextmanager
from pathlib import Path
import time
from uuid import uuid4

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json
from econ_interp.shared.reports.review import _publish
from econ_interp.shared.storage import single_writer
from econ_interp.shared.storage_async import options
from econ_interp.shared.upload_watch import wait_for_capture
from econ_mechanistic.stage1.capture_stats import saved_positions
from econ_mechanistic.stage1.packed_archive import capture_pack, estimate, local_moments_bytes, plan_packs, verify_index, verify_payload


def enqueue(ledger, policy, path, *, evict=False, payload=None):
    """Only the sealed tensor payloads are evictable. Resume using their durable index."""
    fields = payload if payload is not None else {'size_bytes': path.stat().st_size, 'sha256': file_hash(path)}
    if fields['size_bytes'] > policy.max_object_bytes:
        raise Blocked('Step 6 object exceeds its single PUT allocation')
    key = f'{policy.prefix}/objects/{path.name}'
    ref = {'schema_version': policy.schema_version, 'key': key, 'size_bytes': fields['size_bytes'],
           'sha256': fields['sha256'], 'receipt_key': f'{policy.prefix}/receipts/objects/{digest(key)}.json'}
    ledger.enqueue(path, policy, ref, evict=evict)
    return ref


@contextmanager
def reserve(output, ledger, policy, size):
    if not 0 < size <= policy.spool_bytes:
        raise Blocked('Packed capture reservation exceeds the spool budget')
    slot = f'step6:{uuid4().hex}'
    try:
        while True:
            wait_for_capture(output, ledger)
            if ledger.reserve(slot, size, policy):
                break
            time.sleep(options()['poll_seconds'])
        yield
    finally:
        ledger.release(slot)


def select_rows(bundle, count):
    if count is None:
        return bundle['rows']
    train = count//2
    validation = count-train
    if train < 1 or len(bundle['train']) < train or len(bundle['validation']) < validation:
        raise Blocked('Step 6 smoke check needs enough rows from both development splits')
    return [*bundle['train'][:train], *bundle['validation'][:validation]]


def run_capture(output, rows, shape, kernel, ledger, policy, settings, identity, *, attention, make_context,
                forbidden=(), feature_requests=None, remote=None):
    """The context and estimate precede all forwards. Each index seals one resumable pack."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    configs = {**identity, 'settings': settings, 'attention': attention, 'rows_sha256': digest(rows),
               'object_prefix': policy.prefix, 'remote_policy_sha256': digest(policy.model_dump())}
    run_sha = digest(configs)
    with single_writer(output/'capture.lock'):
        _publish(output/'exploratory-capture-config.json', canonical(configs)+b'\n')
        plans = plan_packs(rows, shape, target_bytes=settings['target_bytes'], scope=settings['scope'],
                           attention=attention)
        details = {**estimate(plans), 'spool_bytes': policy.spool_bytes, 'disk_reserve_bytes': policy.reserve_bytes,
                   'run_sha256': run_sha}
        if details['maximum_pack_bytes'] > policy.max_object_bytes:
            raise Blocked('Planned packed tensors exceed the maximum single PUT size')
        if details['packed_tensor_bytes'] > policy.remote_budget_bytes:
            raise Blocked('Planned packed tensors exceed the remote allocation')
        _publish(output/'exploratory-packing-estimate.json', canonical(details)+b'\n')
        print('Step 6 packed archive estimate', canonical(details).decode(), flush=True)
        positions = [saved_positions(row, settings['scope'])[0] for row in rows]
        path = output/'exploratory-context.tar'
        make_context(path, configs, details, positions)
        checksummed = [enqueue(ledger, policy, p) for p in (path, path.with_suffix('.tar.sha256'))]
        if not any(output.glob('exploratory-*.index.json')):
            ledger.wait(scope=output)
        if settings.get('archive_batches'):
            from econ_mechanistic.stage1.archive_batches import run_batches

            if remote is None:
                raise Blocked('Batched capture needs a verified archive transport')

            def capture_batch(batch):
                return capture_pack(output, batch, shape, kernel, scope=settings['scope'],
                                    attention=attention, run_sha256=run_sha, forbidden=forbidden,
                                    before_prompt=lambda: wait_for_capture(output, ledger))

            batches = run_batches(output, plans, shape, ledger, policy, run_sha, checksummed,
                                  capture=capture_batch, requests=feature_requests or {}, remote=remote,
                                  reserve=reserve, enqueue=enqueue)
            summary = {'analysis': 'exploratory', 'status': 'CAPTURE_VERIFIED', 'run_sha256': run_sha,
                       'records': len(rows), 'estimate': details, 'objects': checksummed, 'batches': batches}
            _publish(output/'exploratory-capture-complete.json', canonical(summary)+b'\n')
            return summary
        for batch in plans:
            index_path = output/(batch.name+'.index.json')
            if index_path.exists():
                value = read_json(index_path)
                verify_index(value, expected_run=run_sha)
                if [row['id'] for row in value['prompts']] != [row['id'] for row in batch.rows]:
                    raise Blocked('Resumed batch prompt membership changed')
                if value['payload']['size_bytes'] != batch.size_bytes:
                    raise Blocked('Resumed pack size differs from the pre-capture estimate')
            else:
                with reserve(output, ledger, policy, batch.size_bytes+local_moments_bytes(batch)):
                    value = capture_pack(output, batch, shape, kernel, scope=settings['scope'],
                                         attention=attention, run_sha256=run_sha, forbidden=forbidden,
                                         before_prompt=lambda: wait_for_capture(output, ledger))
                    ref = enqueue(ledger, policy, output/value['payload']['file'], evict=True, payload=value['payload'])
                checksummed.append(ref)
                checksummed.append(enqueue(ledger, policy, index_path))
                continue
            checksummed.append(enqueue(ledger, policy, output/value['payload']['file'], evict=True,
                                       payload=value['payload']))
            checksummed.append(enqueue(ledger, policy, index_path))
        ledger.wait(scope=output)
        summary = {'analysis': 'exploratory', 'status': 'CAPTURE_VERIFIED', 'run_sha256': run_sha,
                   'records': len(rows), 'estimate': details, 'objects': checksummed}
        _publish(output/'exploratory-capture-complete.json', canonical(summary)+b'\n')
        return summary


@contextmanager
def restore(output, ref, index, remote, *, verified=None, replay_dir=None):
    """Read one verified pack at a time; retain no downloaded model data on disk."""
    path = output/index['payload']['file']
    if path.is_file():
        verify_payload(path, index)
        yield path
        return
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=replay_dir or output, prefix='.read-') as cache:
        path = Path(cache)/path.name
        remote.get(ref, path)
        verify_payload(path, index)
        if verified is not None:
            verified(ref['size_bytes'])
        yield path

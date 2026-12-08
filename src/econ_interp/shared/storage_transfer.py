"""Offline, CPU-safe completion of the existing durable upload queue.

Ledger paths/policies are authoritative; this is not an arbitrary directory sync.
No experiment state or metadata is deleted and no host lifecycle is managed.
"""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
import time
import traceback

from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.storage import StoragePolicy, contained, single_writer
from econ_interp.shared.storage_async import UploadLedger, UploadService, options, transport
from econ_interp.shared.storage_lifetime import collection_access, object_lock


def rows_for(ledger, root, scope):
    with ledger.db() as db:
        rows = [dict(r) for r in db.execute('SELECT * FROM uploads ORDER BY created,id')]
    selected = []
    for row in rows:
        path = Path(row['path'])
        if not path.is_absolute() or not path.resolve().is_relative_to(root):
            raise ValueError('Ledger paths must remain under the original mounted root; relocation requires validated recovery')
        if not path.resolve().is_relative_to(scope):
            continue
        policy = StoragePolicy.model_validate(json.loads(row['policy']))
        if policy.backend != 's3':
            raise ValueError('Selected scope contains a non-S3 upload policy')
        ref = json.loads(row['ref'])
        # Never trust a modified ledger to turn arbitrary metadata into evictable payloads.
        if row['evict'] and not (path.parent.name == 'shards' and path.suffix == '.safetensors'
                and ref['key'].startswith(policy.prefix+'/objects/')):
            raise ValueError('Eviction is restricted to declared activation payload shards')
        selected.append(row)
    return selected


def summary(ledger, root, scope):
    rows = rows_for(ledger, root, scope)
    value = ledger.status(scope)
    value.update(objects=len(rows), failed_objects=sum(r['state']=='FAILED' for r in rows),
                 verified_objects=sum(r['state']=='LOCAL_EVICTABLE' for r in rows),
                 reclaimable_local_bytes=sum(json.loads(r['ref'])['size_bytes'] for r in rows
                     if r['evict'] and r['state']=='LOCAL_EVICTABLE' and Path(r['path']).is_file()))
    if not rows:
        value['status'] = 'NO_MATCHING_OBJECTS'
    return value


def verify_rows(rows, service):
    """Read back payloads and their published receipts, without local eviction."""
    for row in rows:
        policy = StoragePolicy.model_validate(json.loads(row['policy']))
        ref = json.loads(row['ref']); path = Path(row['path'])
        if row['state'] != 'LOCAL_EVICTABLE':
            raise ValueError('Object has no committed upload receipt: '+row['id'])
        with object_lock(path):
            saved = read_json(path.parent/(digest(ref['key'])+'.receipt.json'))
            expected = {k:v for k,v in ref.items() if k!='receipt_key'}
            if saved != expected:
                raise ValueError('Local receipt does not match ledger')
            remote = service.client(policy)
            with tempfile.TemporaryDirectory(prefix='y1-transfer-verify-') as d:
                target = Path(d)/'object'
                remote.get(expected, target)
                if target.stat().st_size != ref['size_bytes'] or file_hash(target) != ref['sha256']:
                    raise ValueError('Destination readback checksum mismatch')
                receipt = path.parent/(digest(ref['key'])+'.receipt.json')
                remote.get({'schema_version':policy.schema_version, 'key':ref['receipt_key'],
                            'sha256':file_hash(receipt), 'size_bytes':receipt.stat().st_size}, target)
                if read_json(target) != expected:
                    raise ValueError('Destination receipt mismatch')


def transfer(root, action, *, scope, timeout=None, factory=transport):
    if action not in {'status', 'drain', 'verify'}:
        raise ValueError('Unknown transfer action')
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('Transfer timeout must be finite and positive')
    root = Path(root).resolve(); scope = contained(root, str(scope))
    ledger_path = root/options()['ledger_path']
    if not ledger_path.is_file():
        raise FileNotFoundError('No existing upload ledger at '+str(ledger_path))
    with ExitStack() as stack:
        # These locks reject current collectors and periodic/fleet upload services.
        stack.enter_context(collection_access(root, exclusive=True))
        stack.enter_context(single_writer(ledger_path.with_suffix('.service.lock')))
        ledger = UploadLedger(ledger_path)
        rows = rows_for(ledger, root, scope)
        value = summary(ledger, root, scope)
        result = {'action':action, 'scope':str(scope.relative_to(root)), **value,
                  'experiment_completion':'UNCONFIRMED', 'host_loss_recovery':'UNCONFIRMED'}
        if action == 'status':
            return result
        if not rows:
            raise ValueError('No queued objects match the requested scope')
        service = UploadService(ledger, factory, scope=scope)
        if action == 'drain':
            ledger.expedite(scope)
            deadline = time.monotonic()+(options()['wait_timeout_seconds'] if timeout is None else timeout)
            while True:
                state = summary(ledger, root, scope)
                if state['status'] == 'FAILED':
                    raise OSError('Terminal upload failures retained; inspect ledger before recovery')
                if state['status'] == 'REMOTE_VERIFIED':
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError('Transfer deadline reached; pending data retained')
                worked = service.step('upload')
                worked = service.step('verify') or worked
                if not worked:
                    time.sleep(options()['poll_seconds'])
        verify_rows(rows_for(ledger, root, scope), service)
        # A crash after durable completion but before eviction can leave duplicates.
        # Re-enter the established verify/receipt/eviction path, never unlink here.
        if action == 'drain':
            for row in rows_for(ledger, root, scope):
                if row['evict'] and Path(row['path']).exists():
                    with object_lock(row['path']):
                        service._step('verify', row)
                        with ledger.db() as db:
                            error = db.execute('SELECT error FROM uploads WHERE id=?', (row['id'],)).fetchone()['error']
                        if error:
                            raise OSError('Local cleanup failed; source retained: '+error)
            if summary(ledger, root, scope)['status'] == 'FAILED':
                raise OSError('Local cleanup failed; inspect retained sources')
        result.update(summary(ledger, root, scope))
        result['destination_readback'] = 'VERIFIED'
        complete = scope/'complete.json'
        if action == 'drain' and complete.is_file() and (scope/'resolved_config.json').is_file():
            from econ_interp.shared.config import RunConfig
            from econ_interp.shared.storage_handoff import sync_job
            run = RunConfig.model_validate(read_json(scope/'resolved_config.json'))
            if contained(root, run.output_path) != scope:
                raise ValueError('Completed configuration does not match transfer scope')
            result['handoff'] = sync_job(root, run)
            result['experiment_completion'] = 'COMPLETED_JOB_HANDOFF_VERIFIED'
        return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['status','drain','verify'])
    parser.add_argument('--root', type=Path, required=True, help='Original package root on retained EBS')
    parser.add_argument('--scope', required=True, help='Job/output directory relative to root')
    parser.add_argument('--timeout', type=float, help='Drain deadline in seconds; bounded requests may finish after it')
    parser.add_argument('--report', type=Path, help='Optional JSON report; written on success or failure')
    args = parser.parse_args(argv)
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('--timeout must be finite and positive')
    if args.report:
        report = args.report.resolve()
        reports = args.root.resolve()/'reports/transfers'
        if not report.is_relative_to(reports) or report.exists():
            parser.error('--report must be a new file under ROOT/reports/transfers')
    try:
        result = transfer(args.root, args.action, scope=args.scope, timeout=args.timeout)
        code = 1 if result['status'] == 'FAILED' else 0
    except Exception as exc:
        result = {'action':args.action, 'status':'FAILED', 'error':str(exc), 'traceback':traceback.format_exc(),
                  'experiment_completion':'UNCONFIRMED', 'host_loss_recovery':'UNCONFIRMED'}
        code = 1
    if args.report:
        # Reports cannot overwrite archived inputs, ledgers or experiment metadata.
        write_json(report, result)
    print(json.dumps(result, sort_keys=True))
    return code

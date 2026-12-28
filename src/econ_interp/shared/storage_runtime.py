"""Single-process collection owns a periodic transfer service, never a fleet.

The queue is local and durable. Timers postpone sealed objects; pressure and final
drain expedite them. Transfers do not constitute a resumable host-loss checkpoint.
"""
from contextlib import contextmanager
from pathlib import Path
import threading
import time

from econ_interp.shared.io import write_json
from econ_interp.shared.storage import contained, single_writer

_local = threading.local()


def periodic_active():
    return getattr(_local, 'active', False)


def serve_uploads(root):
    """Own the host ledger until the operator stops the shared uploader."""
    import signal
    from econ_interp.shared.storage_async import UploadLedger, UploadService, options

    ledger = UploadLedger(Path(root)/options()['ledger_path'])
    stop = threading.Event()
    def end(_signum, _frame):
        stop.set()

    with single_writer(ledger.path.with_suffix('.service.lock')):
        old = {sig: signal.signal(sig, end) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            print('Step 6 uploader active', flush=True)
            UploadService(ledger).run(stop)
        finally:
            for sig, handler in old.items():
                signal.signal(sig, handler)


def require_upload_service(root):
    from econ_interp.shared.guards import Blocked
    from econ_interp.shared.storage_async import UploadLedger, options

    ledger = UploadLedger(Path(root)/options()['ledger_path'])
    try:
        with single_writer(ledger.path.with_suffix('.service.lock')):
            pass
    except ValueError:
        return ledger
    raise Blocked('Start the shared Step 6 uploader before capturing activations')


@contextmanager
def transfers(root, run):
    from econ_interp.shared.storage_async import UploadLedger, UploadService, options, transport
    root = Path(root).resolve()
    if run.storage.backend == 'filesystem' and root.is_relative_to(Path(run.storage.filesystem_root).resolve()):
        raise ValueError('Package and live transfer ledger must remain outside the destination filesystem')
    output = contained(root, run.output_path)
    cfg = options()
    ledger = UploadLedger(root/cfg['ledger_path'])
    # Shared ledger needs a single owner across direct collectors on this host.
    # Fleet collection has its own service and does not enter this context.
    with single_writer(ledger.path.with_suffix('.service.lock')):
        transport(run.storage).check_private()
        stop = threading.Event(); errors = []
        def serve():
            try: UploadService(ledger).run(stop)
            except BaseException as exc:
                errors.append(exc); stop.set()
        thread = threading.Thread(target=serve, daemon=True)
        thread.start(); _local.active = True
        try:
            yield ledger
            ledger.expedite(output)
            deadline = time.monotonic()+cfg['wait_timeout_seconds']
            while ledger.status(output)['status'] != 'REMOTE_VERIFIED':
                if errors: raise RuntimeError('Transfer service stopped') from errors[0]
                if ledger.status(output)['status'] == 'FAILED':
                    raise OSError('Transfers failed; local sources and ledger retained')
                if time.monotonic() >= deadline: raise TimeoutError('Final transfer drain timed out')
                stop.wait(cfg['poll_seconds'])
            if errors: raise RuntimeError('Transfer service stopped') from errors[0]
        finally:
            _local.active = False
            stop.set(); thread.join()
            write_json(root/'reports/readiness'/('transfer-'+output.name+'.json'), ledger.status(output))


def collect(root, run, execute, **kwargs):
    """Resume pending transfers and publish a complete single-job dependency closure."""
    from econ_interp.shared.io import read_json
    from econ_interp.shared.storage_handoff import job_closure, sync_job
    root = Path(root).resolve(); output = contained(root, run.output_path)
    with transfers(root, run) as ledger:
        if (output/'complete.json').exists():
            if not run.resume: raise ValueError('--no-resume requires an empty output directory')
            # Sync-only retry must not reload a model or repeat observations.
            job_closure(root, run, object_sink=lambda ref: None)
            result = read_json(output/'complete.json')
        else:
            result = execute(root, run, **kwargs)
        ledger.wait(scope=output)
        result['storage_status'] = 'REMOTE_VERIFIED'
        write_json(output/'complete.json', result)
        handoff = sync_job(root, run)
    print('Single-job handoff verified:', handoff['uri'], flush=True)
    return {**result, 'remote_handoff': handoff}

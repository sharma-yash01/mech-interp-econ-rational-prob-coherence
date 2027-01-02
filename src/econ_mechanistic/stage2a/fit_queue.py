"""Single-coordinator Step 7 fit queue with a process per model replica."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, contextmanager
import fcntl
import multiprocessing
from multiprocessing.reduction import DupFd
from pathlib import Path

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, write_json
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a.step7 import immutable_json


def _initialize(devices, factory, arguments, pools, validation, lease=None):
    global _worker
    if lease is not None:
        global _gpu_lease
        _gpu_lease = lease
    _worker = (factory(devices.get(), *arguments), pools, validation)


def fit_inputs(job, pools, validation):
    """A named pool brings its own training and validation pairs. Other fits use their site pool."""
    if 'pool' in job:
        from econ_mechanistic.stage2a.transfer import VALIDATION

        return pools[job['pool']], pools[VALIDATION]
    return pools[Site(**job['site'])], validation


def _fit(job, baselines, whole):
    runner, pools, validation = _worker
    return runner.fit(job, Site(**job['site']), *fit_inputs(job, pools, validation), baselines, whole)


@contextmanager
def replicas(devices, factory, arguments, pools, validation):
    if not devices:
        yield None
        return
    context = multiprocessing.get_context('spawn')
    slots = context.Queue()
    try:
        for device in devices:
            slots.put(device)
        with ProcessPoolExecutor(max_workers=len(devices), mp_context=context, initializer=_initialize,
                                 initargs=(slots, factory, arguments, pools, validation)) as executor:
            yield executor
    finally:
        slots.close()


def gpu_lease(directory, device):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if not device.startswith('cuda:') or not device[5:].isdigit() or str(int(device[5:])) != device[5:]:
        raise Blocked('GPU sharing requires canonical cuda:N device names')
    handle = (directory/f'gpu-{device[5:]}.lock').open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def _ready():
    return True


def _detach_lease(descriptor):
    return descriptor.detach()


class WorkerLease:
    def __init__(self, fd):
        self.fd = fd

    def __reduce__(self):
        # During spawn, DupFd passes the descriptor directly to the child.
        return _detach_lease, (DupFd(self.fd),)


class ElasticReplicas:
    """One worker per leased device, with optional devices acquired as they become idle."""

    def __init__(self, directory, fixed, borrow, factory, arguments, pools, validation):
        self.directory = Path(directory)
        self.fixed, self.borrow = fixed, borrow
        self.init = (factory, arguments, pools, validation)
        self.stack = ExitStack()
        self.workers = {}

    def _add(self, device, *, required):
        handle = gpu_lease(self.directory, device)
        if handle is None:
            if required:
                raise Blocked(f'{device} already belongs to another run in this GPU pool')
            return
        self.stack.enter_context(handle)
        context = multiprocessing.get_context('spawn')
        slots = context.Queue()
        self.stack.callback(slots.close)
        slots.put(device)
        executor = self.stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=context, initializer=_initialize,
            initargs=(slots, *self.init, WorkerLease(handle.fileno()))))
        executor.submit(_ready)
        self.workers[device] = executor

    def __enter__(self):
        try:
            for device in self.fixed:
                self._add(device, required=True)
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        self.stack.close()

    def idle(self, busy, count):
        for executor in self.workers.values():
            if count == 0:
                return
            if executor not in busy:
                yield executor
                count -= 1
        for device in self.borrow:
            if count == 0:
                return
            if device not in self.workers:
                self._add(device, required=False)
                if device in self.workers:
                    yield self.workers[device]
                    count -= 1


class FitQueue:
    def __init__(self, directory, executor=None, *, executor_slots=0, elastic=None):
        self.directory, self.executor = directory, executor
        self.executor_slots, self.elastic = executor_slots, elastic

    def run(self, stage, jobs, runner, pools, validation, baselines, whole):
        if not jobs:
            return []
        keys = [runner.fit_key(job) for job in jobs]
        if len(set(keys)) != len(keys):
            raise Blocked('Duplicate Step 7 fit in a queue stage')
        immutable_json(self.directory/f'{stage}.json', {'run_sha256': runner.identity,
                       'fits': dict(zip(keys, jobs, strict=True))})
        output = {}
        completed = []
        workload = []
        blocked = []
        for key, job in zip(keys, jobs, strict=True):
            path = self.directory/f'{key}.state.json'
            receipt = runner.complete_path(job)
            if path.exists():
                state = read_json(path)
                if state['fit_id'] != key or state['run_sha256'] != runner.identity:
                    raise Blocked('Fit queue state has a different identity')
                if state['state'] == 'blocked':
                    blocked.append(key)
                    continue
                if state['state'] == 'completed' and (
                        not receipt.is_file() or file_hash(receipt) != state['receipt_sha256']):
                    raise Blocked('Completed queue receipt changed')
            else:
                self._state(runner, key, 'pending')
            queue = completed if receipt.is_file() else workload
            queue.append((key, job, Site(**job['site']), receipt))
        def verify(entry, future=None):
            key, job, site, receipt = entry
            try:
                fresh = future.result() if future is not None else None
                if not receipt.is_file():
                    raise Blocked('A fit worker returned without a completion receipt')
                value = runner.fit(job, site, *fit_inputs(job, pools, validation), baselines, whole[site])
                if fresh is not None and fresh[0] != value[0]:
                    raise Blocked('Fit worker receipt differs from the coordinator verification')
                self._state(runner, key, 'completed', receipt_sha256=file_hash(receipt))
                output[key] = value
            except (BrokenProcessPool, InterruptedError):
                # The next invocation reconciles the atomic receipt or optimizer checkpoint.
                raise
            except (Blocked, OSError, ValueError, RuntimeError) as exc:
                self._state(runner, key, 'blocked', error=str(exc))
                blocked.append(key)

        for entry in completed:
            verify(entry)
        from collections import deque

        remaining = deque(workload)
        running = {}
        with ThreadPoolExecutor(max_workers=1) as coordinator:
            def submit(executor):
                if not remaining:
                    return
                entry = remaining.popleft()
                key, job, site, _ = entry
                self._state(runner, key, 'running')
                if executor is coordinator:
                    future = executor.submit(runner.fit, job, site, *fit_inputs(job, pools, validation), baselines,
                                             whole[site])
                else:
                    future = executor.submit(_fit, job, baselines, whole[site])
                running[future] = (entry, executor)

            submit(coordinator)
            for _ in range(self.executor_slots):
                submit(self.executor)
            while running:
                if self.elastic and remaining:
                    busy = {executor for _, executor in running.values()}
                    for executor in self.elastic.idle(busy, len(remaining)):
                        submit(executor)
                ready, _ = wait(running, timeout=1 if self.elastic and remaining else None,
                                return_when=FIRST_COMPLETED)
                for future in ready:
                    entry, executor = running.pop(future)
                    verify(entry, future)
                    submit(executor)
        if blocked:
            raise Blocked(f'Step 7 queue stage {stage} has blocked fits: {blocked}')
        return [output[key] for key in keys]

    def _state(self, runner, key, state, **fields):
        write_json(self.directory/f'{key}.state.json', {
            'fit_id': key, 'run_sha256': runner.identity, 'state': state, **fields,
        })

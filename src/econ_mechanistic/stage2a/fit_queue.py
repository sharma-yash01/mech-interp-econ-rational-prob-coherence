"""Single-coordinator Step 7 fit queue with a process per model replica."""

from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
import multiprocessing

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, write_json
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a.step7 import immutable_json


def _initialize(devices, factory, arguments, pools, validation):
    global _worker
    _worker = (factory(devices.get(), *arguments), pools, validation)


def _fit(job, baselines, whole):
    runner, pools, validation = _worker
    site = Site(**job['site'])
    return runner.fit(job, site, pools[site], validation, baselines, whole)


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


class FitQueue:
    def __init__(self, directory, executor=None, *, executor_slots=0):
        self.directory, self.executor = directory, executor
        self.executor_slots = executor_slots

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
        # Keep the coordinator's GPU busy, and only hand one fit at a time to each GPU.
        width = 1 if self.executor is None else self.executor_slots+1
        chunks = [[entry] for entry in completed]
        chunks.extend(workload[i:i+width] for i in range(0, len(workload), width))
        for chunk in chunks:
            futures = {}
            for key, job, site, receipt in chunk[1:]:
                if not receipt.exists():
                    self._state(runner, key, 'running')
                    futures[key] = self.executor.submit(_fit, job, baselines, whole[site])
            for key, job, site, receipt in chunk:
                self._state(runner, key, 'running')
                try:
                    fresh = futures[key].result() if key in futures else None
                    value = runner.fit(job, site, pools[site], validation, baselines, whole[site])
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
        if blocked:
            raise Blocked(f'Step 7 queue stage {stage} has blocked fits: {blocked}')
        return [output[key] for key in keys]

    def _state(self, runner, key, state, **fields):
        write_json(self.directory/f'{key}.state.json', {
            'fit_id': key, 'run_sha256': runner.identity, 'state': state, **fields,
        })

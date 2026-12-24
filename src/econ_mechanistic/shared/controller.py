"""Bounded single-host executor using the existing fleet SQLite transactions.

Drivers are explicit callables, not commands/imports supplied by YAML. Production
readiness requires every graph operation and its evidence validator to be bound.
"""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import dataclass
from pathlib import Path
import json
import time
import threading

from econ_interp.shared.fleet import Ledger
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, write_json
from econ_interp.shared.storage import single_writer
from econ_mechanistic.shared.workflow import validate
from econ_mechanistic.shared.publication import Publication, lane_for
from econ_mechanistic.shared.interruption import Interrupted


@dataclass(frozen=True)
class Limits:
    cpu_workers: int
    io_workers: int
    host_ram_bytes: int
    gpu_memory_bytes: int
    pending_bytes: int
    walltime_seconds: float | None
    drain_seconds: float

    def validate(self):
        if any(v <= 0 for v in (self.cpu_workers, self.io_workers, self.host_ram_bytes,
                                self.gpu_memory_bytes, self.pending_bytes)):
            raise ValueError('Explicit positive resource limits required')
        if self.drain_seconds < 0 or self.walltime_seconds is not None and not self.drain_seconds < self.walltime_seconds:
            raise ValueError('Drain allowance must fit within wall time')


class WorkflowLedger(Ledger):
    """Reuse fleet locking/transactions; do not use its automatic retry policy."""
    def install(self, tasks, snapshot_hash):
        validate(tasks)
        graph = {'snapshot_sha256': snapshot_hash, 'tasks': [t.record() for t in tasks]}
        with self.db() as db:
            old = db.execute("SELECT value FROM metadata WHERE key='combined_graph'").fetchone()
            raw = canonical(graph).decode()
            if old is not None and old[0] != raw:
                raise Blocked('Workflow/snapshot changed on resume')
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('combined_graph',?)", (raw,))
        for task in tasks:
            self.add(task.id, task.model or 'cohort', task.queue, task.record(), task.dependencies, 0)

    def states(self):
        with self.db() as db:
            return {row['id']: dict(row) for row in db.execute('SELECT * FROM tasks')}

    def transition(self, name, expected, state, result=None, error=None):
        with self.db() as db:
            db.execute('BEGIN IMMEDIATE')
            cursor = db.execute('UPDATE tasks SET state=?, result=?, error=? WHERE id=? AND state=?',
                                (state, canonical(result).decode() if result is not None else None,
                                 error, name, expected))
            if cursor.rowcount != 1:
                raise Blocked('Stale task state: ' + name)


class Controller:
    def __init__(self, directory, tasks, snapshot_hash, objects, handlers, authorize,
                 estimates, limits, *, fixture=False, selected=None, control=None,
                 publication=None, owner=None):
        if not fixture:
            raise Blocked('Production controller admission requires completed adapters, policy branches, and target acceptance')
        self.directory = Path(directory)
        self.tasks = validate(tasks)
        self.by_id = {t.id: t for t in tasks}
        self.snapshot = snapshot_hash
        self.objects, self.handlers, self.authorize = objects, handlers, authorize
        self.estimates, self.limits, self.fixture = estimates, limits, fixture
        self.commit_lock = threading.Lock()
        self.selected = set(self.by_id) if selected is None else set(selected)
        if not self.selected <= self.by_id.keys():
            raise ValueError('Unknown selected task')
        self.control, self.owner = control, owner
        self.publication_settings = publication or {name: {'workers': limits.io_workers,
                    'pending_bytes': limits.pending_bytes} for name in ('critical', 'measurement', 'analysis')}
        self.checkpoint_callback = None
        self.checkpoint_interval = None
        limits.validate()
        self.ledger = WorkflowLedger(self.directory / 'workflow.sqlite',
                                     identity={'snapshot_sha256': snapshot_hash, 'fixture': fixture}, capacity=1)
        self.ledger.install(tasks, snapshot_hash)

    def missing(self, *, required_only=False):
        return sorted({t.operation for t in self.tasks if t.id in self.selected
                       and (not required_only or not t.advisory)} - self.handlers.keys())

    def _commit_name(self, task):
        return 'workflow/' + self.snapshot + '/commits/' + digest(task.id) + '.json'

    def _review_name(self, task):
        return 'workflow/' + self.snapshot + '/reviews/' + digest(task.id) + '.json'

    def _record_blocked(self, task, reason, evidence=None):
        from econ_interp.shared.paths import package_root
        from econ_interp.shared.reports.review import blocked_review
        label = task.checkpoint or ('HUMAN-1' if task.operation in {'target_acceptance', 'benchmark', 'benchmark_transition'} else 'HUMAN-2')
        packet = blocked_review(package_root(), label, reason,
            run={'directory': self.directory, 'run_id': self.directory.name,
                 'snapshot_sha256': self.snapshot, 'fixture': self.fixture},
            evidence=evidence or {'task': task.record(), 'reason': reason, 'measurement_status': 'NOT_MEASURED'})
        refs = {}
        if self.owner:
            self.owner.check()
        for key in ('markdown', 'packet'):
            path = Path(packet[key]); name = str(path.relative_to(self.directory.resolve()))
            ref = self.objects.put(path, 'workflow/'+self.snapshot+'/objects/'+file_hash(path))
            self.objects.verify(ref); refs[name] = ref
        with self.commit_lock:
            prior, etag = self.objects.read(self._review_name(task), 16*1024*1024)
            updated = {'task_sha256': digest(task.record()), 'snapshot_sha256': self.snapshot,
                       'artifacts': {**(prior or {}).get('artifacts', {}), **refs}}
            self.objects.cas(self._review_name(task), updated, etag)
        return packet

    def recover(self):
        """Remote receipts outrank local checkpoints; ambiguous work stays blocked."""
        for name, row in self.ledger.states().items():
            task = self.by_id[name]
            record, _ = self.objects.read(self._commit_name(task), 16 * 1024 * 1024)
            if record is not None:
                if record['task_sha256'] != digest(task.record()) or record['snapshot_sha256'] != self.snapshot:
                    raise Blocked('Durable task identity mismatch')
                for ref in record['receipts']:
                    self.objects.verify(ref)
                for relative, ref in record.get('artifacts', {}).items():
                    path = (self.directory / relative).resolve()
                    if Path(relative).is_absolute() or not path.is_relative_to(self.directory.resolve()):
                        raise Blocked('Unsafe committed artifact path')
                    if not path.exists() or file_hash(path) != ref['sha256']:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        self.objects.get(ref, path)
                if row['state'] != 'COMPLETE':
                    self.ledger.transition(name, row['state'], 'COMPLETE', record)
            elif row['state'] == 'COMPLETE':
                raise Blocked('Completed task has no durable commit')
            elif row['state'] in {'RUNNING', 'FINALIZING'}:
                state = 'BLOCKED' if task.retry == 'confirmation' else 'READY'
                self.ledger.transition(name, row['state'], state, error='Interrupted uncommitted task')

    def _execute(self, task):
        if self.owner:
            self.owner.check()
        if self.control:
            self.control.safe_point()
        self.authorize(task)
        # Persist intent before any protected operation, even if the last
        # checkpoint predates dispatch. An old checkpoint cannot erase it.
        if task.retry == 'confirmation':
            name = 'workflow/' + self.snapshot + '/intents/' + digest(task.id) + '.json'
            previous, _ = self.objects.read(name, 1024 * 1024)
            if previous is not None:
                raise Blocked('Ambiguous protected task intent; no replay')
            self.objects.cas(name, {'task_sha256': digest(task.record()), 'fixture': self.fixture}, None)
        result = self.handlers[task.operation](task)
        if not isinstance(result, dict) or set(result) != {'files', 'summary'} or not result['files']:
            raise ValueError('Driver must return output files and a summary')
        self.ledger.transition(task.id, 'RUNNING', 'FINALIZING')
        return result

    def _publish(self, task, result):
        receipts = []
        artifacts = {}
        for name in result['files']:
            path = Path(name).resolve()
            if not path.is_relative_to(self.directory.resolve()) or not path.is_file():
                raise ValueError('Task outputs must be regular files within its run directory')
            ref = self.objects.put(path, 'workflow/' + self.snapshot + '/objects/' + file_hash(path))
            self.objects.verify(ref)
            receipts.append(ref)
            artifacts[str(path.relative_to(self.directory.resolve()))] = ref
        record = {'schema_version': 1, 'task_sha256': digest(task.record()),
                  'snapshot_sha256': self.snapshot, 'fixture': self.fixture,
                  'receipts': receipts, 'artifacts': artifacts, 'summary': result['summary']}
        name = self._commit_name(task)
        with self.commit_lock:
            if self.owner:
                self.owner.check()
            prior, _ = self.objects.read(name, 16 * 1024 * 1024)
            if prior is None:
                self.objects.cas(name, record, None)
            elif prior != record:
                raise Blocked('Immutable task commit collision')
        self.ledger.transition(task.id, 'FINALIZING', 'COMPLETE', record)

    def status(self):
        states = self.ledger.states()
        required = {task.id for task in self.tasks if not task.advisory}
        requested = self.selected & required or self.selected
        return {'fixture': self.fixture, 'scientific_pass': False,
                'tasks': {k: {'state': v['state'], 'reason': v['error'], 'advisory': self.by_id[k].advisory}
                          for k, v in states.items()},
                'missing_drivers': self.missing(),
                'selected_complete': bool(requested) and all(states[k]['state'] == 'COMPLETE' for k in requested),
                'selected': sorted(self.selected),
                'complete': bool(required) and all(states[k]['state'] == 'COMPLETE' for k in required)}

    def run(self):
        missing_required = self.missing(required_only=True)
        if missing_required:
            raise Blocked('Missing execution adapters: ' + ', '.join(missing_required))
        if set(self.estimates) != set(self.by_id):
            raise Blocked('Every task requires explicit resource/time estimates')
        for estimate in self.estimates.values():
            if set(estimate) != {'seconds', 'ram_bytes', 'gpu_bytes', 'output_bytes'} or any(v < 0 for v in estimate.values()):
                raise ValueError('Invalid task resource estimate')
        self.directory.mkdir(parents=True, exist_ok=True)
        # Same-host fencing is in addition to the production durable run owner.
        with single_writer(self.directory / 'controller.lock'):
            self.recover()
            return self._run_locked()

    def _run_locked(self):
        start = time.monotonic()
        pools = {q: ThreadPoolExecutor(max_workers=n, thread_name_prefix='y1-' + q)
                 for q, n in [('gpu', 1), ('cpu', self.limits.cpu_workers), ('io', self.limits.io_workers)]}
        publication = Publication(self.publication_settings)
        pending = {}
        last_checkpoint = start
        active = {}
        resident = None
        storage_failed = False
        try:
            while True:
                states = self.ledger.states()
                if self.control and self.control.poll():
                    write_json(self.directory / 'shutdown-deadline.json', self.control.record())
                if self.checkpoint_callback and (self.directory / 'checkpoint.request').exists():
                    self.checkpoint_callback()
                    (self.directory / 'checkpoint.request').unlink(missing_ok=True)
                    last_checkpoint = time.monotonic()
                if self.checkpoint_callback and self.checkpoint_interval and time.monotonic() - last_checkpoint >= self.checkpoint_interval:
                    self.checkpoint_callback()
                    last_checkpoint = time.monotonic()
                for name, (task, result, size) in list(pending.items()):
                    lane = lane_for(task)
                    if publication.available(lane, size):
                        active[publication.submit(lane, size, self._publish, task, result)] = (task, 'publish')
                        del pending[name]
                complete = {k for k, v in states.items() if v['state'] == 'COMPLETE'}
                bad = {k for k, v in states.items() if v['state'] in {'BLOCKED', 'FAILED', 'SKIPPED'}}
                for task in self.tasks:
                    if task.id not in self.selected or states[task.id]['state'] != 'READY':
                        continue
                    reason = None
                    if task.operation not in self.handlers and task.advisory:
                        reason = 'Advisory analysis adapter unavailable'
                    elif set(task.dependencies) & bad:
                        reason = 'Blocked predecessor'
                    if reason:
                        self.ledger.transition(task.id, 'READY', 'BLOCKED', error=reason)
                        states[task.id]['state'] = 'BLOCKED'
                        bad.add(task.id)
                counts = {q: sum((t.queue if phase == 'execute' else 'io') == q for t, phase in active.values()) for q in pools}
                used = {key: sum(self.estimates[t.id][key] for t, phase in active.values()
                                 if phase == 'execute' or key == 'output_bytes')
                        for key in ('ram_bytes', 'gpu_bytes', 'output_bytes')}
                for _, _, size in pending.values():
                    used['output_bytes'] += size
                stopping = storage_failed or (self.directory / 'drain.request').exists() or (self.control and self.control.poll())
                candidates = sorted((t for t in self.tasks if t.id in self.selected and states[t.id]['state'] == 'READY'
                                     and set(t.dependencies) <= complete and not set(t.dependencies) & bad),
                                    key=lambda t: (t.advisory, t.priority, t.model != resident, t.id))
                admitted = False
                for task in candidates:
                    e = self.estimates[task.id]
                    if stopping or (self.limits.walltime_seconds is not None and
                            time.monotonic() - start + e['seconds'] + self.limits.drain_seconds > self.limits.walltime_seconds):
                        continue
                    capacity = {'gpu': 1, 'cpu': self.limits.cpu_workers, 'io': self.limits.io_workers}[task.queue]
                    if counts[task.queue] >= capacity:
                        continue
                    if sum(phase == 'publish' for _, phase in active.values()) >= 2*self.limits.io_workers:
                        continue
                    caps = {'ram_bytes': self.limits.host_ram_bytes, 'gpu_bytes': self.limits.gpu_memory_bytes,
                            'output_bytes': self.limits.pending_bytes}
                    if any(e[k] > caps[k] for k in caps):
                        self._record_blocked(task, 'Task exceeds configured capacity',
                            {'task': task.record(), 'resources': {k: {'measured': e[k], 'capacity': caps[k], 'unit': 'bytes'} for k in caps},
                             'measurement_status': 'ESTIMATED_RESOURCE_REQUIREMENT_NOT_OBSERVED_PEAK'})
                        self.ledger.transition(task.id, 'READY', 'BLOCKED', error='Task exceeds configured capacity')
                        continue
                    if any(used[k] + e[k] > caps[k] for k in caps):
                        continue
                    try:
                        self.authorize(task)
                    except Blocked as exc:
                        self._record_blocked(task, str(exc), getattr(exc, 'evidence', None))
                        self.ledger.transition(task.id, 'READY', 'BLOCKED', error=str(exc))
                        continue
                    self.ledger.transition(task.id, 'READY', 'RUNNING')
                    future = pools[task.queue].submit(self._execute, task)
                    active[future] = (task, 'execute')
                    counts[task.queue] += 1
                    for key in used:
                        used[key] += e[key]
                    if task.queue == 'gpu':
                        resident = task.model
                    admitted = True
                if not active and not pending:
                    # Propagate newly blocked descendants before reporting the frontier.
                    if any(k in self.selected and v['state'] == 'READY' and set(self.by_id[k].dependencies) & bad for k, v in states.items()):
                        continue
                    if not admitted:
                        break
                if active:
                    done, _ = wait(active, timeout=0.1, return_when=FIRST_COMPLETED)
                    for future in done:
                        task, phase = active.pop(future)
                        try:
                            result = future.result()
                            if phase == 'execute':
                                size = sum(Path(p).stat().st_size for p in result['files'])
                                if size > self.publication_settings[lane_for(task)]['pending_bytes']:
                                    raise Blocked('Task output exceeds publication lane capacity')
                                pending[task.id] = (task, result, size)
                        except Interrupted as exc:
                            self.ledger.transition(task.id, 'RUNNING', 'READY', error=str(exc))
                        except Exception as exc:
                            if phase == 'publish' and not task.advisory:
                                storage_failed = True
                            row = self.ledger.states()[task.id]
                            self.ledger.transition(task.id, row['state'], 'BLOCKED' if isinstance(exc, Blocked) else 'FAILED', error=str(exc))
                            # Preserve a local review even if the durable store
                            # itself failed; storage failure stops admission.
                            try:
                                self._record_blocked(task, str(exc), getattr(exc, 'evidence', None))
                            except Exception:
                                if not task.advisory:
                                    storage_failed = True
            if self.checkpoint_callback:
                self.checkpoint_callback()
            result = self.status()
            write_json(self.directory / 'status.json', result)
            return result
        finally:
            publication.close()
            for pool in pools.values():
                pool.shutdown(wait=True)

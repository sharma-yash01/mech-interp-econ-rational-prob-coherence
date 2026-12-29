"""Scoped Step 6 upload watchdog and rate-limited SNS notifications."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import shutil
from threading import Event
import time

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json, write_json
from econ_interp.shared.storage import single_writer
from econ_interp.shared.storage_async import SDK, UploadService, options


LOG = logging.getLogger(__name__)


class Alerts:
    def __init__(self, path, model, topic=None, client=None, *, minimum_interval, daily_limit):
        self.path, self.model, self.topic, self.client = path, model, topic, client
        self.minimum_interval, self.daily_limit = minimum_interval, daily_limit

    def send(self, problem, now):
        if not self.topic:
            return False
        state = read_json(self.path) if self.path.exists() else {'events': {}, 'last': None, 'days': {}}
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        count = state['days'].get(day, 0)
        if problem in state['events'] or count >= self.daily_limit:
            return False
        if state['last'] is not None and now-state['last'] < self.minimum_interval:
            return False
        state['events'][problem] = now
        state['last'] = now
        state['days'] = {day: count+1}
        write_json(self.path, state)
        try:
            if self.client is None:
                import boto3
                self.client = boto3.client('sns', region_name=self.topic.split(':')[3])
            self.client.publish(TopicArn=self.topic, Subject='Y1 Step 6',
                                Message=f'{self.model}: {problem}.')
        except Exception as exc:
            LOG.warning('SNS publish failed (%s)', type(exc).__name__)
        return True


def ledger_progress(ledger, scope):
    prefix = str(Path(scope).resolve())+'/'
    with ledger.db() as db:
        rows = db.execute('SELECT state,ref FROM uploads WHERE substr(path,1,?)=?', (len(prefix), prefix)).fetchall()
    totals = defaultdict(int)
    for row in rows:
        totals[row['state']] += json.loads(row['ref'])['size_bytes']
    verified = sum(totals[key] for key in ('REMOTE_VERIFIED', 'MANIFEST_COMMITTED', 'LOCAL_EVICTABLE'))
    pending = sum(totals.values())-totals['LOCAL_EVICTABLE']
    return {'verified_bytes': verified, 'pending_bytes': pending, 'failed': bool(totals['FAILED'])}


class UploadWatch:
    def __init__(self, output, ledger, alerts, *, reserve_bytes, reconnect_after, pause_after, clock=time.time,
                 free_space=None):
        self.output, self.ledger, self.alerts = Path(output), ledger, alerts
        self.reserve_bytes, self.reconnect_after, self.pause_after = reserve_bytes, reconnect_after, pause_after
        self.clock = clock
        self.free_space = free_space or (lambda: shutil.disk_usage(self.output).free)
        self.path = self.output/'exploratory-upload-status.json'

    def check(self, reconnect):
        now = self.clock()
        old = read_json(self.path) if self.path.exists() else {}
        progress = ledger_progress(self.ledger, self.output)
        moving = progress['verified_bytes'] > old.get('verified_bytes', 0)
        pending = progress['pending_bytes']
        since = old.get('unchanged_since', now)
        retry = old.get('last_reconnect', now)
        if moving or not pending or not old.get('pending_bytes'):
            since = retry = now
        stalled = bool(pending and now-since >= self.pause_after)
        disk = self.free_space() < self.reserve_bytes
        failed = progress['failed']
        capture_error = (self.output/'exploratory-capture-error.json').is_file()
        completed = (self.output/'exploratory-upload-complete.json').is_file() and not pending
        if pending and not failed and now-since >= self.reconnect_after and now-retry >= self.reconnect_after:
            reconnect()
            retry = now
        state = ('STOPPED' if failed or capture_error else 'PAUSED' if stalled or disk else
                 'COMPLETE' if completed else 'ACTIVE')
        write_json(self.path, {**progress, 'state': state, 'disk_below_reserve': disk, 'stalled': stalled,
                               'checked_at': now, 'unchanged_since': since, 'last_reconnect': retry})
        # A rate-limited alert remains eligible while its condition persists.
        issues = [('upload stopped', failed), ('capture exited with an error', capture_error),
                  ('disk below reserve', disk), ('upload stalled', stalled), ('all files verified', completed)]
        for issue, present in issues:
            if present and self.alerts.send(issue, now):
                break
        return state


class PackedUploader(UploadService):
    """Existing durable upload/receipt implementation with one scoped pool per model."""
    def __init__(self, ledger, scope, factory=SDK):
        super().__init__(ledger, factory, scope=scope)

    def reconnect(self):
        with self.lock:
            # In-flight requests keep their old clients until they return or time out.
            self.clients.clear()


def serve(model, output, ledger, policy, settings, *, topic=None, stop=None, factory=SDK, sns=None):
    output = Path(output)
    stop = stop or Event()
    output.mkdir(parents=True, exist_ok=True)
    alerts = Alerts(output/'exploratory-alert-history.json', model, topic, sns,
                    minimum_interval=settings['alert_interval_seconds'], daily_limit=settings['alerts_per_day'])
    watch = UploadWatch(output, ledger, alerts, reserve_bytes=policy.reserve_bytes,
                        reconnect_after=settings['reconnect_seconds'], pause_after=settings['pause_seconds'])
    service = PackedUploader(ledger, output, factory)
    workers = settings['workers_per_model']

    def work(stage):
        while not stop.is_set():
            status = read_json(watch.path)['state'] if watch.path.exists() else None
            if (status in {'STOPPED', 'COMPLETE'} or ledger.status(scope=output)['status'] == 'FAILED'
                    or (output/'exploratory-capture-error.json').exists() or not service.step(stage)):
                stop.wait(options()['poll_seconds'])

    with single_writer(output/'upload-service.lock'):
        watch.check(service.reconnect)
        with ThreadPoolExecutor(max_workers=workers+1) as pool:
            tasks = [pool.submit(work, 'upload') for _ in range(workers)]
            tasks.append(pool.submit(work, 'verify'))
            try:
                while not stop.wait(settings['watch_seconds']):
                    watch.check(service.reconnect)
                    for task in tasks:
                        if task.done():
                            task.result()
            finally:
                stop.set()


def require_service(output):
    try:
        with single_writer(Path(output)/'upload-service.lock'):
            pass
    except ValueError:
        return
    raise Blocked('Start the scoped Step 6 uploader before capture')


def wait_for_capture(output, ledger, *, poll=None):
    """Backpressure at prompt boundaries, with an immediate scoped terminal check."""
    output = Path(output)
    poll = options()['poll_seconds'] if poll is None else poll
    while True:
        require_service(output)
        state = read_json(output/'exploratory-upload-status.json')
        if ledger_progress(ledger, output)['failed'] or (output/'exploratory-capture-error.json').exists():
            raise Blocked('Scoped Step 6 upload or capture stopped')
        if state['state'] not in {'PAUSED', 'STOPPED'}:
            return
        time.sleep(poll)

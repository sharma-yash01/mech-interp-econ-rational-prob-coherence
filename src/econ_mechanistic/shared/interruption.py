"""Cooperative operator/Spot interruption, independent of pricing or provisioning."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import signal
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

from econ_interp.shared.io import read_json, write_json


class Interrupted(RuntimeError):
    """A restartable task reached a declared safe point."""


class StopControl:
    def __init__(self, directory, shutdown_seconds):
        if shutdown_seconds <= 0:
            raise ValueError('Positive shutdown interval required')
        self.directory = directory
        self.shutdown_seconds = shutdown_seconds
        self.event = threading.Event()
        self.deadline = None
        self.reason = None
        self.lock = threading.RLock()

    def request(self, reason, deadline=None):
        with self.lock:
            deadline = time.time() + self.shutdown_seconds if deadline is None else deadline
            self.deadline = deadline if self.deadline is None else min(self.deadline, deadline)
            self.reason = reason
            self.event.set()
            write_json(self.directory / 'shutdown-deadline.json', self.record())

    def poll(self):
        path = self.directory / 'drain.request'
        if path.exists() and not self.event.is_set():
            value = read_json(path)
            self.request(value.get('reason', 'operator'), value.get('deadline'))
        return self.event.is_set()

    def safe_point(self):
        if self.poll():
            raise Interrupted(self.reason)

    def record(self):
        return {'requested': self.event.is_set(), 'reason': self.reason, 'deadline': self.deadline}


class SpotMetadata:
    """IMDSv2 only, no proxy or credentials export, bounded HTTP requests."""
    base = 'http://169.254.169.254/latest/'

    def __init__(self, timeout=1, maximum=4096, opener=None):
        if timeout <= 0 or maximum <= 0:
            raise ValueError('Positive metadata bounds required')
        self.timeout, self.maximum = timeout, maximum
        self.opener = opener or build_opener(ProxyHandler({}))
        self.token = None

    def request(self, path, method='GET', headers=None):
        request = Request(self.base + path, method=method, headers=headers or {})
        with self.opener.open(request, timeout=self.timeout) as response:
            data = response.read(self.maximum + 1)
        if len(data) > self.maximum:
            raise ValueError('IMDS response exceeds configured bound')
        return data.decode()

    def poll(self):
        if self.token is None:
            self.token = self.request('api/token', 'PUT', {'X-aws-ec2-metadata-token-ttl-seconds': '21600'})
        try:
            value = json.loads(self.request('meta-data/spot/instance-action', headers={'X-aws-ec2-metadata-token': self.token}))
        except HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code == 401:
                self.token = None
            raise
        if value.get('action') not in {'stop', 'terminate', 'hibernate'}:
            raise ValueError('Unknown Spot interruption action')
        deadline = datetime.fromisoformat(value['time'].replace('Z', '+00:00'))
        if deadline.tzinfo is None:
            raise ValueError('Spot timestamp must include timezone')
        return {'action': value['action'], 'deadline': deadline.timestamp()}


@contextmanager
def monitor(control, settings, *, aws_spot=False, metadata=None):
    """Missing notices never replace periodic durability; errors stay observable."""
    import math
    for key in ('metadata_timeout_seconds', 'metadata_max_bytes', 'spot_poll_seconds', 'spot_safety_seconds'):
        value = settings[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError('Positive finite interruption setting required: ' + key)
    done = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.getsignal(number)
            signal.signal(number, lambda signum, frame: control.request('signal:' + str(signum)))
    thread = None
    if aws_spot:
        client = metadata or SpotMetadata(settings['metadata_timeout_seconds'], settings['metadata_max_bytes'])
        def watch():
            while not done.is_set():
                try:
                    notice = client.poll()
                    if notice:
                        deadline = notice['deadline'] - settings['spot_safety_seconds']
                        if notice['action'] == 'hibernate':
                            deadline = time.time()
                        control.request('aws_spot:' + notice['action'], deadline)
                    record = {'notice': notice, 'error': None}
                except Exception as exc:
                    record = {'notice': None, 'error': type(exc).__name__ + ': ' + str(exc)}
                record['checked_at'] = datetime.now(timezone.utc).isoformat()
                write_json(control.directory / 'spot-status.json', record)
                if done.wait(settings['spot_poll_seconds']):
                    break
        thread = threading.Thread(target=watch, daemon=True, name='y1-spot')
        thread.start()
    try:
        yield
    finally:
        done.set()
        if thread:
            thread.join(timeout=2 * settings['metadata_timeout_seconds'] + 1)
        for number, handler in previous.items():
            signal.signal(number, handler)

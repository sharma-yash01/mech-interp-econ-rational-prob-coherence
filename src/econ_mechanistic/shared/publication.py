"""Independent bounded publication lanes over the existing object transport."""
from concurrent.futures import ThreadPoolExecutor
import threading


class Publication:
    def __init__(self, settings):
        if set(settings) != {'critical', 'measurement', 'analysis'}:
            raise ValueError('All three publication lanes are required')
        self.settings = settings
        for value in settings.values():
            if value['workers'] <= 0 or value['pending_bytes'] <= 0:
                raise ValueError('Publication lanes require positive bounds')
        self.pools = {name: ThreadPoolExecutor(max_workers=value['workers'], thread_name_prefix='publish-' + name)
                      for name, value in settings.items()}
        self.used = dict.fromkeys(settings, 0)
        self.count = dict.fromkeys(settings, 0)
        self.lock = threading.RLock()

    def available(self, lane, size):
        if size < 0:
            raise ValueError('Negative artifact size')
        with self.lock:
            return (size + self.used[lane] <= self.settings[lane]['pending_bytes']
                    and self.count[lane] < 2 * self.settings[lane]['workers'])

    def submit(self, lane, size, function, *args):
        with self.lock:
            if not self.available(lane, size):
                raise BufferError('Publication lane full: ' + lane)
            self.used[lane] += size
            self.count[lane] += 1
            def execute():
                try:
                    return function(*args)
                finally:
                    with self.lock:
                        self.used[lane] -= size
                        self.count[lane] -= 1
            return self.pools[lane].submit(execute)

    def close(self, wait=True):
        for pool in self.pools.values():
            pool.shutdown(wait=wait, cancel_futures=not wait)


def lane_for(task):
    if task.checkpoint is None and task.model is None or task.operation.endswith('transition') or task.operation == 'cohort_freeze':
        return 'critical'
    return 'measurement' if task.queue == 'gpu' else 'analysis'

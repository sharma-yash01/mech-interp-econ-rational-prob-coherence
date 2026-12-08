"""Host-local, per-path lifetime locks shared by threads and processes.

Lock files are permanent: unlinking them would split the lock domain. Staging
must be on a filesystem supporting flock. No distributed-host guarantee is made.
"""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import hashlib
import os
import threading

_local = threading.local()


@contextmanager
def object_lock(path):
    path = Path(path).resolve()
    locks = path.parent.parent / '.lifetime-locks'
    locks.mkdir(exist_ok=True)
    key = str(locks / (hashlib.sha256(str(path).encode()).hexdigest() + '.lock'))
    held = getattr(_local, 'held', None)
    if held is None or getattr(_local, 'pid', None) != os.getpid():
        held = _local.held = {}
        _local.pid = os.getpid()
    if key in held:
        yield
        return
    with open(key, 'a+b') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        held[key] = handle
        try:
            yield
        finally:
            del held[key]
            fcntl.flock(handle, fcntl.LOCK_UN)


def locked_path(method):
    """Protect a method whose first argument after self is a local path."""
    from functools import wraps
    @wraps(method)
    def wrapped(self, path, *args, **kwargs):
        with object_lock(path):
            try:
                return method(self, path, *args, **kwargs)
            except Exception as exc:
                exc.add_note(f'Storage operation={method.__qualname__} path={path}')
                raise
    return wrapped


@contextmanager
def collection_access(root, *, exclusive=False):
    """Shared by collectors; exclusive for offline transfer maintenance."""
    from econ_interp.shared.storage_async import options
    path = Path(root).resolve()/options()['ledger_path']
    path = path.with_suffix('.collection.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError('Collector or offline transfer maintenance is active') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def collection_reader(method):
    from inspect import signature
    from functools import wraps
    parameters=signature(method)
    @wraps(method)
    def wrapped(root, *args, **kwargs):
        if parameters.bind_partial(root,*args,**kwargs).arguments.get('dry_run',False):
            return method(root,*args,**kwargs)
        with collection_access(root):
            return method(root, *args, **kwargs)
    return wrapped

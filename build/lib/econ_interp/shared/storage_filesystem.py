"""Immutable objects on an explicitly mounted filesystem; live state stays local.

Publication copies into a destination-side temporary file, fsyncs, then links
within that filesystem without replacement. No rename/link crosses a mount.
Target durability and mount behavior still require apparatus acceptance.
"""
from pathlib import Path
import base64
import os
import tempfile

from econ_interp.shared.io import file_hash, read_json, sync_directory
from econ_interp.shared.storage import S3, contained


class Filesystem(S3):
    def check_private(self):
        root = Path(self.policy.filesystem_root).resolve()
        if not root.is_dir() or not os.path.ismount(root):
            raise OSError('Filesystem destination is not mounted; refusing local fallback')
        return {'transport': 'filesystem', 'mount': str(root),
                'durability_accepted': False}

    def path(self, key):
        self.check_private()
        self.validate_key(key)
        return contained(self.policy.filesystem_root, key)

    def head(self, key, version=None):
        path = self.path(key)
        return {'ContentLength': path.stat().st_size,
                'ChecksumSHA256': base64.b64encode(bytes.fromhex(file_hash(path))).decode()}

    def resolve_ref(self, ref):
        if not ref.get('receipt_key'): return ref
        path = self.path(ref['receipt_key'])
        if path.stat().st_size > self.policy.max_object_bytes:
            raise ValueError('Filesystem receipt exceeds bounded-object policy')
        value = read_json(path)
        if any(value.get(k) != ref[k] for k in ('key', 'sha256', 'size_bytes')):
            raise ValueError('Filesystem receipt refers to different bytes')
        return value

    def put(self, path, key):
        from econ_interp.shared.checkpoint import commit_guard, copy_stream
        commit_guard()
        path = Path(path)
        size = path.stat().st_size
        if size > self.policy.max_object_bytes:
            raise ValueError('Filesystem object exceeds bounded-object policy')
        ref = {'schema_version': 1, 'key': key, 'sha256': file_hash(path), 'size_bytes': size}
        target = self.path(key)
        try:
            self.verify(ref)
            self.reused_objects += 1
            return ref
        except FileNotFoundError:
            pass
        target.parent.mkdir(parents=True, exist_ok=True)
        # Persist new directory entries as well as the eventual object entry.
        root = Path(self.policy.filesystem_root).resolve()
        for directory in [target.parent, *target.parent.parents]:
            sync_directory(directory)
            if directory == root: break
        fd, temporary = tempfile.mkstemp(prefix='.partial-', dir=target.parent)
        try:
            with os.fdopen(fd, 'wb') as output, path.open('rb') as source:
                copy_stream(source, output)
                output.flush(); os.fsync(output.fileno())
            if Path(temporary).stat().st_size != size or file_hash(temporary) != ref['sha256']:
                raise ValueError('Filesystem copy checksum mismatch; local source retained')
            self.check_private()
            commit_guard()
            try: os.link(temporary, target)
            except FileExistsError: pass
            sync_directory(target.parent)
            self.verify(ref)
            return ref
        finally:
            Path(temporary).unlink(missing_ok=True)

    def get(self, ref, target):
        from econ_interp.shared.checkpoint import copy_stream
        resolved = self.resolve_ref(ref)
        self.verify(resolved)
        target = Path(target)
        try:
            with self.path(resolved['key']).open('rb') as source, target.open('wb') as output:
                copy_stream(source, output)
                output.flush(); os.fsync(output.fileno())
            if target.stat().st_size != resolved['size_bytes'] or file_hash(target) != resolved['sha256']:
                raise ValueError('Filesystem read checksum mismatch')
        except BaseException:
            target.unlink(missing_ok=True)
            raise

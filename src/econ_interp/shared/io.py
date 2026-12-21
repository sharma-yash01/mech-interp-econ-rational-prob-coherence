from econ_interp.shared.paths import source_root
# Wiring: Provides canonical hashes, atomic files, resumable RecordStore records and Parquet I/O
# across collection, storage and reporting. Called by scripts/joint_analysis.py,
# scripts/make_joint_schedule.py, among other consumers.
"""Content-addressed artifacts. Completion manifests are written last."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            from econ_interp.shared.checkpoint import deadline_check
            deadline_check()
            h.update(chunk)
    return h.hexdigest()


def atomic_bytes(path, data):
    from econ_interp.shared.checkpoint import admission
    with admission(): return _atomic_bytes(path, data)


def _atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        sync_directory(path.parent)
    finally:
        Path(tmp).unlink(missing_ok=True)


def sync_directory(path):
    descriptor=os.open(path,os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def write_json(path, value):
    atomic_bytes(path, canonical(value) + b"\n")


def read_json(path):
    return json.loads(Path(path).read_text())


def git_revision(root):
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hash():
    # Bind both collection and the bundled mechanistic modules to run identity.
    root = source_root()
    files = sorted(p for namespace in ("econ_interp", "econ_mechanistic")
                   for p in (root / namespace).rglob("*.py"))
    identities = {str(p.relative_to(root)): file_hash(p) for p in files}
    # These values previously lived in Python; retain their run-identity coverage.
    settings = root.parent / "config/runtime/system-defaults.yaml"
    identities["config/runtime/system-defaults.yaml"] = file_hash(settings)
    return digest(identities)


class RecordStore:
    """One atomic record per ID; exact run binding prevents unsafe resume."""
    def __init__(self, root, identity):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        manifest = self.root / "identity.json"
        self.identity = digest(identity)
        if manifest.exists():
            if canonical(read_json(manifest)) != canonical({"hash": self.identity, "inputs": identity}):
                raise ValueError("Resume identity mismatch")
        else:
            if any(self.root.iterdir()):
                raise ValueError("Unbound nonempty output directory")
            write_json(manifest, {"hash": self.identity, "inputs": identity})

    def path(self, record_id):
        prefix="exploratory-" if record_id.startswith("exploratory-") else ""
        return self.root / (prefix+digest(record_id) + ".json")

    def get(self, record_id):
        p = self.path(record_id)
        if not p.exists():
            return None
        obj = read_json(p)
        if obj["sha256"] != digest(obj["record"]) or obj["id"] != record_id:
            raise ValueError("Corrupt record")
        return obj["record"]

    def put(self, record_id, record):
        old = self.get(record_id)
        if old is not None and canonical(old) != canonical(record):
            raise ValueError("Attempt to overwrite completed record")
        write_json(self.path(record_id), {"id": record_id, "record": record, "sha256": digest(record)})


def write_parquet(path, rows):
    # JSON payload retains exact rational values and nested heterogeneous records.
    import pyarrow as pa
    import pyarrow.parquet as pq
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    table = pa.Table.from_pylist([{ "id": r["id"], "payload": canonical(r).decode()} for r in rows])
    pq.write_table(table, tmp)
    os.replace(tmp, path)
    return file_hash(path)


def read_parquet(path):
    import pyarrow.parquet as pq
    for batch in pq.ParquetFile(path).iter_batches(columns=["id", "payload"]):
        for row in batch.to_pylist():
            payload = json.loads(row["payload"])
            if payload["id"] != row["id"]:
                raise ValueError("Parquet ID/payload mismatch")
            yield payload

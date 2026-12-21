"""Resolve data-only run configuration and publish an immutable per-run record.

This module neither launches work nor supplies scientific checkpoint authority.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import tempfile

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.paths import package_root


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def select(value, key):
    for part in key.split("."):
        value = value[part]
    return value


def resolve_configuration(root, entry="config/run/joint-job.yaml"):
    root = Path(root).resolve()
    sources, missing, cache = {}, [], {}

    def read(name, text, stack):
        if not isinstance(name, str):
            raise ValueError("Configuration reference must be a relative file path")
        rel = PurePosixPath(name)
        path = root / rel
        if rel.is_absolute() or ".." in rel.parts or not path.resolve().is_relative_to(root):
            raise ValueError(f"Configuration reference escapes package: {name}")
        allowed = {".lock", ".txt"} if text else {".yaml", ".yml", ".json"}
        if path.suffix not in allowed:
            raise ValueError(f"Executable/unsupported configuration file: {name}")
        if name in stack:
            raise ValueError(f"Cyclic configuration reference: {name}")
        if not path.is_file():
            missing.append(name)
            return {"unresolved_file": name}
        if name not in cache:
            raw = path.read_bytes()
            sources[name] = {"sha256": sha256(raw), "bytes": len(raw)}
            cache[name] = raw
        raw = cache[name]
        return raw.decode("utf-8") if text else visit(parse_data(raw), stack + (name,))

    def visit(value, stack):
        if isinstance(value, list):
            return [visit(v, stack) for v in value]
        if not isinstance(value, dict):
            return value
        if "$file" in value or "$text" in value:
            text = "$text" in value
            allowed = {"$text"} if text else {"$file", "$key"}
            if set(value) - allowed:
                raise ValueError("A file reference cannot include overrides or executable expressions")
            result = read(value["$text" if text else "$file"], text, stack)
            if "$key" in value:
                try:
                    result = select(result, value["$key"])
                except (KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"Missing configuration selector: {value}") from exc
            return result
        if any(k.startswith("$") for k in value):
            raise ValueError("Unknown configuration directive")
        return {k: visit(v, stack) for k, v in value.items()}

    resolved = read(entry, False, ())
    if (not isinstance(resolved, dict) or type(resolved.get("schema_version")) is not int
            or resolved.get("schema_version") != 1
            or resolved.get("kind") != "y1_combined_run_configuration"):
        raise ValueError("Unsupported combined-run configuration")
    for section in ("common", "system", "inference", "interpretability", "persistence"):
        if not isinstance(resolved.get(section), dict):
            raise ValueError(f"Missing run configuration section: {section}")
    if resolved["persistence"].get("filename") != "run-config.json":
        raise ValueError("Run snapshot filename must be run-config.json")
    required = resolved.get("required_paths")
    if not isinstance(required, list) or any(not isinstance(k, str) for k in required):
        raise ValueError("required_paths must be an explicit list")
    unresolved = ["file:" + name for name in sorted(set(missing))]
    for key in required:
        try:
            value = select(resolved, key)
        except (KeyError, TypeError):
            value = None
        if value is None or value == "" or value == {} or value == []:
            unresolved.append(key)
    # Preserve source identities without exporting executable source or environment.
    code = {}
    for directory in (root / "src", root / "scripts"):
        for path in sorted(directory.rglob("*.py")):
            if path.is_symlink():
                raise ValueError("Source provenance cannot follow symlinks")
            code[str(path.relative_to(root))] = sha256(path.read_bytes())
    return {"configuration": resolved, "configuration_sources": sources,
            "code_sha256": sha256(canonical(code)), "unresolved": unresolved}


def save_snapshot(root, run_directory, run_id, entry="config/run/joint-job.yaml"):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id):
        raise ValueError("Invalid run ID")
    resolution = resolve_configuration(root, entry)
    if resolution["unresolved"]:
        raise ValueError("Unresolved run configuration: " + ", ".join(resolution["unresolved"]))
    payload = {"schema_version": 1, "kind": "y1_run_configuration_snapshot",
               "run_id": run_id, "execution_authorized": False, **resolution}
    record = {"snapshot_sha256": sha256(canonical(payload)), "payload": payload}
    raw = canonical(record) + b"\n"
    directory = Path(run_directory)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "run-config.json"
    descriptor, temporary = tempfile.mkstemp(prefix=".run-config-", dir=directory)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        # Atomic no-clobber publication, including competing processes on the same FS.
        try:
            os.link(temporary, destination)
        except FileExistsError:
            if destination.is_symlink() or destination.read_bytes() != raw:
                raise ValueError("Run configuration differs; use a new run ID and output directory")
        descriptor = os.open(directory, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return {"path": str(destination), "snapshot_sha256": record["snapshot_sha256"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=package_root())
    parser.add_argument("--config", default="config/run/joint-job.yaml")
    parser.add_argument("--preview", action="store_true", help="Resolve and summarize without writing or launching")
    parser.add_argument("--run-id")
    parser.add_argument("--run-directory", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.preview:
            result = resolve_configuration(args.root, args.config)
            output = {"status": "CONFIGURATION_INCOMPLETE" if result["unresolved"] else "CONFIGURATION_RESOLVED",
                      "sources": len(result["configuration_sources"]),
                      "unresolved": result["unresolved"], "execution_authorized": False}
        else:
            if not args.run_id or not args.run_directory:
                parser.error("--run-id and --run-directory are required to save a snapshot")
            output = save_snapshot(args.root, args.run_directory, args.run_id, args.config)
        print(json.dumps(output, indent=2))
        return 0
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Configuration blocked: {exc}\n")

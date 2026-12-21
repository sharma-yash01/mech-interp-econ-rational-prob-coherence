"""Bind or execute an immutable Stage 0 CPU task; does not dispatch cloud work."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.paths import package_root
from econ_interp.shared.io import read_json, canonical, digest
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.reports.review import _publish, review_run, copy_stop_reviews, blocked_review, current_run
from econ_interp.stage0.task_manifest import bind, run
from econ_interp.shared.guards import Blocked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['bind', 'execute'])
    p.add_argument('--root', type=Path, default=package_root())
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--snapshot', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--operation')
    p.add_argument('--run-directory', type=Path)
    a = p.parse_args()
    if a.action == 'bind':
        if not all((a.snapshot, a.config, a.operation, a.run_directory)):
            p.error('Binding requires snapshot, config, operation and run-directory')
        result = bind(a.root, a.snapshot, a.operation, parse_data(a.config.read_bytes()), run_directory=a.run_directory)
        _publish(a.manifest, canonical(result)+b'\n')
    else:
        task = read_json(a.manifest); payload = task['payload']
        if digest(payload) != task.get('task_sha256'):
            p.error('Task identity mismatch')
        for name in (payload['snapshot_path'], payload['run_directory']):
            if Path(name).is_absolute() or not (a.root/name).resolve().is_relative_to(a.root.resolve()):
                p.error('Task paths must remain inside the package')
        snapshot = read_json(a.root/payload['snapshot_path'])
        with review_run(a.root/payload['run_directory'], run_id=snapshot['payload']['run_id'], snapshot_sha256=payload['snapshot_sha256']):
            try:
                result = run(a.root, task)
            except (Blocked, ValueError, FileNotFoundError, KeyError) as exc:
                reviews = copy_stop_reviews(a.root, run=current_run())
                reviews.append(blocked_review(a.root, 'HUMAN-2', str(exc), run=current_run(), evidence=getattr(exc, 'evidence', None)))
                print(json.dumps({'status': 'BLOCKED', 'reason': str(exc), 'reviews': reviews}, indent=2))
                return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

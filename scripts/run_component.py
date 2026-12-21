"""Independently execute a registered component with the same scientific guards."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.paths import package_root
from econ_interp.shared.run_snapshot import resolve_configuration
from econ_interp.stage0.components import OPERATIONS, execute
from econ_interp.shared.guards import Blocked
from econ_interp.shared.reports.review import review_run, current_run, blocked_review, copy_stop_reviews, checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=['list', *OPERATIONS])
    parser.add_argument('--root', type=Path, default=package_root())
    parser.add_argument('--config', type=Path)
    parser.add_argument('--snapshot', type=Path)
    parser.add_argument('--record', type=Path)
    args = parser.parse_args()
    if args.operation == 'list':
        print(json.dumps({'operations': sorted(OPERATIONS), 'recovery': 'recompute_from_verified_inputs'}, indent=2))
        return 0
    if not args.config or not args.snapshot or not args.record:
        parser.error('Execution requires --config, --snapshot and a fresh --record')
    snapshot = read_json(args.snapshot)
    if digest(snapshot['payload']) != snapshot['snapshot_sha256']:
        parser.error('Snapshot hash mismatch')
    resolution = resolve_configuration(args.root)
    if snapshot['payload']['code_sha256'] != resolution['code_sha256'] or snapshot['payload']['configuration'] != resolution['configuration']:
        parser.error('Source/configuration differs from sealed snapshot')
    if args.record.exists():
        parser.error('Task record already exists; retain it and choose a new attempt record')
    config = parse_data(args.config.read_bytes())
    with review_run(args.snapshot.parent, run_id=snapshot['payload']['run_id'], snapshot_sha256=snapshot['snapshot_sha256']):
        try:
            result = execute(args.operation, args.root, config)
        except (Blocked, ValueError, FileNotFoundError, KeyError) as exc:
            reviews = copy_stop_reviews(args.root, run=current_run())
            reviews.append(blocked_review(args.root, 'HUMAN-2', str(exc), run=current_run(), evidence=getattr(exc, 'evidence', None)))
            write_json(args.record, {'operation': args.operation, 'snapshot_sha256': snapshot['snapshot_sha256'],
                                    'task_configuration': config, 'status': 'BLOCKED', 'reason': str(exc), 'reviews': reviews})
            print(json.dumps({'status': 'BLOCKED', 'reason': str(exc), 'reviews': reviews}, indent=2))
            return 2
    record = {'operation': args.operation, 'snapshot_sha256': snapshot['snapshot_sha256'],
              'task_configuration': config, 'configuration_sha256': digest(config), 'result': result}
    write_json(args.record, record)
    print(json.dumps(record, indent=2))
    return 2 if result.get('decision') in {'FAIL', 'UNRESOLVED'} else 0


if __name__ == '__main__':
    raise SystemExit(main())

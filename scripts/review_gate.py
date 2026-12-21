"""Render existing collected evidence for HUMAN-X review; never re-score or resume."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.paths import package_root
from econ_interp.shared.io import read_json
from econ_interp.shared.reports.review import write_review, copy_stop_reviews


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=package_root())
    p.add_argument('--run-directory', type=Path, required=True)
    p.add_argument('--run-id', required=True)
    p.add_argument('--snapshot-sha256')
    p.add_argument('--gate-report')
    p.add_argument('--evidence')
    p.add_argument('--active-stops', action='store_true')
    a = p.parse_args()
    run = dict(directory=a.run_directory, run_id=a.run_id, snapshot_sha256=a.snapshot_sha256, fixture=False)
    if a.active_stops:
        if a.gate_report or a.evidence:
            p.error('Choose active stops or one explicit gate/evidence pair')
        result = copy_stop_reviews(a.root, run=run)
    else:
        if not a.gate_report or not a.evidence:
            p.error('--gate-report and --evidence are required')
        root = a.root.resolve()
        for name in (a.gate_report, a.evidence):
            if not (root/name).resolve().is_relative_to(root):
                p.error('Evidence references must remain within the package')
        result = write_review(root, read_json(root/a.gate_report), read_json(root/a.evidence),
                              run=run, references=[a.gate_report, a.evidence])
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

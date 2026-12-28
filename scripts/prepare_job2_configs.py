#!/usr/bin/env python3
"""Write the B300 parity configs and every eligible model's Job 2 operator and study configs.

Writes job2-config/target-acceptance/<architecture>.yaml, job2-config/operator/<model>.yaml
and job2-config/<model>.yaml. Existing files must match; a change needs a new file.
Commit the output before the B300 acceptance, whose receipt binds the exact commit.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.job2_configs import generate, write


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare with existing files without writing')
    args = parser.parse_args()
    root = package_root()
    configs = generate(root)
    if args.check:
        from econ_interp.shared.config_data import parse_data
        stale = [n for n, v in configs.items() if not (root/n).is_file() or parse_data((root/n).read_bytes()) != v]
        print(json.dumps({'status': 'STALE' if stale else 'CURRENT', 'stale': stale}, indent=2))
        raise SystemExit(1 if stale else 0)
    print(json.dumps({'status': 'WRITTEN', 'files': write(root, configs)}, indent=2))

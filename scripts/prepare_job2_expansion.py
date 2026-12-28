#!/usr/bin/env python3
"""Generate Stage 0 YAML recipes for the recorded causal expansion candidates."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.paths import package_root
from econ_interp.stage0.expansion_configs import prepare, prepare_core_added


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--core-added', action='store_true', help='Write the D39 core-cohort recipes under job1-config')
    args = parser.parse_args()
    root = package_root().resolve()
    if args.core_added:
        print(json.dumps(prepare_core_added(root), indent=2))
        raise SystemExit(0)
    output = args.output.resolve()
    if not output.is_relative_to(root/'job1-config') or output == root/'job1-config':
        parser.error('Use a separate output directory under job1-config.')
    print(json.dumps(prepare(root, output), indent=2))

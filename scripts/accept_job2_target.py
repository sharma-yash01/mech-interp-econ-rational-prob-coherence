#!/usr/bin/env python3
"""Run the Job 2 B300 intervention acceptance on synthetic prompts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.target_acceptance import accept


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    result = accept(package_root(), parse_data(args.config.read_bytes()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['decision'] == 'PASS' else 2)

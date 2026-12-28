#!/usr/bin/env python3
"""Resolve one model's Job 2 run settings from its approved Job 1 recipes."""
import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import atomic_bytes
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.job2_configs import resolve


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--operator', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    value = resolve(package_root(), args.model, parse_data(args.operator.read_bytes()))
    if args.output.exists() and parse_data(args.output.read_bytes()) != value:
        parser.error('Run settings changed. Use a new output file.')
    if not args.output.exists():
        atomic_bytes(args.output, yaml.safe_dump(value, sort_keys=False).encode())

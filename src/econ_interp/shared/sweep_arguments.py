from econ_interp.shared.paths import package_root
"""One parser for operator launches and checkpoint relaunch validation."""
import argparse
from pathlib import Path

from econ_interp.shared.capture_config import CAPTURE_MODES
from econ_interp.shared.fleet_cli import ACTIONS, add_arguments


def parser():
    p = argparse.ArgumentParser(description='Run one explicitly eligible sweep phase.')
    p.add_argument('action', choices=['plan', 'check', 'resolve-models', 'preflight', 'collect',
        'storage-policy', 'materialize', 'estimate-storage', 'checkpoint', 'checkpoint-status',
        'checkpoint-and-stop', 'restore', *ACTIONS])
    add_arguments(p)
    p.add_argument('--root', type=Path, default=package_root())
    p.add_argument('--config', default='config/experiment/full-sweep.yaml')
    p.add_argument('--phase', choices=['pilot-inference', 'profile-inference', 'train-validation-inference'])
    p.add_argument('--output', type=Path)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--destination')
    p.add_argument('--checkpoint')
    p.add_argument('--from-run', type=Path)
    p.add_argument('--checkpoint-config', type=Path)
    p.add_argument('--storage-env', action='store_true')
    p.add_argument('--capture', choices=CAPTURE_MODES)
    p.add_argument('--target', action='store_true')
    p.add_argument('--apparatus-only', action='store_true',
                   help='Check inputs for readout preflight before HUMAN-1')
    p.add_argument('--offline', action='store_true')
    p.add_argument('--leading-space', choices=['true', 'false'])
    return p

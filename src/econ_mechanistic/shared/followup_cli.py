"""Operator CLI for the two live follow-up steps."""
import argparse
from pathlib import Path
import sys

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.fixture_drivers import main as fixture_main


def main(step, description):
    parser = argparse.ArgumentParser(description=description)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--study', action='store_true')
    mode.add_argument('--rehearse', action='store_true')
    if step == 10:
        mode.add_argument('--prepare', action='store_true')
        mode.add_argument('--seal-readiness', action='store_true')
        parser.add_argument('--test-manifest')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', help='Comma-separated GPUs for the sealed step')
    args = parser.parse_args()
    try:
        if args.study or args.rehearse:
            from econ_mechanistic.shared.study_confirmation import run
            print(run(package_root(), parse_data(args.config.read_bytes()), args.output,
                      step=step, rehearsal=args.rehearse,
                      devices=args.devices.split(',') if args.devices else None))
        elif step == 10 and args.prepare:
            from econ_mechanistic.stage2a.readouts import prepare
            print(prepare(package_root(), parse_data(args.config.read_bytes()), args.output))
        elif step == 10 and args.seal_readiness:
            from econ_mechanistic.shared.stage2a_readiness import publish_readiness
            if not args.test_manifest:
                parser.error('--seal-readiness requires --test-manifest')
            print(publish_readiness(package_root(), parse_data(args.config.read_bytes()),
                                    args.output.resolve(), args.test_manifest))
        else:
            return fixture_main(step)
    except (Blocked, OSError, ValueError, KeyError) as exc:
        print(f'BLOCKED: {exc}', file=sys.stderr)
        return 2
    return 0

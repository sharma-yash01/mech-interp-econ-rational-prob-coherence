"""Build or execute the frozen Step 8 manifest, or run the legacy fixture."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.fixture_drivers import main as fixture_main


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--compile', action='store_true')
    mode.add_argument('--study', action='store_true')
    mode.add_argument('--rehearse', action='store_true')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', help='Comma-separated GPUs for the sealed step')
    args = parser.parse_args()
    if not (args.compile or args.study or args.rehearse):
        return fixture_main(8)

    from econ_mechanistic.shared.study_confirmation import compile_manifest, run
    from econ_mechanistic.stage2a.step7 import immutable_json

    root = package_root()
    config = parse_data(args.config.read_bytes())
    if args.compile:
        manifest = compile_manifest(root, config['model'], config['procedure'], split=config.get('split', 'test'))
        output = args.output.resolve()
        if not output.is_relative_to(root):
            parser.error('Compile the manifest inside the project package')
        immutable_json(output, manifest)
    else:
        print(run(root, config, args.output, rehearsal=args.rehearse,
                  devices=args.devices.split(',') if args.devices else None))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')

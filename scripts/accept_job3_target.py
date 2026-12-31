"""Operator command for synthetic Step 7 B300 acceptance and timing."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json
from econ_interp.shared.paths import package_root
from econ_mechanistic.shared.job3_acceptance import accept


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--boundless', action='store_true')
    args = parser.parse_args()
    try:
        path = accept(package_root(), args.model, args.microbatch, device=args.device, boundless=args.boundless)
        role_results = read_json(path)['roles']
        eligible = {role: [method for method, result in methods.items() if result.get('passed')]
                    for role, methods in role_results.items()}
        print(json.dumps({'receipt': str(path), 'passing_methods': eligible}, indent=2))
        if not any('serial' in methods for methods in eligible.values()):
            sys.exit(2)
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')

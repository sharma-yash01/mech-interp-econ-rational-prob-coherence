"""Load a checked replay instrument on the same frozen model."""
from pathlib import Path

import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash
from econ_interp.stage0.freeze import safe_path


def load_rotation(root, spec, device, sha, ref):
    from pyvene import LowRankRotatedSpaceIntervention

    path = safe_path(root, Path('artifacts/job3')/spec.name/ref['rotation'])
    if sha != ref['rotation_sha256'] or file_hash(path) != sha:
        raise Blocked('Frozen instrument hash changed')
    module = LowRankRotatedSpaceIntervention(embed_dim=spec.d_model, low_rank_dimension=ref['job']['rank'])
    module.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return module.to(device).eval()


def control_bundle(winner, gates, target):
    """Return the fit and its exact target/site/rank nulls, with matched random seeds."""
    replay = winner['replay']
    chosen = replay['winner']
    if target == 'winner':
        fit, nulls = chosen, replay['permuted']
        fit_target = chosen['job']['target']
    else:
        evidence = replay.get('chance', {}) if target == 'chance_of_winning' else replay['cues'].get(target, {})
        fit, nulls = evidence.get('fit'), evidence.get('permuted', ())
        fit_target = ('probability_of_minimum' if target == 'chance_of_winning'
                      and evidence.get('mapping') == 'equivalent_probability_of_minimum' else target)
    expected_rank = chosen['job']['rank'] if target == 'winner' else 1
    expected = {'site': chosen['job']['site'], 'rank': expected_rank, 'target': fit_target}
    if (not fit or len(nulls) != gates['das']['permuted_fits']
            or len({ref['job']['seed'] for ref in nulls}) != len(nulls)
            or any({key: ref['job'][key] for key in expected} != expected
                   for ref in [fit, *nulls])
            or any(ref['job']['kind'] != 'permuted' for ref in nulls)):
        raise Blocked(f'Missing exact site/rank/target replay or permuted controls for {target}')
    randoms = replay['random'][str(expected_rank)]
    if len(randoms) != gates['das']['random_subspaces_per_rank'] or len({r['seed'] for r in randoms}) != len(randoms):
        raise Blocked(f'Missing matched random subspaces for {target}')
    return fit, nulls, randoms


def replay_refs(replay):
    bundles = [*replay['cues'].values()]
    if 'chance' in replay:
        bundles.append(replay['chance'])
    refs = [*replay['ranks'].values(), *replay['permuted']]
    refs.extend(ref for bundle in bundles for ref in [bundle['fit'], *bundle.get('permuted', ())])
    return {ref['rotation_sha256']: ref for ref in refs}

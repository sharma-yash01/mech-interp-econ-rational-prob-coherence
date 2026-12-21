"""Train-only residual patch measurements; sites are supplied by frozen rules."""
from econ_interp.shared.guards import Blocked


def measure(kernel, pairs, sites):
    allowed = {'fixture'} if kernel.fixture else {'train'}
    if any(p[k]['split'] not in allowed for p in pairs for k in ('recipient', 'donor')):
        raise Blocked('Localization cannot select sites using validation/test responses')
    rows = []
    for pair in pairs:
        recipient, donor = pair['recipient'], pair['donor']
        baseline = kernel.baseline(recipient)
        swapped = kernel.baseline(donor)
        for site in sites:
            patch = kernel.patch(recipient, donor, site)
            rows.append({'pair_id': pair['id'], 'cluster_id': pair['cluster_id'],
                         'b_type': pair['b_type'], 'module': site.module, 'role': site.role,
                         'model_revision': kernel.revision,
                         'baseline_gap': float(baseline['gap']), 'patched_gap': float(patch['gap']),
                         'input_swap_gap': float(swapped['gap']), 'valid_mass': float(patch['valid_mass'])})
    return rows

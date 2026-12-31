"""Descriptive validation checks of the serial Step 7 instruments."""

from collections import defaultdict
from io import BytesIO

import numpy as np
import torch

from econ_interp.shared.io import atomic_bytes, file_hash
from econ_interp.shared.guards import Blocked
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.choice_models import value
from econ_mechanistic.shared.interventions import Site, positions
from econ_mechanistic.stage2a.step7 import immutable_json


def load_rotation(runner, receipt):
    from pyvene import LowRankRotatedSpaceIntervention

    path = runner.output/receipt['rotation']
    if file_hash(path) != receipt['rotation_sha256']:
        raise Blocked('Diagnostic rotation changed after fitting')
    device = next(runner.kernel.model.parameters()).device
    instrument = LowRankRotatedSpaceIntervention(embed_dim=runner.width,
                                                 low_rank_dimension=receipt['job']['rank']).to(device)
    instrument.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    return instrument


def label_swap(runner, receipt, rows, scores):
    """Hold the recipient fixed and read the original and counter-label donor patches side by side."""
    if not rows or any('counter_label_donor' not in pair for pair in rows):
        return
    site = Site(**receipt['job']['site'])
    instrument = load_rotation(runner, receipt)
    output = []
    for pair, score in zip(rows, scores, strict=True):
        if not pair['primary']:
            continue
        source = pair['counter_label_donor']
        if len(positions(pair['recipient'], site.role)) != len(positions(source, site.role)):
            continue
        patched = float(runner.kernel.patch(pair['recipient'], source, site, instrument=instrument)['gap'])
        base = float(runner.kernel.baseline(pair['recipient'])['gap'])
        output.append({'id': pair['id'], 'cell': pair['cell'], 'cluster_id': pair['cluster_id'],
                       'matched_label_change': score['choice_logit_gap_change'], 'swapped_label_change': patched-base})
    counts = {str(cell): {'eligible': sum(r['cell'] == cell for r in output),
                          'total': sum(p['primary'] and p['cell'] == cell for p in rows)}
              for cell in sorted({p['cell'] for p in rows})}
    immutable_json(runner.output/'exploratory-step07-label-swap.json', {
        'analysis': 'exploratory', 'run_sha256': runner.identity, 'rotation_sha256': receipt['rotation_sha256'],
        'site': receipt['job']['site'], 'counts': counts, 'rows': output,
    })


def utility_shape(runner, receipt, rows):
    """Stream a scalar projection per distinct validation menu and keep the learned sign."""
    target = runner.fits['utility']
    site = Site(**receipt['job']['site'])
    artifact = {'analysis': 'exploratory', 'interpretation': 'correlational', 'run_sha256': runner.identity,
                'rotation_sha256': receipt['rotation_sha256'], 'site': receipt['job']['site'], 'rows': []}
    path = runner.output/'exploratory-step07-utility-shape.json'
    if site.role not in {'a_span', 'a_final'}:
        immutable_json(path, {**artifact, 'status': 'option_A_site_required'})
        return
    instrument = load_rotation(runner, receipt)
    seen = set()
    for pair in rows:
        recipient = pair['recipient']
        if not pair['primary'] or recipient['id'] in seen:
            continue
        lottery = Lottery.from_dict(pair['target_menu']['a'])
        if len(lottery.outcomes) != 2:
            continue
        seen.add(recipient['id'])
        lowest, highest = sorted(lottery.outcomes, key=lambda item: item[1])
        with torch.no_grad():
            projection = instrument.rotate_layer(runner.kernel.capture(recipient, site).float()).mean()
        artifact['rows'].append({'id': recipient['id'], 'upper_payoff': float(highest[1]),
                                 'probability_of_upper_payoff': float(highest[0]), 'lower_payoff': float(lowest[1]),
                                 'projection': float(projection),
                                 'fitted_utility': value(lottery, target['spec']['family'], target['params'])})
    artifact['status'] = 'available' if artifact['rows'] else 'no_two_outcome_validation_items'
    immutable_json(path, artifact)
    if not artifact['rows']:
        return

    # Within each curve the lower payoff is held fixed along with the other axis.
    figure_path = runner.output/'exploratory-step07-utility-shape.png'
    if figure_path.exists():
        return
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(9, 6), layout='constrained')
    axes = figure.subplots(2, 2)
    for column, (vary, hold, xlabel) in enumerate((
        ('upper_payoff', 'probability_of_upper_payoff', 'Upper payoff'),
        ('probability_of_upper_payoff', 'upper_payoff', 'Probability of upper payoff'),
    )):
        strata = defaultdict(list)
        for row in artifact['rows']:
            strata[row['lower_payoff'], row[hold]].append(row)
        plotted = False
        for rows_in_stratum in strata.values():
            if len({row[vary] for row in rows_in_stratum}) < 2:
                continue
            plotted = True
            ordered = sorted(rows_in_stratum, key=lambda row: row[vary])
            for axis, key in zip(axes[:, column], ('projection', 'fitted_utility')):
                axis.plot([r[vary] for r in ordered], [r[key] for r in ordered], 'o-', alpha=.35, linewidth=.8)
        if not plotted:
            for axis in axes[:, column]:
                axis.text(.5, .5, 'No matched validation contrast', ha='center', transform=axis.transAxes)
        axes[1, column].set_xlabel(xlabel)
    axes[0, 0].set_ylabel('Rank-1 projection')
    axes[1, 0].set_ylabel('Fitted utility')
    figure.suptitle('Exploratory utility projection on validation menus')
    image = BytesIO()
    FigureCanvasAgg(figure).print_png(image)
    atomic_bytes(figure_path, image.getvalue())

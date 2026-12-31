"""Fixture apparatus and scheduling for the exploratory D52 comparison."""
import math
from time import perf_counter

import torch
from torch import nn

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_mechanistic.shared.interventions import Site, positions
from econ_mechanistic.stage2a.das import train


class Boundless(nn.Module):
    def __init__(self, width):
        super().__init__()
        from pyvene import BoundlessRotatedSpaceIntervention

        self.rotation = BoundlessRotatedSpaceIntervention(embed_dim=width)
        self.rotation.temperature.requires_grad_(False)
        self.width = width

    def forward(self, base, source):
        if not self.training:
            matrix = self.rotation.rotate_layer.weight
            mask = self.rotation.intervention_population < self.edge()
            return base + (((source-base) @ matrix) * mask) @ matrix.T
        # pyvene's mask indexes the first dimension. Treat each selected token as
        # one row while sharing a single rotation and boundary over the span.
        return self.rotation(base.reshape(-1, self.width), source.reshape(-1, self.width)).reshape_as(base)

    def prepare_batch(self, index, total, settings):
        start, end = settings['temperature_start'], settings['temperature_end']
        fraction = index/(total-1) if total > 1 else 1.
        with torch.no_grad():
            self.rotation.temperature.fill_(start+(end-start)*fraction)

    def penalty(self, settings):
        return settings['boundary_penalty']*self.rotation.intervention_boundaries.clamp(1e-3, 1).sum()

    def learned_dimensions(self):
        return int((self.rotation.intervention_population < self.edge()).sum().item())

    def edge(self):
        return self.rotation.intervention_boundaries.detach().clamp(1e-3, 1)*self.width


def fit_grid(bands, layers, comparison_sites, targets, *, center_first=False):
    """Keep the full band and the original D52 comparison sites in one inventory."""
    if not comparison_sites or not targets or len(set(targets)) != len(targets):
        raise ValueError('D52 requires original comparison sites and unique rival targets')
    membership = {}
    for band in bands:
        if band['status'] != 'MEASURED':
            continue
        for layer in band['layers']:
            if not 0 <= layer < len(layers):
                raise Blocked('D52 band layer is outside the model')
            for role in ('a_span', 'answer_position'):
                membership.setdefault((layer, role), []).append(band['threshold'])
    originals = {(site['layer'], site['role']) for site in comparison_sites}
    if any(not 0 <= layer < len(layers) for layer, _ in originals):
        raise Blocked('Original D52 comparison site is outside the model')
    core = next((band['layers'] for band in bands if band['threshold'] == .5 and band['status'] == 'MEASURED'), [])
    midpoint = (min(core)+max(core))/2 if core else None
    ordered = sorted(originals | membership.keys(), key=lambda key:
                     (abs(key[0]-midpoint) if center_first and midpoint is not None else 0, key))
    return [{'fit_id': digest([layers[layer], role, target]), 'analysis': 'exploratory',
             'site': {'module': layers[layer], 'role': role}, 'layer': layer, 'target': target,
             'bands': membership.get((layer, role), []), 'original_d52_comparison': (layer, role) in originals}
            for layer, role in ordered for target in sorted(targets)]


def timing_projection(grid, measurements):
    """Project full-grid cost only when every site role has a complete timed fit and controls."""
    roles = {fit['site']['role'] for fit in grid}
    if any(role not in measurements for role in roles):
        return {'status': 'INCOMPLETE_TIMING', 'fits': len(grid), 'missing_roles': sorted(roles-measurements.keys())}
    timings = [measurements[fit['site']['role']] for fit in grid]
    warm_seconds = sum(item['fit_seconds']+item['control_seconds'] for item in timings)
    cold_seconds = sum(item['cold_capture_seconds'] for item in timings)
    if not math.isfinite(warm_seconds+cold_seconds) or min(warm_seconds, cold_seconds) < 0:
        raise Blocked('Invalid D52 grid timing')
    return {'status': 'PROJECTED', 'fits': len(grid), 'warm_serial_seconds': warm_seconds,
            'serial_seconds': warm_seconds+cold_seconds}


def schedule(bands, layers, comparison_sites, targets, measurements, *, window_seconds, receipts):
    grid = fit_grid(bands, layers, comparison_sites, targets)
    estimate = timing_projection(grid, measurements)
    fit_ids = {fit['fit_id'] for fit in grid}
    if not receipts.keys() <= fit_ids or any(state not in {'COMPLETED', 'BLOCKED'} for state in receipts.values()):
        raise Blocked('D52 receipts do not match the declared fit inventory')
    if window_seconds <= 0:
        raise ValueError('D52 scheduling requires the operator compute window')
    center_first = estimate['status'] == 'PROJECTED' and estimate['serial_seconds'] > window_seconds
    if center_first:
        grid = fit_grid(bands, layers, comparison_sites, targets, center_first=True)
    return {'analysis': 'exploratory', 'timing': estimate, 'center_first': center_first,
            'fits': [{**fit, 'status': receipts.get(fit['fit_id'], 'PENDING')} for fit in grid]}


def benchmark(kernel, site, pairs, width, settings, *, rank, seed, batch_seed, validate, cached_sources=None):
    """Measure a fixture fit and its supplied controls on the model's own device."""
    if not kernel.fixture or any(pair[side]['split'] != 'fixture' for pair in pairs for side in ('recipient', 'donor')):
        raise Blocked('D52 study launch requires a separate admitted driver')
    device = next(kernel.model.parameters()).device

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def measure(action):
        synchronize()
        start = perf_counter()
        result = action()
        synchronize()
        return result, perf_counter()-start

    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    site = Site(**site) if isinstance(site, dict) else site
    donors = {pair['donor']['id']: pair['donor'] for pair in pairs}
    kernel.check(list(donors.values()))
    identity = digest([kernel.revision, str(device), str(next(kernel.model.parameters()).dtype),
                       vars(site), donors])
    if cached_sources is None:
        size = sum(len(positions(row, site.role))*width*next(kernel.model.parameters()).element_size()
                   for row in donors.values())
        print(f'Step 7 fixture donor cache estimate: {size} bytes', flush=True)
        sources, capture_seconds = measure(lambda: {key: kernel.capture(row, site) for key, row in donors.items()})
    else:
        if cached_sources['identity'] != identity or cached_sources['kernel'] is not kernel:
            raise Blocked('D52 donor cache came from a different model instance, setting or site')
        sources, capture_seconds = cached_sources['values'], 0.
    args = dict(width=width, rank=rank, seed=seed, batch_seed=batch_seed, settings=settings,
                donor_sources=sources)
    (instrument, training), fit_seconds = measure(lambda: train(kernel, site, pairs, **args))
    controls, control_seconds = measure(lambda: validate(instrument))
    learned = instrument.learned_dimensions() if isinstance(instrument, Boundless) else rank
    report = {'fixture': True, 'method': 'boundless' if isinstance(instrument, Boundless) else 'fixed_rank',
              'device': str(device), 'cold_capture_seconds': capture_seconds, 'fit_seconds': fit_seconds,
              'control_seconds': control_seconds, 'learned_dimensions': learned, 'warm_cache': cached_sources is not None,
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
              'controls': controls, 'losses': training['losses']}
    if not math.isfinite(learned):
        raise Blocked('Nonfinite Boundless dimension')
    return report, {'identity': identity, 'kernel': kernel, 'values': sources}

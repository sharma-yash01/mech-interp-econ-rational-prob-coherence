"""Pilot-design synthetic fit recovery and fixed-order quadrature verification."""
from copy import deepcopy
import math

import numpy as np
from scipy.special import roots_hermitenorm

from econ_interp.shared.guards import Blocked, FitFailure
from econ_interp.shared.io import digest, file_hash, read_parquet, write_json
from econ_interp.stage0.behavior.fit import check_spec, fit
from econ_interp.stage0.behavior.likelihood import GroupedLikelihood
from econ_interp.stage0.freeze import safe_path


def quadrature_spec(spec, nodes):
    changed = deepcopy(spec)
    points, weights = roots_hermitenorm(nodes)
    changed['noise'].update(standard_nodes=points.tolist(), weights=(weights/weights.sum()).tolist())
    return changed


def predictions(rows, spec, gates, params):
    likelihood = GroupedLikelihood(rows, spec, gates)
    return likelihood.predictions(params)[likelihood.indices]


def check(rows, specs, gates, *, primary_nodes, verification_nodes, tolerances):
    if not rows or any(row['split'] != 'pilot' for row in rows):
        raise Blocked('Fit recovery consumes only pilot design rows')
    limits = {'parameter_fraction', 'fit_probability_abs', 'quadrature_probability_abs',
              'near_optimal_mean_loss', 'near_optimal_parameter_fraction'}
    if tolerances and (set(tolerances) != limits or any(type(x) not in {float, int} or not math.isfinite(x) or x <= 0
                                                       for x in tolerances.values())):
        raise ValueError('Provide all explicit positive numerical recovery tolerances')
    reports = {}
    for spec in specs:
        check_spec(spec)
        design = [{**row, 'observed_probability': .5} for row in rows
                  if row['family'] in spec['domains'] and row['id'] not in spec['excluded_prompt_ids']]
        if not design:
            raise Blocked(f"No applicable pilot design for {spec['id']}")
        truth = {**spec['fixed'], **{key: (low+high)/2 for key, (low, high) in spec['bounds'].items()}}
        variants = {'configured': spec}
        if spec['noise']['kind'] == 'random_parameter':
            if len(spec['noise']['standard_nodes']) != primary_nodes:
                raise Blocked('Behavior fit uses a different quadrature order than the specification')
            variants['verification'] = quadrature_spec(spec, verification_nodes)
        reference = list(variants.values())[-1]
        target = predictions(design, reference, gates, truth)
        synthetic = [{**row, 'observed_probability': float(value)} for row, value in zip(design, target)]
        comparisons = {}
        for key, variant in variants.items():
            try:
                recovered = fit(synthetic, variant, gates, allowed_splits={'pilot'})
            except FitFailure as exc:
                comparisons[key] = {'status': 'FAIL', 'reason': str(exc), 'evidence': exc.evidence}
                continue
            probability = predictions(design, variant, gates, recovered['params'])
            error = {name: abs(recovered['params'][name]-truth[name])/(high-low)
                     for name, (low, high) in spec['bounds'].items()}
            spread = None
            if tolerances:
                near = [attempt['params'] for attempt in recovered['attempts'] if attempt['success'] and attempt['loss'] is not None
                        and attempt['loss']-recovered['loss'] <= tolerances['near_optimal_mean_loss']]
                spread = {name: (max(p[name] for p in near)-min(p[name] for p in near))/(high-low)
                          for name, (low, high) in spec['bounds'].items()}
            maximum_error = float(np.max(abs(probability-target)))
            same_parameter_error = float(np.max(abs(predictions(design, variant, gates, truth)-target)))
            status = 'UNRESOLVED' if not tolerances else 'PASS' if (
                max(error.values()) <= tolerances['parameter_fraction']
                and maximum_error <= tolerances['fit_probability_abs']
                and same_parameter_error <= tolerances['quadrature_probability_abs']
                and max(spread.values()) <= tolerances['near_optimal_parameter_fraction']
                and not recovered['boundary_parameters']) else 'FAIL'
            comparisons[key] = {'status': status, 'parameters': recovered['params'], 'parameter_error': error,
                                'fit_probability_max_abs': maximum_error, 'quadrature_probability_max_abs': same_parameter_error,
                                'near_optimal_parameter_spread': spread, 'boundary_parameters': recovered['boundary_parameters'],
                                'attempts': recovered['attempts']}
        reports[spec['id']] = {'truth': truth, 'n': len(design), 'comparisons': comparisons}
    return reports


def run(root, config, gates):
    from econ_interp.shared.config_data import parse_data
    from econ_interp.stage0.runner import observations

    if not {'pilot_config', 'fit_directories', 'output'} <= set(config) <= {
            'pilot_config', 'fit_directories', 'output', 'boundary_review'}:
        raise ValueError('Fit recovery requires pilot design, observed fit directories and output')
    policy_path = safe_path(root, 'config/scientific-spec.yaml')
    behavior = parse_data(policy_path.read_bytes())['behavior']
    pilot = parse_data(safe_path(root, config['pilot_config']).read_bytes())
    from econ_interp.shared.io import read_json
    specs = read_json(safe_path(root, pilot['specs']))
    nodes = behavior['random_parameter']['quadrature']
    tolerance = behavior.get('recovery_numerical_tolerances') or {}
    reports = check(observations(root, pilot, allowed_splits={'pilot'}), specs, gates, primary_nodes=nodes['nodes'],
                    verification_nodes=nodes['verification_nodes'], tolerances=tolerance)
    boundaries = {}
    expected = {spec['id']: spec for spec in specs}
    observed_ids = set()
    for directory in config['fit_directories']:
        path = safe_path(root, f'{directory}/fits.parquet')
        found = {}
        for observed in read_parquet(path):
            key = observed['id']
            if (key in found or observed['spec'] != expected.get(key)
                    or not set(observed['fit_splits']) <= {'pilot', 'train'}):
                raise Blocked('Observed fit is from the wrong specification or split')
            found[key] = observed['boundary_parameters']
            observed_ids.add(key)
        boundaries[str(path.relative_to(root))] = {'parameters': found, 'sha256': file_hash(path)}
    if observed_ids != expected.keys():
        raise Blocked('Boundary review requires observed fits for every declared specification')
    outcomes = {x['status'] for report in reports.values() for x in report['comparisons'].values()}
    needs_review = any(params for item in boundaries.values() for params in item['parameters'].values())
    review = None
    if needs_review and config.get('boundary_review') and (root/config['boundary_review']).is_file():
        path = safe_path(root, config['boundary_review'])
        review = parse_data(path.read_bytes())
        if (review.get('kind') != 'observed_fit_boundary_review' or review.get('model') != pilot['model']
                or review.get('observed_sha256') != digest(boundaries) or review.get('decision') != 'ACCEPT'
                or not review.get('reviewed_by') or not review.get('reviewed_at') or not review.get('rationale')):
            raise Blocked('Missing or stale boundary identifiability review')
        review = {'path': str(path.relative_to(root)), 'sha256': file_hash(path)}
        needs_review = False
    decision = 'FAIL' if 'FAIL' in outcomes else 'UNRESOLVED' if needs_review or outcomes != {'PASS'} else 'PASS'
    result = {'model': pilot['model'], 'decision': decision, 'spec_sha256': file_hash(policy_path),
              'specs_sha256': digest(specs), 'fit_recovery': reports, 'observed_boundaries': boundaries,
              'observed_boundaries_sha256': digest(boundaries),
              'boundary_review_required': needs_review, 'boundary_review': review, 'thresholds': tolerance}
    output = (root/config['output']).resolve()
    if not output.is_relative_to(root/'artifacts'):
        raise Blocked('Fit recovery artifacts belong under artifacts')
    write_json(output, result)
    return result

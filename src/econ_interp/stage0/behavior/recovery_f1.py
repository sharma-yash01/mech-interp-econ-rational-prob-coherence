"""D74 fit recovery and the 64-point pilot family-selection check."""
from collections import defaultdict
import math

import numpy as np

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, FitFailure
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, source_hash, write_json
from econ_interp.stage0.behavior.fit import check_spec, cross_validate, fit, folds
from econ_interp.stage0.behavior.recovery import predictions, quadrature_spec
from econ_interp.stage0.freeze import safe_path


AUTHORITY = 'decisions/USER-2026-12-29-fit-recovery-f1.yaml'
GEOMETRIC = {'alpha', 'gamma', 'alpha_gain', 'alpha_loss', 'gamma_gain', 'gamma_loss',
             'loss_aversion', 'noise_scale', 'parameter_scale', 'sensitivity'}
ARITHMETIC = {'position', 'label', 'lapse'}
LIMITS = {'parameter_fraction', 'fit_probability_abs', 'quadrature_probability_abs',
          'near_optimal_mean_loss', 'near_optimal_parameter_fraction'}


def midpoint(spec):
    check_spec(spec)
    result = dict(spec['fixed'])
    for name, (low, high) in spec['bounds'].items():
        if name in GEOMETRIC and low > 0:
            result[name] = math.sqrt(low*high)
        elif name in ARITHMETIC:
            result[name] = (low+high)/2
        else:
            raise Blocked(f'No D74 simulated-agent midpoint for {name}')
    return result


def validate_pilot(rows):
    if not rows or any(row['split'] != 'pilot' for row in rows):
        raise Blocked('D74 recovery and the quadrature selection check use only pilot rows')


def check_agent(design, spec, reference, gates, truth, limits, *, requirement):
    names = spec['bounds']
    if (set(truth) != set(names) | set(spec['fixed'])
            or any(value != truth[key] for key, value in spec['fixed'].items())
            or any(not low <= truth[key] <= high for key, (low, high) in names.items())):
        raise Blocked('Simulated parameters differ from the declared fit bounds')
    target = predictions(design, reference, gates, truth)
    synthetic = [{**row, 'observed_probability': float(p)} for row, p in zip(design, target)]
    try:
        recovered = fit(synthetic, spec, gates, allowed_splits={'pilot'})
    except FitFailure as exc:
        return {'status': 'FAIL', 'requirement': requirement, 'blocking': requirement != 'diagnostic',
                'failures': ['optimizer_failed'], 'evidence': exc.evidence}
    probability_error = float(np.max(abs(predictions(design, spec, gates, recovered['params'])-target)))
    quad_error = float(np.max(abs(predictions(design, spec, gates, truth)-target)))
    near = [attempt['params'] for attempt in recovered['attempts'] if attempt['success']
            and attempt['loss'] is not None and attempt['loss']-recovered['loss'] <= limits['near_optimal_mean_loss']]
    if not near:
        raise Blocked('Recovery optimizer omitted converged attempts')
    truth_boundary = {key: truth[key] for key, ends in names.items() if truth[key] in ends}
    unexpected_boundary = [key for key in recovered['boundary_parameters']
                           if truth_boundary.get(key) != recovered['params'][key]]
    errors = {key: abs(recovered['params'][key]-truth[key])/(high-low)
              for key, (low, high) in names.items()}
    spread = {key: (max(p[key] for p in near)-min(p[key] for p in near))/(high-low)
              for key, (low, high) in names.items()}
    criteria = {'probabilities': probability_error <= limits['fit_probability_abs'],
                'quadrature': quad_error <= limits['quadrature_probability_abs'],
                'parameters': max(errors.values()) <= limits['parameter_fraction'],
                'near_optimal_spread': max(spread.values()) <= limits['near_optimal_parameter_fraction'],
                'boundary': not unexpected_boundary}
    failures = [name for name, passed in criteria.items() if not passed]
    mandatory = {'probabilities'} if requirement == 'predictions' else set(criteria)
    blocking = requirement != 'diagnostic' and bool(mandatory.intersection(failures))
    return {'status': 'FAIL' if failures else 'PASS', 'requirement': requirement, 'blocking': blocking,
            'failures': failures, 'blocking_failures': sorted(mandatory.intersection(failures)) if blocking else [],
            'parameters': recovered['params'], 'parameter_error': errors, 'near_optimal_parameter_spread': spread,
            'fit_probability_max_abs': probability_error, 'quadrature_probability_max_abs': quad_error,
            'boundary_parameters': recovered['boundary_parameters'], 'unexpected_boundary': unexpected_boundary,
            'attempts': recovered['attempts']}


def recovery_checks(rows, specs, gates, limits, observed, selection, *, primary_nodes, verification_nodes):
    validate_pilot(rows)
    if set(limits) != LIMITS or any(type(v) not in {int, float} or not math.isfinite(v) or v <= 0 for v in limits.values()):
        raise Blocked('D74 requires the unchanged complete numerical tolerance block')
    critical = {selection['selected_id'], selection['best_by_family']['ev']}
    development = observed['observed_pilot_train']
    active = set(development)
    if not critical <= active:
        raise Blocked('Selected and EV pilot-plus-train fits are required')
    reports = {}
    for spec in specs:
        key = spec['id']
        design = [{**row, 'observed_probability': .5} for row in rows
                  if row['family'] in spec['domains'] and row['id'] not in spec['excluded_prompt_ids']]
        if not design:
            raise Blocked(f'No pilot menus apply to {key}')
        truth = midpoint(spec)
        variants = {'configured': spec}
        if spec['noise']['kind'] == 'random_parameter':
            if len(spec['noise']['standard_nodes']) != primary_nodes:
                raise Blocked('Configured behavior fit uses a different quadrature order')
            variants['verification'] = quadrature_spec(spec, verification_nodes)
        reference = variants.get('verification', spec)
        requirement = 'full' if key in critical else 'predictions' if key in active else 'diagnostic'
        agents = {'midpoint': truth}
        if key in critical:
            agents.update({name: fits[key]['params'] for name, fits in observed.items()})
        reports[key] = {'n': len(design), 'agents': {
            name: {'truth': values, 'comparisons': {
                order: check_agent(design, variant, reference, gates, values, limits, requirement=requirement)
                for order, variant in variants.items()}}
            for name, values in agents.items()}}
    return reports


def verify_family_selection(rows, specs, gates, selection, saved_cv, mapping, *, nodes):
    from econ_interp.stage0.runner import primary

    validate_pilot(rows)
    ids = {r['id'] for r in primary([r for r in rows if r['family'] == 'gain'], gates)}
    by_family = defaultdict(list)
    checks = {}
    failures = []

    def loss(values):
        relevant = [row for row in values if row['id'] in ids]
        if len(relevant) != len(ids) or {row['id'] for row in relevant} != ids:
            raise Blocked('A candidate lacks the original pilot primary CV predictions')
        result = float(np.mean([row['loss'] for row in relevant]))
        if not math.isfinite(result):
            raise Blocked('Pilot CV loss must be finite')
        return result

    for spec in specs:
        family, key = spec['family'], spec['id']
        is_random = spec['noise']['kind'] == 'random_parameter'
        eligible = family in selection['best_by_family']
        before = loss(saved_cv[key]) if eligible else None
        after = before
        if is_random:
            refit = quadrature_spec(spec, nodes)
            try:
                fit64 = fit(rows, refit, gates, allowed_splits={'pilot'})
                after = loss(cross_validate(rows, refit, gates, mapping)) if eligible else None
                checks[key] = {'status': 'SCORED' if eligible else 'FIT_ONLY_OUTSIDE_FAMILY_SELECTION',
                               'parameters': fit64['params'], 'fit_loss': fit64['loss'],
                               'pilot_cv_before': before, 'pilot_cv_at_64': after}
            except FitFailure as exc:
                checks[key] = {'status': 'FAIL', 'reason': str(exc), 'evidence': exc.evidence}
                if eligible:
                    failures.append(key)
        if eligible:
            by_family[family].append((key, spec['noise']['kind'] != 'contextual', before, after))
    if by_family.keys() != selection['best_by_family'].keys():
        raise Blocked('D74 check must reproduce the registered family inventory')
    changed = {}
    for family, candidates in by_family.items():
        old = min((before, noise, key) for key, noise, before, _ in candidates)[2]
        new = min((after, noise, key) for key, noise, _, after in candidates)[2]
        if old != selection['best_by_family'][family]:
            raise Blocked('Saved pilot CV losses do not reproduce the recorded winner')
        if new != old:
            changed[family] = {'before': old, 'at_64': new}
    status = 'STOP_F2' if changed else 'UNRESOLVED' if failures else 'UNCHANGED'
    return {'status': status, 'verification_nodes': nodes, 'replicated_family_winners': selection['best_by_family'],
            'changed_winners': changed, 'failed_comparisons': failures, 'random_parameter_checks': checks}


def observed_fits(root, directories, specs, selection):
    expected = {spec['id']: spec for spec in specs}
    observed, boundaries = {}, {}
    required = (set(expected), set(selection['best_by_family'].values()))
    for name, directory, splits, keys in zip(('observed_pilot', 'observed_pilot_train'), directories,
                                              ({'pilot'}, {'pilot', 'train'}), required, strict=True):
        path = safe_path(root, f'{directory}/fits.parquet')
        fits = {}
        for value in read_parquet(path):
            key = value['id']
            if key in fits or value['spec'] != expected.get(key) or set(value['fit_splits']) != splits:
                raise Blocked('Observed fit is from the wrong specification or split')
            fits[key] = value
        if set(fits) != keys:
            raise Blocked('The saved fit inventory differs from the declared selected and rival models')
        observed[name] = fits
        boundaries[str(path.relative_to(root))] = {'parameters': {key: value['boundary_parameters']
                                                                for key, value in fits.items()},
                                                   'sha256': file_hash(path)}
    return observed, boundaries


def review_boundaries(root, model, name, boundaries):
    if not any(params for file in boundaries.values() for params in file['parameters'].values()):
        return {'status': 'NOT_REQUIRED'}
    if not (root/name).is_file():
        return {'status': 'MISSING'}
    path = safe_path(root, name)
    review = parse_data(path.read_bytes())
    if (review.get('kind') != 'observed_fit_boundary_review' or review.get('model') != model
            or review.get('observed_sha256') != digest(boundaries) or review.get('decision') != 'ACCEPT'
            or not all(review.get(field) for field in ('reviewed_by', 'reviewed_at', 'rationale'))):
        return {'status': 'STALE_OR_INVALID'}
    return {'status': 'ACCEPTED', 'path': name, 'sha256': file_hash(path)}


def run(root, config, gates):
    from econ_interp.stage0.runner import observations

    rule = parse_data(safe_path(root, AUTHORITY).read_bytes())['instructions']['D74_fit_recovery']
    if (rule.get('option') != 'F1' or set(rule.get('geometric_midpoint', ())) != GEOMETRIC
            or set(rule.get('arithmetic_midpoint', ())) != ARITHMETIC
            or rule.get('verification_nodes') != 64 or rule.get('changed_family_winner') != 'STOP_F2'
            or rule.get('tolerances') != 'behavior.recovery_numerical_tolerances'):
        raise Blocked('D74 package authority differs from the implemented F1 repair')
    policy_path = safe_path(root, 'config/scientific-spec.yaml')
    behavior = parse_data(policy_path.read_bytes())['behavior']
    pilot = parse_data(safe_path(root, config['pilot_config']).read_bytes())
    model = pilot['model']
    dirs = config['fit_directories']
    expected = f'artifacts/job1/{model}'
    review_name = f'decisions/fit-boundary-{model}.yaml'
    if (model not in rule['models'] or dirs != [expected+'/pilot-fit', expected+'/train-fit']
            or config['output'] != expected+'/fit-recovery.json'
            or config.get('boundary_review', review_name) != review_name):
        raise Blocked('D74 recovery must use this model’s original pilot and train fits')
    spec_file = safe_path(root, pilot['specs'])
    specs = read_json(spec_file)
    rows = observations(root, pilot, allowed_splits={'pilot'})
    validate_pilot(rows)
    selection_name = dirs[0]+'/selection.json'
    selection = read_json(safe_path(root, selection_name))
    if (selection['input_sha256'] != digest(rows) or selection['specs_sha256'] != file_hash(spec_file)
            or read_json(safe_path(root, dirs[1]+'/selection.json')) != selection):
        raise Blocked('Saved pilot and train selection provenance differs')
    mapping = folds(rows, pilot['fold_seed'])
    if read_json(safe_path(root, dirs[0]+'/folds.json')) != mapping:
        raise Blocked('D74 pilot folds differ from original family selection')
    observed, boundaries = observed_fits(root, dirs, specs, selection)
    selected_paths = []
    for label, directory in zip(observed, dirs, strict=True):
        name = directory+'/selected.fit.json'
        selected = read_json(safe_path(root, name))
        if selected['id'] != selection['selected_id'] or selected != observed[label][selected['id']]:
            raise Blocked('Selected fit differs from the saved fitted model inventory')
        selected_paths.append(name)
    paths = [AUTHORITY, 'config/gates.yaml', 'config/scientific-spec.yaml', config['pilot_config'], pilot['specs'],
             selection_name, dirs[1]+'/selection.json', dirs[0]+'/folds.json', *boundaries, *selected_paths]
    cvs = {spec['id']: f"{dirs[0]}/{spec['id']}.cv.json" for spec in specs}
    inputs = {path: file_hash(safe_path(root, path)) for path in [*paths, *cvs.values()]}
    identity = digest({'files': inputs, 'config': config, 'source_sha256': source_hash()})
    evidence_path = root/expected/'fit-recovery-f1-numerical.json'
    tolerance = behavior['recovery_numerical_tolerances']
    orders = behavior['random_parameter']['quadrature']
    if orders['verification_nodes'] != rule['verification_nodes']:
        raise Blocked('F1 verification order differs from the declared fit specifications')
    if evidence_path.exists():
        numerical = read_json(evidence_path)
        if numerical['identity'] != identity:
            raise Blocked('Saved F1 numerical evidence belongs to different upstream inputs')
    else:
        selection_check = verify_family_selection(rows, specs, gates, selection,
                                                  {key: read_json(safe_path(root, name)) for key, name in cvs.items()},
                                                  mapping, nodes=orders['verification_nodes'])
        reports = {} if selection_check['status'] == 'STOP_F2' else recovery_checks(
            rows, specs, gates, tolerance, observed, selection, primary_nodes=orders['nodes'],
            verification_nodes=orders['verification_nodes'])
        numerical = {'identity': identity, 'family_selection': selection_check, 'fit_recovery': reports}
        write_json(evidence_path, numerical)
    review = review_boundaries(root, model, review_name, boundaries)
    blocked = [{'fit': key, 'agent': agent, 'order': order, 'failures': comparison.get('blocking_failures', comparison['failures'])}
               for key, report in numerical['fit_recovery'].items() for agent, details in report['agents'].items()
               for order, comparison in details['comparisons'].items() if comparison['blocking']]
    family = numerical['family_selection']['status']
    decision = ('FAIL' if family == 'STOP_F2' or blocked else 'UNRESOLVED'
                if family != 'UNCHANGED' or review['status'] not in {'NOT_REQUIRED', 'ACCEPTED'} else 'PASS')
    result = {'model': model, 'decision': decision, 'method': 'D74_F1', 'thresholds': tolerance,
              'spec_sha256': file_hash(policy_path), 'specs_sha256': digest(specs), 'fit_recovery': numerical['fit_recovery'],
              'family_selection': numerical['family_selection'], 'blocking_failures': blocked,
              'observed_boundaries': boundaries, 'observed_boundaries_sha256': digest(boundaries),
              'boundary_review_status': review['status'], 'boundary_review_required': review['status'] in {'MISSING', 'STALE_OR_INVALID'},
              'boundary_review': {key: review[key] for key in ('path', 'sha256')} if review['status'] == 'ACCEPTED' else None,
              'inputs': {**inputs, str(evidence_path.relative_to(root)): file_hash(evidence_path)}}
    write_json(root/config['output'], result)
    return result

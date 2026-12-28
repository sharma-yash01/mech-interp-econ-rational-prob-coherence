"""Produce the Step 6 validation masks, behavioral intervals and number-geometry draws.

Every selection reads the formal design of eligible development encodings, the
bound Job 1 pair inputs and the selected pilot fit. No response, readout or
activation enters a selection, and no test row is read.
"""
from fractions import Fraction
from pathlib import Path
import re

import numpy as np

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.freeze import safe_path


SELECTION_KEYS = {'model_config', 'collections', 'split_manifest', 'analysis_clusters', 'pair_inputs',
                  'pilot_fit', 'train_fit', 'selections_output'}
PROBE_KEYS = SELECTION_KEYS | {'output'}
# The implemented rule. The spec block must name exactly these choices.
IMPLEMENTED = {
    'rows': 'eligible_gain_binary_train_validation_rows_from_both_label_assignment_collections',
    'masks_split': 'validation',
    'outcomes_used': 'none',
    'dissociation': 'validation_rows_of_the_bound_job1_pair_input_dissociation_set',
    'geometry': {'condition': 'gates.primary_analysis', 'label_assignments': 'both',
                 'payoff_pattern': 'dollar_integer_amounts_in_option_A_line'},
    'behavioral_intervals': {'source': 'selected_pilot_fit_joint_bootstrap',
                             'level_ref': 'behavior.utility_gate.logloss_paired_ci_level',
                             'parameters': {'curvature': 'alpha', 'weighting': 'gamma'}},
    'geometry_draws': {'source': 'selected_pilot_fit_joint_bootstrap', 'parameter': 'alpha',
                       'count_ref': 'bootstrap.descriptive_B', 'order': 'first_draws_by_bootstrap_index'},
}
PAYOFF = re.compile(r'\$(\d+)')


def folder(root, name):
    path = (root/name).resolve()
    if not path.is_relative_to(root) or not path.is_dir():
        raise Blocked(f'Missing or out-of-repository input directory: {name}')
    return path


def rule(policy):
    """The recorded Step 6 selection rule, refused while it is still pending."""
    methods = policy['analysis']['job2']
    if (methods.get('probe_design') != 'frozen_development_targets_v1'
            or 'probe_profiles_and_number_geometry' in methods['pending_study_rules']):
        raise Blocked('Record the Step 6 target, mask and number-geometry rules before building inputs')
    block = methods.get('probe_inputs')
    if not isinstance(block, dict):
        raise Blocked('The Step 6 selection rule is missing from analysis.job2.probe_inputs')
    longshot = block.get('longshot')
    if (not isinstance(longshot, dict) or set(longshot) != {'option', 'outcome_count', 'max_outcome_probability_max'}
            or longshot['option'] != 'a' or longshot['outcome_count'] != 2
            or type(longshot['max_outcome_probability_max']) not in {float, int}
            or not 0 < longshot['max_outcome_probability_max'] < 1):
        raise Blocked('The long-shot rule needs option a, two outcomes and a probability bound in (0, 1)')
    if any(block.get(key) != value for key, value in IMPLEMENTED.items()):
        raise Blocked('analysis.job2.probe_inputs differs from the implemented Step 6 selection rule')
    return block


def eligible(record):
    prompt = record['prompt']
    return prompt['family'] == 'gain' and prompt['formal']['kind'] == 'choice' and len(prompt['labels']) == 2


def option(prompt, role):
    return Lottery.from_dict(prompt['formal']['options'][prompt['label_roles'].index(role)])


def longshot(prompt, settings):
    a = option(prompt, 'a')
    if len(a.outcomes) != settings['outcome_count']:
        return False
    probability, _ = max(a.outcomes, key=lambda outcome: outcome[1])
    return probability <= Fraction(str(settings['max_outcome_probability_max']))


def primary_condition(prompt, primary):
    position = 'first_listed' if prompt['listing_order'][0] == 'a' else 'second_listed'
    return (prompt['template'], prompt['frame'], position) == (primary['template'], primary['frame'], primary['position'])


def payoff_amounts(prompt):
    start, end = prompt['spans']['a']['line']
    amounts = {float(x) for _, x in option(prompt, 'a').outcomes}
    found = [float(m[1]) for m in PAYOFF.finditer(prompt['body'][start:end])]
    if not found or not set(found) <= amounts:
        raise Blocked('Primary-condition option A lacks its declared dollar payoffs')
    return found


def _fits(root, config, gates, block):
    pilot, trained = (folder(root, config[key]) for key in ('pilot_fit', 'train_fit'))
    selection = read_json(pilot/'selection.json')
    selected = selection['selected_id']
    pilot_fit = read_json(pilot/'selected.fit.json')
    fit = read_json(trained/'selected.fit.json')
    if (pilot_fit['id'] != selected or pilot_fit['fit_splits'] != ['pilot'] or fit['id'] != selected
            or set(fit['fit_splits']) != {'pilot', 'train'} or read_json(trained/'selection.json') != selection):
        raise Blocked('Probe selections need the selected pilot fit and its pilot plus train refit')
    family = fit['spec']['family']
    if family not in {'crra', 'rdu'}:
        raise Blocked('Probe profiles are defined for the selected CRRA or RDU gain family only')
    draws = list(read_parquet(pilot/'bootstrap_draws.parquet'))
    if len(draws) != gates['bootstrap']['gate_B'] or [d['id'] for d in draws] != [
            f'{selected}:bootstrap:{i}' for i in range(len(draws))]:
        raise Blocked('Probe selections need every joint pilot bootstrap draw in index order')
    names = block['behavioral_intervals']['parameters']
    profiles = ['curvature', 'weighting'] if family == 'rdu' else ['curvature']
    level = gates['behavior']['utility_gate']['logloss_paired_ci_level']
    tail = (1-level)/2
    intervals = {}
    for profile in profiles:
        name = names[profile]
        values = np.asarray([d['params'][name] for d in draws], dtype=float)
        recorded = selection['parameter_intervals'].get(name)
        if (not np.isfinite(values).all() or recorded is None
                or not np.allclose(np.quantile(values, [tail, 1-tail]), recorded, rtol=0, atol=1e-12)):
            raise Blocked(f'Recorded {name} interval differs from the pilot bootstrap draws')
        intervals[profile] = [float(x) for x in recorded]
    count = gates['bootstrap']['descriptive_B']
    parameter = block['geometry_draws']['parameter']
    if count > len(draws):
        raise Blocked('Fewer joint pilot draws than the descriptive bootstrap requires')
    geometry_draws = [float(d['params'][parameter]) for d in draws[:count]]
    return selection, fit, intervals, geometry_draws


def _dissociation(root, config, spec, fitted_pilot_digest):
    directory = folder(root, config['pair_inputs'])
    manifest = read_json(directory/'inputs.json')
    name = 'dissociation.json'
    if manifest.get('close_call_repair'):
        from econ_interp.stage0.gate_scope import bound_gate

        report, _ = bound_gate(root, spec.name, 'C2.utility_gate')
        if report.decision == 'FAIL' and report.branch_taken == 'ev':
            name = 'dissociation-ev.json'
        elif report.decision != 'PASS' or report.branch_taken != 'utility':
            raise Blocked('Probe dissociation needs the resolved utility-gate branch')
    path = directory/name
    if (manifest.get('status') != 'INPUTS_CONSTRUCTED' or manifest.get('model') != spec.name
            or manifest.get('tokenizer_revision') != spec.tokenizer_revision
            or manifest['files'].get(name) != file_hash(path)
            or manifest['inputs_sha256'].get('splits') != file_hash(safe_path(root, config['split_manifest']))
            or manifest['inputs_sha256'].get('fit') != fitted_pilot_digest):
        raise Blocked('The dissociation set is not the bound Job 1 pair input for this model, split and pilot fit')
    rows = read_json(path)
    if any(r['split'] not in {'pilot', 'train', 'validation'} for r in rows):
        raise Blocked('The dissociation set contains a protected row')
    return {r['id'] for r in rows if r['split'] == 'validation'}, str(path.relative_to(root))


def selections(root, config):
    """Write masks.json, behavioral-intervals.json, geometry-draws.json and their manifest."""
    from econ_mechanistic.shared.study_job2 import _selected_collected

    root = Path(root).resolve()
    if not SELECTION_KEYS <= set(config) or len(config['collections']) != 2:
        raise ValueError('Probe selections need both collections, the pair inputs and both fits')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    block = rule(policy)
    spec = load(safe_path(root, config['model_config']), ModelConfig)
    if ((root/'prereg/frozen.json').exists() and spec.name in policy['coverage']['models']
            or (root/f'prereg/expansion/{spec.name}.json').exists()):
        raise Blocked('Prepare the probe selections before finalizing this model freeze')
    output = (root/config['selections_output']).resolve()
    if output != root/'artifacts/job1'/spec.name/'probe-selections':
        raise Blocked('Probe selections belong in the model-scoped Job 1 artifacts')
    selection, fit, intervals, geometry_draws = _fits(root, config, gates, block)
    validation_dissociation, dissociation_path = _dissociation(root, config, spec, digest(read_json(
        folder(root, config['pilot_fit'])/'selected.fit.json')))
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    clusters = read_json(safe_path(root, config['analysis_clusters']))
    primary = gates['primary_analysis']
    masks = {'dissociation': [], 'longshot': [], 'geometry': []}
    problems = {}
    for record in _selected_collected(root, config['collections'], None, spec).values():
        if not eligible(record):
            continue
        prompt = record['prompt']
        if assignments.get(prompt['problem_id']) != record['split']:
            raise Blocked('A collected row disagrees with the development split manifest')
        if record['split'] != block['masks_split']:
            continue
        problems[record['id']] = prompt['problem_id']
        if record['id'] in validation_dissociation:
            masks['dissociation'].append(record['id'])
        if longshot(prompt, block['longshot']):
            masks['longshot'].append(record['id'])
        if primary_condition(prompt, primary):
            payoff_amounts(prompt)
            masks['geometry'].append(record['id'])
    missing = validation_dissociation - problems.keys()
    if missing:
        raise Blocked(f'{len(missing)} validation dissociation rows are absent from the collected design')
    masks = {key: sorted(ids) for key, ids in masks.items()}
    counts = {key: {'rows': len(ids), 'clusters': len({clusters[problems[i]] for i in ids})} for key, ids in masks.items()}
    files = {'masks.json': masks, 'behavioral-intervals.json': intervals, 'geometry-draws.json': geometry_draws}
    for name, value in files.items():
        path = output/name
        if path.exists() and read_json(path) != value:
            raise Blocked(f'Existing probe selection changed: {name}; use a new output')
    for name, value in files.items():
        write_json(output/name, value)
    inputs = sorted({config['model_config'], config['split_manifest'], config['analysis_clusters'],
                     f"{config['pair_inputs']}/inputs.json", dissociation_path,
                     f"{config['pilot_fit']}/selection.json", f"{config['pilot_fit']}/selected.fit.json",
                     f"{config['pilot_fit']}/bootstrap_draws.parquet", f"{config['train_fit']}/selected.fit.json",
                     *(f'{d}/complete.json' for d in config['collections'])})
    manifest = {'schema_version': 1, 'status': 'PROBE_SELECTIONS_WRITTEN', 'model': spec.name,
                'family': fit['spec']['family'], 'selected_id': selection['selected_id'],
                'rule': block, 'rule_sha256': digest(block), 'outcomes_used': 'none',
                'inputs': {name: file_hash(safe_path(root, name)) for name in inputs},
                'outputs': {name: file_hash(output/name) for name in files}, 'counts': counts,
                'geometry_draws': len(geometry_draws)}
    path = output/'probe-selections.json'
    if path.exists() and read_json(path) != manifest:
        raise Blocked('Existing probe selection manifest changed; use a new output')
    write_json(path, manifest)
    return {'status': manifest['status'], 'manifest': str(path.relative_to(root)), 'counts': counts}


def inputs_config(config):
    """The probe_inputs.prepare configuration derived from one combined Step 6 recipe."""
    if set(config) != PROBE_KEYS:
        raise ValueError('The Step 6 recipe needs exactly: '+', '.join(sorted(PROBE_KEYS)))
    base = config['selections_output']
    return {'model_config': config['model_config'], 'collections': config['collections'],
            'fitted': f"{config['train_fit']}/selected.fit.json", 'split_manifest': config['split_manifest'],
            'analysis_clusters': config['analysis_clusters'], 'masks': f'{base}/masks.json',
            'geometry_draws': f'{base}/geometry-draws.json', 'behavioral_intervals': f'{base}/behavioral-intervals.json',
            'output': config['output']}


def planned_archive(root, design_path, model_config, storage):
    """Step 6 archive size from the bound probe rows, before any GPU is reserved."""
    from econ_interp.shared.cache.estimate import estimate
    from econ_interp.shared.models.registry import boundaries

    root = Path(root).resolve()
    spec = load(safe_path(root, model_config), ModelConfig)
    design = read_json(safe_path(root, design_path))
    if design.get('model') != spec.name or design.get('schema_version') != 1:
        raise Blocked('Probe design is for a different model or schema')
    if storage.get('dtype') != 'bfloat16' or set(storage) != {'shard_bytes', 'metadata_bytes', 'temporary_bytes',
                                                               'io_bytes_per_second', 'dtype'}:
        raise Blocked('Plan the archive with the operator storage settings and bf16 precision')
    rows = list(read_parquet(safe_path(root, design['rows'])))
    report = estimate([len(r['input_ids']) for r in rows],
                      [b.name for b in boundaries(spec.architecture, spec.n_layers, spec.layer_module_path)],
                      spec.d_model, **storage)
    rows_per_shard = storage['shard_bytes'] // (spec.d_model*report['bytes_per_value'])
    if rows_per_shard < 1:
        raise Blocked('A shard cannot hold one residual row at this width')
    shards = sum(-(-length // rows_per_shard) for length in report['sequence_lengths'])*len(report['boundaries'])
    return {**{k: v for k, v in report.items() if k != 'sequence_lengths'}, 'model': spec.name,
            'rows': len(rows), 'design_sha256': file_hash(safe_path(root, design_path)),
            'shard_files': shards, 'record_files': len(rows), 'planning_only': True}

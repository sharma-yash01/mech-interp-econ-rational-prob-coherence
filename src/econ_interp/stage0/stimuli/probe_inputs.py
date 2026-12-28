"""Build the Step 6 development design from verified Job 1 encodings and fits."""
import math
from pathlib import Path
import re

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.freeze import safe_path


def number_features(lottery):
    values = sorted((float(p), float(x)) for p, x in lottery.outcomes)
    if len(values) > 2 or any(x < 0 for p, x in values):
        raise Blocked('Parsed-number baseline requires the registered binary gain domain')
    return [number for p, x in values+[(0., 0.)]*(2-len(values))
            for number in (p, x, math.log1p(x), p*x)]


def format_row(record, spec, fit, annotations, settings):
    prompt = record['prompt']
    encoding = record['encoding']
    roles = prompt['label_roles']
    a, b = (Lottery.from_dict(prompt['formal']['options'][roles.index(role)]) for role in ('a', 'b'))
    family, params = fit['spec']['family'], fit['params']
    cues = ('ev', 'max_payoff', 'min_payoff', 'max_probability', 'probability_of_minimum')
    targets = {name: value(a, name, {}) for name in cues}
    targets['utility'] = value(a, family, params)
    profiles = {'curvature': [value(a, 'crra', {'alpha': alpha}) for alpha in settings['curvature_grid']]}
    if family == 'rdu':
        profiles['weighting'] = [value(a, 'rdu', {**params, 'gamma': gamma}) for gamma in settings['weighting_grid']]
    geometry = []
    if annotations['geometry']:
        start, end = prompt['spans']['a']['line']
        shift = encoding['body_start']+start
        amounts = set(float(x) for _, x in a.outcomes)
        for match in re.finditer(r'\$(\d+)', prompt['body'][start:end]):
            tokens = [i for i, (low, high) in enumerate(encoding['offsets']) if high>low
                      and high>match.start(1)+shift and low<match.end(1)+shift]
            if float(match[1]) not in amounts or not tokens or not set(tokens) <= set(encoding['sites']['a']['numbers']):
                raise Blocked('Declared payoff geometry no longer matches the scored option-A span')
            geometry.append({'positions': tokens, 'amount': float(match[1])})
        if not geometry:
            raise Blocked('No payoff tokens on a declared number-geometry prompt')
    identifier = record['id']
    return {**encoding, 'id': identifier, 'problem_id': prompt['problem_id'], 'prompt_id': identifier,
            'ledger_id': prompt['ledger_id'], 'split': record['split'], 'family': 'gain',
            'model_revision': spec.revision, 'tokenizer_revision': spec.tokenizer_revision,
            'run_id': spec.name+'-job2-development', 'candidate_id': None, 'intervention_id': None,
            'label_ids': [encoding['label_ids'][roles.index(role)] for role in ('a', 'b')], 'targets': targets,
            'profile_values': profiles, 'parsed_numbers': number_features(a)+number_features(b),
            'dissociation': annotations['dissociation'], 'longshot': annotations['longshot'], 'geometry_payoffs': geometry,
            'b_type': 'sure' if len(b.outcomes) == 1 else 'risky', 'cluster_id': annotations['cluster_id']}


def prepare(root, config):
    from econ_mechanistic.shared.study_job2 import _selected_collected

    root = Path(root).resolve()
    required = {'model_config', 'collections', 'fitted', 'split_manifest', 'analysis_clusters', 'masks',
                'geometry_draws', 'behavioral_intervals', 'output'}
    if set(config) != required or len(config['collections']) != 2:
        raise ValueError('Step 6 input design requires both collections and all registered analysis selections')
    spec = load(safe_path(root, config['model_config']), ModelConfig)
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    methods = policy['analysis']['job2']
    if (methods.get('probe_design') != 'frozen_development_targets_v1'
            or 'probe_profiles_and_number_geometry' in methods['pending_study_rules']):
        raise Blocked('Record the Step 6 target, mask and number-geometry rules before building inputs')
    if ((root/'prereg/frozen.json').exists() and spec.name in policy['coverage']['models']
            or (root/f'prereg/expansion/{spec.name}.json').exists()):
        raise Blocked('Prepare the probe inputs before finalizing this model freeze')
    fit = read_json(safe_path(root, config['fitted']))
    if fit['spec']['family'] not in {'crra', 'rdu'} or set(fit['fit_splits']) != {'pilot', 'train'}:
        raise Blocked('Probe targets must use the selected gain-domain development fit')
    masks = read_json(safe_path(root, config['masks']))
    if set(masks) != {'dissociation', 'longshot', 'geometry'} or any(not isinstance(x, list) for x in masks.values()):
        raise ValueError('Use three explicit preregistered validation masks')
    selected = {k: set(v) for k, v in masks.items()}
    intervals = read_json(safe_path(root, config['behavioral_intervals']))
    expected_profiles = {'curvature', 'weighting'} if fit['spec']['family'] == 'rdu' else {'curvature'}
    if set(intervals) != expected_profiles:
        raise Blocked('Incomplete behavioral profile intervals')
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    clusters = read_json(safe_path(root, config['analysis_clusters']))
    approved = _selected_collected(root, config['collections'], None, spec)
    results = []
    for record in approved.values():
        prompt = record['prompt']
        if prompt['family'] != 'gain' or prompt['formal']['kind'] != 'choice' or len(prompt['labels']) != 2:
            continue
        if assignments.get(prompt['problem_id']) != record['split']:
            raise Blocked('Probe encoding disagrees with the development split manifest')
        if any(record['id'] in ids for ids in selected.values()) and record['split'] != 'validation':
            raise Blocked('Probe answer or number-geometry masks contain non-validation rows')
        annotations = {key: record['id'] in ids for key, ids in selected.items()}
        annotations['cluster_id'] = clusters[prompt['problem_id']]
        results.append(format_row(record, spec, fit, annotations, policy['analysis']['probes']))
    if not results or set().union(*selected.values()) - {r['id'] for r in results}:
        raise Blocked('Probe masks reference rows absent from the completed eligible design')
    output = (root/config['output']).resolve()
    if output != root/'artifacts/job1'/spec.name/'probe-inputs':
        raise Blocked('Probe design belongs in the model-scoped Job 1 artifacts')
    rows_path = output/'probe-inputs.parquet'
    if rows_path.exists():
        if list(read_parquet(rows_path)) != results:
            raise Blocked('Existing probe encodings changed')
    else:
        write_parquet(rows_path, results)
    design = {'schema_version': 1, 'model': spec.name, 'rows': rows_path.relative_to(root).as_posix(),
              'behavioral_intervals': intervals, 'analysis_clusters': config['analysis_clusters'],
              'fitted': config['fitted'], 'geometry_draws': config['geometry_draws'],
              'inputs': {name: file_hash(safe_path(root, name)) for name in
                         sorted({config[key] for key in required-{'output', 'collections'}} |
                                {f'{d}/complete.json' for d in config['collections']})}}
    path = output/'probe-design.json'
    if path.exists() and read_json(path) != design:
        raise Blocked('Existing probe design changed')
    write_json(path, design)
    return {'status': 'PROBE_INPUTS_WRITTEN', 'design': str(path.relative_to(root)), 'rows': len(results)}

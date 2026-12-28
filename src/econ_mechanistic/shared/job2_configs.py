"""Write the B300 parity, per-model operator and per-model Job 2 study configurations.

Every value comes from the roster, the model registry, the scientific spec or
the system storage defaults. Writing never overwrites a different file.
"""
from pathlib import Path

import yaml

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes
from econ_interp.stage0.stimuli.generate import derived_seed


ARCHIVE_KEYS = ('shard_bytes', 'metadata_bytes', 'temporary_bytes', 'io_bytes_per_second')


def roster(root):
    """Current cohort. D38's separate Gemma 3 freeze uses its own future recipes."""
    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    return policy['coverage']['models'], []


def resolve(root, model, operator):
    """One model's sealed Job 2 study settings from its approved Job 1 recipes."""
    core, expansion = roster(root)
    if model not in set(core) | set(expansion):
        raise Blocked('The approved roster does not allow Job 2 for this model')
    if set(operator) != {'device', 'seed', 'target_receipt', 'archive'}:
        raise ValueError('Declare device, seed, target receipt and archive settings')
    jobs = root/'job1-config'/('expansion' if model in expansion else '')/model
    pair_inputs = parse_data((jobs/'pair-inputs.yaml').read_bytes())
    analysis = parse_data((jobs/'evaluate.yaml').read_bytes())
    expected = f'artifacts/job1-train-validation/{model}/independent'
    swapped = f'artifacts/label-swap/{model}/train-validation-independent'
    if expected not in analysis['scores'] or swapped not in analysis['swapped_scores']:
        raise Blocked('The evaluation recipe does not use both registered development collections')
    return {'purpose': 'study', 'model': model, 'model_config': pair_inputs['model_config'],
            'device': operator['device'], 'seed': operator['seed'], 'target_receipt': operator['target_receipt'],
            'pairs': f'artifacts/job1/{model}/pairs/pairs.parquet', 'clusters': f'artifacts/job1/{model}/pairs/clusters.json',
            'split_manifest': pair_inputs['split_manifest'], 'stimuli': pair_inputs['stimuli'],
            'swapped_stimuli': pair_inputs['swapped_stimuli'], 'score_directories': [expected, swapped],
            'expansion_freeze': f'prereg/expansion/{model}.json' if model in expansion else None,
            'probe': {'design': f'artifacts/job1/{model}/probe-inputs/probe-design.json', 'archive': operator['archive']}}


def receipt_path(architecture):
    return f'reports/validation/job2-target-{architecture}.json'


def generate(root, output='job2-config'):
    """Return every configuration as {relative path: value}; nothing is written."""
    root = Path(root).resolve()
    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    acceptance = policy['analysis']['job2'].get('target_acceptance') or {}
    if acceptance.get('seed_source') != 'seeds.das.0' or not acceptance.get('reference_models'):
        raise Blocked('Record analysis.job2.target_acceptance before writing B300 configs')
    from econ_mechanistic.shared.target_acceptance import tolerances
    recorded = tolerances(root)
    core, expansion = roster(root)
    specs = {model: load(root/f'config/models/{model}.yaml', ModelConfig) for model in core+expansion}
    needed = {spec.architecture for spec in specs.values()}
    references = acceptance['reference_models']
    if not needed <= references.keys():
        raise Blocked('Record one B300 reference model for every Job 2 architecture: '+', '.join(sorted(needed)))
    configs = {}
    for architecture in sorted(needed):
        model = references[architecture]
        reference = load(root/f'config/models/{model}.yaml', ModelConfig)
        if reference.architecture != architecture:
            raise Blocked(f'{model} is not a reference for architecture {architecture}')
        configs[f'{output}/target-acceptance/{architecture}.yaml'] = {
            'model_config': f'config/models/{model}.yaml', 'device': 'cuda:0', **recorded,
            'seed': policy['seeds']['das'][0], 'output': receipt_path(architecture)}
    defaults = parse_data((root/'config/runtime/system-defaults.yaml').read_bytes())['capture']['recording']
    if defaults['storage_dtype'] != 'bfloat16':
        raise Blocked('Job 2 archives are stored in bf16')
    archive = {**{key: defaults[key] for key in ARCHIVE_KEYS}, 'dtype': 'bfloat16'}
    for model in core+expansion:
        operator = {'device': 'cuda:0',
                    'seed': derived_seed(policy['seeds']['analysis_master'], model, 'job2', 'steps_4_to_6', 0),
                    'target_receipt': receipt_path(specs[model].architecture), 'archive': archive}
        configs[f'{output}/operator/{model}.yaml'] = operator
        configs[f'{output}/{model}.yaml'] = resolve(root, model, operator)
    return configs


def write(root, configs):
    root = Path(root).resolve()
    for name, value in configs.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root):
            raise Blocked('Job 2 configs stay inside the package')
        if path.exists() and parse_data(path.read_bytes()) != value:
            raise Blocked(f'{name} already exists with different settings; use a new file')
    for name, value in configs.items():
        path = root/name
        if not path.exists():
            atomic_bytes(path, yaml.safe_dump(value, sort_keys=False).encode())
    return sorted(configs)

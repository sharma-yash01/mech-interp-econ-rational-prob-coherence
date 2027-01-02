#!/usr/bin/env python3
"""Resolve Step 7 configs or project a verified legacy formal pair archive."""

import argparse
from pathlib import Path
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json, write_parquet
from econ_interp.shared.paths import package_root
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.development_pairs import publish_view
from econ_mechanistic.shared.pre_freeze import snapshot_path


def whole_line_pool(root, model, policy):
    from econ_interp.shared.config import ModelConfig, StimuliConfig, load
    from econ_interp.shared.models.adapters import load_tokenizer
    from econ_interp.stage0.stimuli.pairs import DAS_POOL, DIGIT_RULE, select
    from econ_mechanistic.shared.encoding import encode_pair
    from econ_mechanistic.shared.study_job3 import user_rule

    authority, rule = user_rule(root, policy['analysis']['step7']['whole_line_sites']['authority'],
                                'K1_job3_whole_line_design')
    job2 = parse_data(safe_path(root, f'job2-config/{model}.yaml').read_bytes())
    stage0_path = safe_path(root, f'job1-config/{model}/pairs.yaml')
    stage0 = parse_data(stage0_path.read_bytes())
    snapshot = read_json(safe_path(root, snapshot_path(model)))
    manifest_path = safe_path(root, stage0['pair_input_manifest'])
    manifest = read_json(manifest_path)
    if (snapshot['model'] != model or manifest['model'] != model or
            snapshot['files'].get(stage0['pair_input_manifest']) != file_hash(manifest_path)):
        raise Blocked('K1 requires the original bound pair-input inventory')
    for name in (job2['model_config'], 'config/stimuli.yaml', 'config/gates.yaml'):
        if snapshot['files'].get(name) != file_hash(safe_path(root, name)):
            raise Blocked(f'K1 input changed after the development snapshot: {name}')
    fitted = read_json(safe_path(root, stage0['pilot_fit']))
    if digest(fitted) != manifest['inputs_sha256']['fit']:
        raise Blocked('K1 pilot fit changed')
    sources = [safe_path(root, stage0[key]) for key in ('recipients', 'donors')]
    if any(file_hash(path) != manifest['files'][path.name] for path in sources):
        raise Blocked('K1 formal training inputs changed')
    split_path = safe_path(root, job2['split_manifest'])
    if file_hash(split_path) != manifest['inputs_sha256']['splits']:
        raise Blocked('K1 split manifest changed')
    assignments = read_json(split_path)['assignments']
    recipients, donors = ([r for r in read_json(path) if r['split'] == 'train'
                           and assignments.get(r['problem_id']) == 'train'] for path in sources)
    prompts = {}
    for key in ('stimuli', 'swapped_stimuli'):
        source = root/job2[key]
        design = source/'design_manifest.json'
        if file_hash(design) != manifest['inputs_sha256']['stimuli' if key == 'stimuli' else 'supplement']:
            raise Blocked('K1 formal prompt manifest changed')
        design_record = read_json(design)
        for name in design_record['prompt_files']:
            path = source/name
            if file_hash(path) != design_record['files'][name]:
                raise Blocked('K1 formal prompts changed')
            prompts.update({p['id']: p for p in read_json(path) if assignments.get(p['problem_id']) == 'train'})
    templates = {t.id: t for t in load(root/'config/stimuli.yaml', StimuliConfig).templates}
    spec = load(root/job2['model_config'], ModelConfig)
    tokenizer = load_tokenizer(spec)
    clusters_path = safe_path(root, job2['clusters'])
    if file_hash(clusters_path) != snapshot['files'][job2['clusters']]:
        raise Blocked('K1 dependency clusters changed')
    clusters = read_json(clusters_path)

    def equal_rendered(pair):
        row = encode_pair(pair, prompts, templates, tokenizer, spec, revision=spec.revision,
                          assignments=assignments, clusters=clusters, allowed_splits={'train'})
        return len({len(row[side]['sites']['a']['span']) for side in ('recipient', 'donor', 'counter_label_donor')}) == 1

    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    if (rule['policy'], rule['match_digit_pattern'], rule['count_ref']) != (
            'dedicated_equal_length_pool', True, 'stimuli.das_train_pairs'):
        raise Blocked('K1 whole-line design differs from the bound selector')
    result = select(recipients, donors, fitted, gates, cell=DAS_POOL, count=gates['stimuli']['das_train_pairs'],
                    seed=stage0['seed'], iso_tolerance=stage0['iso_tolerance'],
                    iso_metric=stage0.get('iso_metric', 'raw'), validate_whole_line=equal_rendered)
    output = root/f'artifacts/job1/{model}/pairs/whole-line'
    record = {**{k: v for k, v in result.items() if k != 'pairs'}, 'model': model, 'digit_rule': DIGIT_RULE,
              'inputs': {str(p.relative_to(root)): file_hash(p) for p in
                         (authority, stage0_path, manifest_path, split_path, clusters_path)}}
    if result['status'] != 'CONSTRUCTED':
        write_json(output/'supply.json', record)
        raise Blocked('K1 cannot supply 5,000 rendered equal-length, digit-matched train pairs')
    path = output/'pairs.parquet'
    saved = output/'manifest.json'
    if path.exists():
        from econ_interp.shared.io import read_parquet

        if list(read_parquet(path)) != result['pairs']:
            raise Blocked('Existing K1 inventory differs from the constructed pool')
    elif not saved.exists():
        write_parquet(path, result['pairs'])
    else:
        raise Blocked('Existing K1 manifest has no pair payload')
    binding = {**record, 'sha256': file_hash(path)}
    if saved.exists() and read_json(saved) != binding:
        raise Blocked('Existing K1 manifest differs from the constructed pool')
    if not saved.exists():
        write_json(saved, binding)
    return saved


def four_job_configs(root, model, cohort):
    """Every public per-model config for the two-command route. Paths only; the scripts verify the hashes."""
    from econ_mechanistic.shared.study_job3 import FREEZE_RULES

    job2 = f'job2-config/{model}.yaml'
    before = f'artifacts/job3/{model}/pre-freeze'
    job3 = cohort['job3_inputs'][model]
    return {
        f'job3-config/{model}.four-job.yaml': {
            'purpose': 'study', 'job2': job2, 'execution': {'method': 'cached_batched', 'microbatch': 32},
            'secondary_fits': {'utility_curve': f'artifacts/job1/{model}/train-fit/selected.fit.json',
                               'ev_plus_chance': f'{before}/ev-plus-chance.json'},
            'transfer_pairs': f'{before}/transfer/manifest.json', 'followup_control_authority': FREEZE_RULES},
        f'job3-config/{model}.freeze-assets.yaml': {
            'job2': job2, 'train_fit': f'job1-config/{model}/train-fit.yaml', 'rules': FREEZE_RULES},
        f'job3-config/{model}.stage2a.yaml': {
            **{name: job3[name] for name in ('design', 'heuristics', 'degradation')},
            'profile_scores': cohort['models'][model]['artifacts']['profile_scores'],
            'whole_line_degradation_authority': FREEZE_RULES},
    }


def private_inputs(root, model, ledger_root, storage_policy):
    """The pre-freeze input config names the private ledger bucket, so it stays under the ignored artifacts folder."""
    from econ_interp.shared.storage import StoragePolicy

    policy = parse_data(safe_path(root, storage_policy).read_bytes())
    allowed = StoragePolicy.model_validate(policy)
    if allowed.backend != 's3' or not f'{ledger_root}/'.startswith(f's3://{allowed.bucket}/{allowed.prefix}/'):
        raise Blocked('The ledger must sit under the S3 bucket and prefix named by the storage policy')
    before = f'artifacts/job3/{model}/pre-freeze'
    pools = f'{before}/sources/pairs'
    config = {'job2': f'job2-config/{model}.yaml', 'heuristic_authority': k4_record(model),
              'dissociation_pair_ids': f'{before}/sources/audit-pair-ids.json',
              'degradation': 'job3-config/degradation-pins.json',
              'ledger': f"{ledger_root.rstrip('/')}/{model}", 'storage_policy': policy,
              'value_separating': {'recipients': {split: f'{pools}/{split}.json' for split in ('validation', 'test')},
                                   'ev_plus_chance_fit': f'{before}/ev-plus-chance.json'},
              'transfer': {split: f'{pools}/{split}.json' for split in ('train', 'validation', 'test')}}
    path = root/before/'inputs.yaml'
    publish_config(path, config, check=False)
    return path


def k4_record(model):
    return f'decisions/USER-job3-k4-{model}.yaml'


def publish_config(path, config, *, check):
    if check:
        if not path.is_file() or parse_data(path.read_bytes()) != config:
            raise Blocked(f'Configuration drift: {path}')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and parse_data(path.read_bytes()) != config:
        raise Blocked(f'Refusing to replace an edited configuration: {path}')
    if not path.exists():
        path.write_text(yaml.safe_dump(config, sort_keys=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check', action='store_true')
    actions.add_argument('--write', action='store_true')
    actions.add_argument('--development-view', metavar='MODEL')
    actions.add_argument('--whole-line-pool', metavar='MODEL')
    actions.add_argument('--status', action='store_true')
    actions.add_argument('--freeze-inputs', metavar='MODEL', help='Write the private pre-freeze input config')
    parser.add_argument('--four-job', action='store_true', help='Resolve every public config for the four-job route')
    parser.add_argument('--ledger-root', help='Private s3:// prefix for the one-time ledgers')
    parser.add_argument('--storage-policy', help='Package path of the private storage policy')
    args = parser.parse_args()
    root = package_root()
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    models = policy['coverage']['models']
    if args.status:
        for model in models:
            print(status(root, model))
        return 0
    if args.freeze_inputs:
        if args.freeze_inputs not in models or (root/'prereg/frozen.json').exists():
            raise Blocked('Write the pre-freeze input config for a cohort model before the freeze')
        if not args.ledger_root or not args.storage_policy:
            raise Blocked('--freeze-inputs needs --ledger-root and --storage-policy')
        print(private_inputs(root, args.freeze_inputs, args.ledger_root, args.storage_policy).relative_to(root))
        return 0
    if args.whole_line_pool:
        if args.whole_line_pool not in models or (root/'prereg/frozen.json').exists():
            raise Blocked('K1 pool construction must precede the cohort freeze')
        print(whole_line_pool(root, args.whole_line_pool, policy))
        return 0
    if args.development_view:
        model = args.development_view
        if model not in models:
            raise Blocked('Development export requires a declared Job 2 cohort model')
        config = parse_data(safe_path(root, f'job2-config/{model}.yaml').read_bytes())
        # Backfill reads formal pair designs only. Step 7 itself opens the resulting development view.
        if (root/'prereg/frozen.json').exists():
            raise Blocked('Prepare and bind the development view before the cohort freezes')
        snapshot = read_json(safe_path(root, snapshot_path(model)))
        name = config['pairs']
        source = safe_path(root, name)
        if snapshot.get('model') != model or snapshot['files'].get(name) != file_hash(source):
            raise Blocked('Formal legacy pair archive differs from the recorded Job 2 snapshot')
        print(publish_view(source, model))
        return 0

    cohort = parse_data(safe_path(root, 'job1-config/cohort-freeze.yaml').read_bytes()) if args.four_job else None
    for model in models:
        job2 = f'job2-config/{model}.yaml'
        if parse_data(safe_path(root, job2).read_bytes())['model'] != model:
            raise Blocked('Inherited Job 2 configuration model mismatch')
        configs = (four_job_configs(root, model, cohort) if args.four_job else
                   {f'job3-config/{model}.yaml': {'purpose': 'study', 'job2': job2,
                                                 'execution': {'method': 'serial', 'microbatch': 4}}})
        for name, config in configs.items():
            publish_config(root/name, config, check=args.check)
            print(name)
    return 0


def status(root, model):
    """Name the next step and every missing file. Reads paths and decisions only."""
    from econ_mechanistic.shared.study_job3 import FREEZE_RULES

    job1 = f'artifacts/job1/{model}'
    job2 = f'artifacts/job2/{model}/frozen'
    job3 = f'artifacts/job3/{model}'
    before = f'{job3}/pre-freeze'
    record = root/f'{job3}/step07.evidence.json'
    primary = read_json(record)['result']['decision'] if record.is_file() else None
    alone = primary not in (None, 'PASS')
    family = 'secondary' if alone else 'stage2a'
    stages = {
        'freeze-assets': [f'{job1}/fit-recovery.json', f'{job1}/pairs/whole-line/manifest.json',
                          'job3-config/degradation-pins.json', f'{before}/ev-plus-chance.json',
                          f'{before}/k4-inputs/draft-K4.yaml'],
        'freeze-inputs': [k4_record(model), f'{before}/inputs.yaml', f'{before}/design.json', f'{before}/heuristics.json',
                          f'{before}/transfer/manifest.json'],
        'freeze': [f'job3-config/{model}.four-job.yaml', f'job3-config/{model}.stage2a.yaml', FREEZE_RULES,
                   'prereg/frozen.json', 'decisions/HUMAN-2.json'],
        'through-step7': [f'{job2}/step04.json', f'{job2}/step05.json', f'decisions/HUMAN-3.{model}.json',
                          f'{job3}/step07.evidence.json', f'{job3}/step07-own-choice.json',
                          f'{job3}/step07-secondary-validation.json', f'prereg/secondary-selection/{model}.json'],
        'after-step7': [f'prereg/job4-selection/{model}.json',
                        *([] if alone else [f'decisions/HUMAN-4.{model}.json',
                                            f'{job3}/exploratory-validation-rehearsal/readiness.json']),
                        f'{job3}/confirmation/{family}-completion.json'],
    }
    missing = {step: [name for name in names if not (root/name).is_file()] for step, names in stages.items()}
    rules = root/FREEZE_RULES
    pending = [name for name, rule in parse_data(rules.read_bytes())['instructions'].items()
               if rule['decision'] != 'approved'] if rules.is_file() else []
    step6 = sorted(str(path.relative_to(root)) for path in
                   (root/f'artifacts/job2/{model}').glob('frozen-capture-replay-*/step06-partial.json'))
    return {'model': model, 'next': next((step for step in stages if missing[step]), 'finished'),
            'primary_step7': primary, 'main_winner': None if primary is None else not alone,
            'rules_awaiting_approval': pending, 'step06_progress_files': step6, 'missing_paths': missing}


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Blocked, OSError, ValueError, KeyError) as exc:
        print(f'BLOCKED: {exc}', file=sys.stderr)
        raise SystemExit(2)

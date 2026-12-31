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
    from econ_interp.stage0.stimuli.pairs import DAS_POOL, select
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
    record = {**{k: v for k, v in result.items() if k != 'pairs'}, 'model': model,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument('--check', action='store_true')
    actions.add_argument('--write', action='store_true')
    actions.add_argument('--development-view', metavar='MODEL')
    actions.add_argument('--whole-line-pool', metavar='MODEL')
    args = parser.parse_args()
    root = package_root()
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    models = policy['coverage']['models']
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

    for model in models:
        job2 = f'job2-config/{model}.yaml'
        if parse_data(safe_path(root, job2).read_bytes())['model'] != model:
            raise Blocked('Inherited Job 2 configuration model mismatch')
        path = root/f'job3-config/{model}.yaml'
        config = {'purpose': 'study', 'job2': job2}
        config['execution'] = {'method': 'serial', 'microbatch': 4}
        if args.check:
            if parse_data(safe_path(root, path.relative_to(root)).read_bytes()) != config:
                raise Blocked(f'Step 7 configuration drift: {path}')
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and parse_data(path.read_bytes()) != config:
                raise Blocked(f'Refusing to replace an edited Step 7 configuration: {path}')
            if not path.exists():
                path.write_text(yaml.safe_dump(config, sort_keys=False))
        print(path.relative_to(root))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Blocked, OSError, ValueError, KeyError) as exc:
        print(f'BLOCKED: {exc}', file=sys.stderr)
        raise SystemExit(2)

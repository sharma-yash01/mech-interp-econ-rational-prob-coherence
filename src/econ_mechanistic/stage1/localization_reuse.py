"""Admit pre-freeze Step 4 measurements with matching frozen inputs."""

from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, git_revision, read_json
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.fixed_chance import freeze_bindings, manifest_path
from econ_mechanistic.shared import pre_freeze
from econ_mechanistic.stage1 import screen


def same_files(root, source, frozen, original, paths):
    return all(frozen.get(name) is not None and
               frozen[name] == original.get(old_name) ==
               file_hash(safe_path(root, name)) == file_hash(safe_path(source, old_name))
               for name, old_name in paths)


def reuse(root, config, entry, rule, gates, methods):
    choice = config['step4_reuse']
    model = config['model']
    source = Path(choice['source_root']).resolve()
    frozen = read_json(safe_path(root, 'prereg/frozen.json'))['files']
    authority = 'decisions/USER-2026-12-31-four-job-run.yaml'
    if (frozen.get(authority) != file_hash(safe_path(root, authority))
            or parse_data((root/authority).read_bytes())['instructions']['R3_step4_reuse']['decision'] != 'approved'):
        raise Blocked('Step 4 reuse needs frozen R3 authority')
    folder = source/'artifacts/job2'/model/pre_freeze.NAME
    try:
        if git_revision(source) != choice['source_commit'] or source == root:
            return None
        _, continuation = pre_freeze.verify_continuation(source, folder, model)
        snapshot = read_json(safe_path(source, pre_freeze.snapshot_path(model)))
        old_run = read_json(safe_path(folder, 'run-config.json'))
        old = old_run['config']
        if (old_run.get('pre_freeze_sha256') != file_hash(safe_path(source, pre_freeze.snapshot_path(model)))
                or old['seed'] != config['seed'] or old['model'] != model
                or snapshot['eligibility']['target_branch'] != entry['target_branch']):
            return None
        paths = [(config[key], old[key]) for key in ('pairs', 'model_config', 'clusters', 'split_manifest')]
        paths.extend((f'{config[key]}/design_manifest.json', f'{old[key]}/design_manifest.json')
                     for key in ('stimuli', 'swapped_stimuli'))
        paths.extend((name, name) for name in ('config/stimuli.yaml', 'config/gates.yaml'))
        if 'exploratory_fixed_chance' in methods:
            name = manifest_path(f'artifacts/job1/{model}/pair-inputs/inputs.json')
            paths.extend((name, name) for name in freeze_bindings(
                root, name, model, methods['exploratory_fixed_chance'], splits=('train',)))
        if not same_files(root, source, frozen, snapshot['files'], paths):
            return None
        old_policy = safe_path(source, 'config/scientific-spec.yaml')
        if (file_hash(old_policy) != snapshot['files']['config/scientific-spec.yaml']
                or parse_data(old_policy.read_bytes())['analysis']['job2'] != methods):
            return None
        report = read_json(safe_path(folder, 'step04.json'))
        result = report['result']
        checks = result['scientific_checks']
        if (checks['pre_option_zero_control']['decision'] != 'PASS'
                or any(row['decision'] != 'PASS' for row in checks['D40'].values())):
            return None
    except (Blocked, KeyError, OSError, ValueError):
        return None
    minimum = gates['bottleneck']['full_site_floor']['pass_min']
    sites = screen.deepest_span_block(result['sites'], order=result['order'], count=rule['count'], minimum=minimum)
    reuse_evidence = {'label': 'measured before the freeze', 'capture_commit': choice['source_commit'],
                      'analysis_commit': git_revision(root), 'source_step04_sha256': continuation['files']['step04.json'],
                      'matched_inputs': {name: frozen[name] for name, _ in paths}}
    portable = {name: value for name, value in result.items()
                if name not in {'exploratory_sites_sha256', 'fixed_chance_sha256'}}
    return {**portable, 'candidates': sites, 'decision': 'PASS' if sites else 'UNRESOLVED',
            'branch_taken': 'K2_whole_line_sites' if sites else 'K2_insufficient_whole_line_sites',
            'site_selection': {'count': rule['count'], 'lower_ci95_min': minimum},
            'reuse': reuse_evidence}

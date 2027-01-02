"""Stage pinned damage corpora, recipient files, the EV + chance fit and the draft K4 record."""

import argparse
from fractions import Fraction
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes, file_hash, read_json, read_parquet
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.paths import package_root
from econ_interp.stage0.behavior.decision_values import cell3_check, fit_secondary
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.job3_inputs import degradation_bindings
from econ_mechanistic.shared.study_job3 import FOUR_JOB_AUTHORITY, user_rule
from econ_mechanistic.stage2a.step7 import immutable_json


def grid(rule):
    payoffs = range(0, rule['payoff_max']+1, rule['payoff_step'])
    chances = range(rule['probability_percent_step'], 100, rule['probability_percent_step'])
    return [Lottery.two(Fraction(chance, 100), high, low).as_dict()
            for low in payoffs for high in payoffs if high > low for chance in chances]


def prepare_k4(root, config):
    _, rule = user_rule(root, FOUR_JOB_AUTHORITY, 'R6_heuristic_menus')
    sources = config['recipient_sources']
    if set(sources) != set(rule['source_splits']):
        raise Blocked('Provide separate pilot, train, and validation recipient files')
    model = config['model']
    if not isinstance(model, str) or Path(model).name != model or model in {'.', '..'}:
        raise Blocked('Invalid model name')
    directory = root/'artifacts/job3'/model/'pre-freeze/k4-inputs'
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    rows = []
    for split, name in sorted(sources.items()):
        source = read_json(safe_path(root, name))
        if any(row.get('split') != split or assignments.get(row['problem_id']) != split for row in source):
            raise Blocked('K4 recipient source contains a row from a different split')
        rows.extend(source)
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise Blocked('K4 requires a nonempty inventory of unique recipients')
    recipients, donors = directory/'recipients.json', directory/'grid.json'
    if config['value_target'] not in {'ev', 'utility'}:
        raise Blocked('K4 needs the behavioral branch comparator')
    immutable_json(recipients, sorted(rows, key=lambda row: row['id']))
    immutable_json(donors, grid(rule))
    files = {str(path.relative_to(root)): file_hash(path) for path in (recipients, donors)}
    draft = {'decision': 'pending', 'model': model, 'value_target': config['value_target'],
             'recipients': str(recipients.relative_to(root)), 'donor_grid': str(donors.relative_to(root)),
             'splits': rule['source_splits'], 'files': files,
             'sources': {name: file_hash(safe_path(root, name)) for name in sources.values()}}
    path = directory/'draft-K4.json'
    immutable_json(path, draft)
    # Same content in the decision-record form. Approval means copying it to decisions/ with decision: approved.
    record = {'schema_version': 1, 'record_type': 'user_instruction_amendment', 'checkpoint_approval': False,
              'instructions': {'K4_heuristic_menus': draft}}
    atomic_bytes(directory/'draft-K4.yaml', yaml.safe_dump(record, sort_keys=False).encode())
    return path


def prepare_degradation(root, config):
    """Normalize local exports of the declared revision and split of each corpus."""
    import re

    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    settings = policy['analysis']['degradation']
    if set(config) != {'text', 'arc'}:
        raise Blocked('Declare both pinned corpora')
    datasets = {}
    for key, prefix in (('text', 'text'), ('arc', 'QA')):
        entry = config[key]
        expected = {name: settings[f'{prefix}_{name}'] for name in ('dataset', 'configuration', 'split')}
        if any(entry.get(name) != value for name, value in expected.items()) or not re.fullmatch(
                r'[0-9a-f]{40}', entry['revision']):
            raise Blocked(f'Declare the registered corpus and an exact revision for {key}')
        source = safe_path(root, entry['source'])
        if file_hash(source) != entry['sha256']:
            raise Blocked(f'Corpus export checksum changed for {key}')
        original = read_json(source)
        if not isinstance(original, list) or not original:
            raise Blocked(f'Empty corpus export for {key}')
        fields = ('text',) if key == 'text' else ('id', 'question', 'choices', 'answerKey')
        rows = [{field: row[field] for field in fields} for row in original]
        output = root/f'artifacts/job3/degradation/{entry["revision"]}/{key}.json'
        immutable_json(output, rows)
        datasets[key] = {**expected, 'revision': entry['revision'],
                         'files': {str(output.relative_to(root)): file_hash(output)}}
    path = 'job3-config/degradation-pins.json'
    immutable_json(root/path, {'schema_version': 1, 'datasets': datasets})
    degradation_bindings(root, path, settings)
    return root/path


def prepare_ev_plus_chance(root, config):
    _, rule = user_rule(root, config['authority'], 'job3_ev_plus_chance_fit')
    sources = config['scores']
    if set(sources) != {'pilot', 'train'} or type(config['certainty']) is not bool:
        raise Blocked('EV + chance requires pilot/train choice sources and explicit certainty scope')
    rows = []
    for split, name in sources.items():
        path = safe_path(root, name)
        if config['files'].get(name) != file_hash(path):
            raise Blocked(f'Behavioral source checksum changed: {name}')
        selected = read_json(path)
        if any(row['split'] != split for row in selected):
            raise Blocked('Behavioral source contains a different split')
        rows.extend(selected)
    fit = fit_secondary(rows, bounds=rule['bounds']['with_certainty' if config['certainty'] else 'without_certainty'],
                        certainty=config['certainty'])
    if config.get('comparison') and fit['status'] == 'FIT':
        fit['validation_comparison'] = compare_with_ev(root, config, fit)
    output = (root/'artifacts/job3'/config['model']/'pre-freeze/ev-plus-chance.json').resolve()
    if not output.is_relative_to(root/'artifacts/job3'):
        raise Blocked('EV + chance fit output escapes the model artifact directory')
    immutable_json(output, {**fit, 'model': config['model'], 'inputs': config['files']})
    return output


def compare_with_ev(root, config, fit):
    """Describe validation log loss against the range-scaled EV fit on the same rows. This is not a gate."""
    import numpy as np
    from econ_interp.shared.analysis.bootstrap import interval
    from econ_interp.stage0.behavior.decision_values import logit
    from econ_interp.stage0.stimuli.pairs import predicted_gap

    names = config['comparison']
    for name in names.values():
        if config['files'].get(name) != file_hash(safe_path(root, name)):
            raise Blocked(f'Behavioral source checksum changed: {name}')
    rows = read_json(safe_path(root, names['validation']))
    ev = next(item for item in read_parquet(safe_path(root, names['fits'])) if item['spec']['family'] == 'ev')
    if not rows or any(row['split'] != 'validation' for row in rows):
        raise Blocked('The EV + chance comparison reads validation choices only')
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    target = np.asarray([row['observed_p_a'] for row in rows])

    def loss(values):
        return np.logaddexp(0, values)-target*values

    combined, baseline = (loss(np.asarray(values)) for values in
                          ([logit(row, fit) for row in rows], [predicted_gap(row, ev, gates) for row in rows]))
    stats = interval(combined-baseline, rows, repetitions=gates['bootstrap']['gate_B'], level=.95,
                     seed=policy['seeds']['joint_bootstrap'], stratify=False)
    return {'rows': len(rows), 'ev_plus_chance_log_loss': float(combined.mean()), 'ev_log_loss': float(baseline.mean()),
            'difference': stats['mean'], 'ci95': stats['ci']}


def prepare_model(root, config):
    """Write one model's source files, EV + chance fit and draft K4 record in dependency order."""
    from econ_interp.shared.config import ModelConfig, load
    from econ_interp.shared.models.adapters import load_tokenizer, tokenize
    from econ_interp.stage0.gate_scope import bound_gate
    from econ_interp.stage0.stimuli import freeze_sources

    if set(config) != {'job2', 'train_fit', 'rules'}:
        raise Blocked('Use the generated freeze-asset configuration')
    sub, train = (parse_data(safe_path(root, config[name]).read_bytes()) for name in ('job2', 'train_fit'))
    model = sub['model']
    certainty, evidence = bound_gate(root, model, 'C2.certainty')
    utility, _ = bound_gate(root, model, 'C2.utility_gate')
    if train['model'] != model or certainty.decision != 'PASS' or type(evidence['risky_only']) is not bool:
        raise Blocked('Freeze assets need one model and a decided certainty scope')
    risky_only, branch = evidence['risky_only'], 'utility' if utility.decision == 'PASS' else 'ev'
    condition = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())['primary_analysis']
    spec = load(safe_path(root, sub['model_config']), ModelConfig)
    tokenizer = load_tokenizer(spec)
    directory = root/'artifacts/job3'/model/'pre-freeze/sources'

    def publish(kind, groups):
        paths = {}
        for split, rows in groups.items():
            path = directory/kind/f'{split}.json'
            immutable_json(path, rows)
            paths[split] = str(path.relative_to(root))
        return paths

    def token_length(row):
        return len(tokenize(tokenizer, row, spec, assistant_prefill=None)['sites']['a']['span'])

    k4 = publish('k4', freeze_sources.k4_recipients(root, sub, condition, risky_only=risky_only, token_length=token_length))
    publish('pairs', freeze_sources.pair_recipients(root, model, condition, risky_only=risky_only))
    immutable_json(directory/'audit-pair-ids.json', freeze_sources.audit_pair_ids(root, model, sub['pairs'], branch))
    answers = publish('behavior', freeze_sources.behavior(root, train, risky_only=risky_only))
    fits = f"{train['output']}/fits.parquet"
    fitted = prepare_ev_plus_chance(root, {
        'authority': config['rules'], 'model': model, 'certainty': not risky_only,
        'scores': {split: answers[split] for split in ('pilot', 'train')},
        'comparison': {'validation': answers['validation'], 'fits': fits},
        'files': {name: file_hash(safe_path(root, name)) for name in [*answers.values(), fits]}})
    draft = prepare_k4(root, {'model': model, 'split_manifest': sub['split_manifest'], 'value_target': branch,
                              'recipient_sources': k4})
    result = read_json(fitted)
    return {'model': model, 'branch': branch, 'two_gamble_menus_only': risky_only, 'k4_draft': str(draft.relative_to(root)),
            'ev_plus_chance': result['status'], 'validation_comparison': result.get('validation_comparison')}


def audit_cell3(root, config):
    rows = read_json(safe_path(root, config['cell3_development']))
    fit = read_json(safe_path(root, config['ev_fit']))
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    return cell3_check(rows, fit, gates, seed=config['seed'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {'model': prepare_model, 'k4': prepare_k4, 'degradation': prepare_degradation, 'ev-plus-chance': prepare_ev_plus_chance,
               'audit-cell3': audit_cell3}
    parser.add_argument('action', choices=tuple(actions))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    root = package_root()
    config = parse_data(safe_path(root, args.config).read_bytes())
    print(actions[args.action](root, config))


if __name__ == '__main__':
    try:
        main()
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')

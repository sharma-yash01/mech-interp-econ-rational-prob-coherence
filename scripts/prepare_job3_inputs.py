"""Build the pre-freeze Job 3 formal design artifacts. No model forwards."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.config import ModelConfig, StimuliConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet
from econ_interp.shared.models.adapters import load_tokenizer
from econ_interp.shared.paths import package_root
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.gate_scope import bound_gate
from econ_interp.stage0.stimuli.confounds import UndefinedAudit, audit
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.stimuli.job3_inputs import (arc_prompts, cross_frame_pairs, cues, dataset_files,
                                                   degradation_bindings, heuristic_menus, max_payoff_pairs,
                                                   text_blocks, value_separating_pairs)
from econ_interp.stage0.stimuli.label_swap import verify_supplement
from econ_interp.stage0.stimuli.pair_inputs import dissociation, exact_span_rule
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.shared.study_confirmation import publish_design
from econ_mechanistic.shared.study_job3 import FOUR_JOB_AUTHORITY, FREEZE_RULES, _fits, user_rule
from econ_mechanistic.stage2a.step7 import immutable_json


def transfer_inputs(root, directory, config, model, predict, grid, assignments, files, aligned):
    """Write the transfer pools and return the validation and test pairs for the one sealed inventory."""
    from econ_interp.stage0.stimuli import transfer_pairs

    rules = parse_data(safe_path(root, FREEZE_RULES).read_bytes())['instructions']['job3_transfer_pass']
    sources = config.get('transfer')
    if not sources or set(sources) != set(transfer_pairs.SPLITS):
        raise Blocked('The transfer test needs formal train, validation and test recipients')
    recipients = []
    for split, name in sources.items():
        path = safe_path(root, name)
        rows = read_json(path)
        if any(row['split'] != split or assignments.get(row['problem_id']) != split for row in rows):
            raise Blocked('Transfer recipients differ from their frozen split assignment')
        if split == 'train' and any((row['frame'], row['a_first_sign']) != ('canonical', 1) for row in rows):
            raise Blocked('Transfer training uses the canonical frame with option A first')
        files[name] = file_hash(path)
        recipients.extend(rows)
    built = transfer_pairs.construct(recipients, predict, grid=grid, counts=rules['counts'],
                                     bin_width=rules['matching']['absolute_change_bin_logits'], aligned=aligned)
    record = {'model': model, 'construction': {key: rules[key] for key in ('matching', 'counts')}, 'files': {},
              'reports': {split: item['report'] for split, item in built.items()}}
    for split, item in built.items():
        if not item['report']['selected_per_pool']:
            raise Blocked(f'No matched {split} transfer pairs were found')
        transfer_pairs.check(item['rows'], split)
        path = directory/f'transfer/{split}.json'
        immutable_json(path, item['rows'])
        record['files'][split] = {'path': str(path.relative_to(root)), 'sha256': file_hash(path)}
        files[record['files'][split]['path']] = file_hash(path)
    manifest = directory/'transfer/manifest.json'
    immutable_json(manifest, record)
    files[str(manifest.relative_to(root))] = file_hash(manifest)
    return [*built['validation']['rows'], *built['test']['rows']]


def prepare(root, config):
    from econ_interp.shared.models.adapters import label_ids, wrap

    required = {'job2', 'heuristic_authority', 'dissociation_pair_ids', 'degradation', 'ledger', 'storage_policy'}
    if not required <= config.keys() <= required | {'followup_pairs', 'value_separating', 'transfer'}:
        raise Blocked('Declare Job 3 design, authority, dataset pins, and storage inputs')

    sub = parse_data(safe_path(root, config['job2']).read_bytes())
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
    model = sub['model']
    spec = load(safe_path(root, sub['model_config']), ModelConfig)
    if model != spec.name or model not in policy['coverage']['models']:
        raise Blocked('Job 3 preparation requires a cohort model')
    directory = root/'artifacts/job3'/model/'pre-freeze'
    _, authority = user_rule(root, config['heuristic_authority'], 'K4_heuristic_menus')
    recipients_file, grid_file = authority['recipients'], authority['donor_grid']
    if (authority['model'] != model or authority['value_target'] not in {'ev', 'utility'}
            or any(file_hash(safe_path(root, name)) != authority['files'].get(name)
                   for name in (recipients_file, grid_file))):
        raise Blocked('K4 must bind the authorized value comparator, source pool and donor grid')
    certainty, cert = bound_gate(root, model, 'C2.certainty')
    if certainty.decision != 'PASS':
        raise Blocked('Job 3 inputs need a decided certainty scope')
    utility_gate, _ = bound_gate(root, model, 'C2.utility_gate')
    branch = 'utility' if utility_gate.decision == 'PASS' else 'ev'
    fits, fit_paths = _fits(root, model, branch, risky_only=cert['risky_only'], certainty_hash=certainty.inputs_sha256)
    if authority['value_target'] != branch:
        raise Blocked('K4 comparator differs from the behavioral branch')
    selection_path = root/'artifacts/job1'/model/'train-fit/selection.json'
    priority_id = read_json(selection_path)['best_by_family']['priority']
    priority_fit = next(fit for fit in read_parquet(selection_path.with_name('fits.parquet')) if fit['id'] == priority_id)
    tokenizer = load_tokenizer(spec)
    assignments = read_json(safe_path(root, sub['split_manifest']))['assignments']
    clusters = read_json(safe_path(root, sub['clusters']))
    templates = {t.id: t for t in load(root/'config/stimuli.yaml', StimuliConfig).templates}
    verify_supplement(root/sub['stimuli'], root/sub['swapped_stimuli'])
    prompts, files = {}, {}
    for key in ('stimuli', 'swapped_stimuli'):
        name = f'{sub[key]}/design_manifest.json'
        path = safe_path(root, name)
        files[name] = file_hash(path)
        manifest = read_json(path)
        for entry in manifest['prompt_files']:
            source = safe_path(root, f'{sub[key]}/{entry}')
            if file_hash(source) != manifest['files'][entry]:
                raise Blocked('Stimulus file changed during Job 3 design preparation')
            prompts.update({row['id']: row for row in read_json(source)})

    span_rule = exact_span_rule(policy['pairs'], model)
    exact_splits = span_rule['splits'] if span_rule else ()
    length_limit = gates['stimuli']['confounds']['donor_recipient_token_len_diff_max']

    # D40 uses equal-length pairs on whole-line sites, so every newly built four-job pair must be equal.
    four_job = (root/FOUR_JOB_AUTHORITY).is_file()

    def spans(pair, allowed_splits=frozenset({'validation', 'test'})):
        row = encode_pair(pair, prompts, templates, tokenizer, spec, revision=spec.revision, assignments=assignments,
                          clusters=clusters, allowed_splits=allowed_splits)
        return tuple(len(row[role]['sites']['a']['span']) for role in ('recipient', 'donor'))

    def pair_length(recipient, donor, allowed_splits):
        before, after = spans({'id': recipient['id'], 'recipient': recipient, 'donor_a': donor}, allowed_splits)
        equal = four_job or recipient['split'] in exact_splits
        return after if abs(before-after) <= (0 if equal else length_limit) else None

    def check_pair(recipient, donor):
        return pair_length(recipient, donor, set(authority['splits'])) is not None

    cap = None
    ev_plus_chance = None
    value_rows, transfer_rows = [], []
    donor_grid = read_json(safe_path(root, grid_file))
    if four_job:
        from econ_interp.stage0.behavior.decision_values import logit
        from econ_interp.stage0.stimuli.pairs import predicted_gap

        _, approval = user_rule(root, FOUR_JOB_AUTHORITY, 'R6_heuristic_menus')
        if set(authority['splits']) != set(approval['source_splits']):
            raise Blocked('R6 requires the approved non-test source splits for K4')
        cap = approval['replacements_per_prompt']
        spec_values = config.get('value_separating')
        if not spec_values or set(spec_values['recipients']) != {'validation', 'test'}:
            raise Blocked('R6 requires formal value-separating input pools in both confirmation splits')
        ev_fit_path = safe_path(root, spec_values['ev_plus_chance_fit'])
        combined = read_json(ev_fit_path)
        utility_path = selection_path.with_name('selected.fit.json')
        utility = read_json(utility_path)
        if (combined.get('model') != model or set(combined['fit_splits']) != {'pilot', 'train'}
                or utility['spec']['family'] not in {'crra', 'rdu', 'cpt'}
                or set(utility['fit_splits']) != {'pilot', 'train'}):
            raise Blocked('R6 needs model-specific pilot/train EV + chance and utility-curve fits')

        def ev_plus_chance(menu):
            return logit(menu, combined)

        predictions = {'ev': lambda menu: predicted_gap(menu, fits['ev'], gates),
                       'chance_of_winning': lambda menu: predicted_gap(menu, fits['chance_of_winning'], gates),
                       'utility_curve': lambda menu: predicted_gap(menu, utility, gates),
                       'ev_plus_chance': ev_plus_chance}
        for part, name in spec_values['recipients'].items():
            path = safe_path(root, name)
            menus = read_json(path)
            if any(assignments.get(row['problem_id']) != part for row in menus):
                raise Blocked('Value-separating recipients differ from their frozen split assignment')
            values = value_separating_pairs(menus, donor_grid, predictions, split=part,
                                            minimum_gap=approval['secondary_prediction_gap_min'],
                                            count=approval['secondary_value_pairs_per_split'],
                                            aligned=lambda menu, donor: pair_length(menu, donor, {part}) is not None)
            supply_path = directory/f'value-separating-{part}-supply.json'
            immutable_json(supply_path, {key: value for key, value in values.items() if key != 'rows'})
            if values['shortfall']:
                raise Blocked(f'R6 does not supply the registered number of {part} value-separating pairs')
            value_rows.extend(values['rows'])
            files[name] = file_hash(path)
            files[str(supply_path.relative_to(root))] = file_hash(supply_path)
        for path in (ev_fit_path, utility_path):
            files[str(path.relative_to(root))] = file_hash(path)
        transfer_rows = transfer_inputs(root, directory, config, model, ev_plus_chance, approval, assignments, files,
                                        lambda menu, donor: pair_length(menu, donor, {menu['split']}) is not None)
    heuristic = heuristic_menus(read_json(safe_path(root, recipients_file)), donor_grid,
                               assignments=assignments, value_fit=fits[branch], priority_fit=priority_fit,
                               gates=gates, check_pair=check_pair, source_splits=authority['splits'],
                               risky_only=cert['risky_only'], replacements_per_prompt=cap,
                               ev_plus_chance=ev_plus_chance)
    unique = {row['recipient']['id']: row['recipient'] for row in heuristic['rows']}
    features, template_terms = dissociation(unique.values(), fits[branch], clusters, gates)
    limits = policy['pairs']['confounds']
    try:
        heuristic['confounds'] = audit(features, gates, nuisance_columns=['position', 'label', 'digit_count',
                                         'token_length', *template_terms], cue_columns=limits['single_cues'],
                                         folds=limits['folds'], logistic_parameters=limits['logistic_parameters'],
                                         branch=branch)
    except UndefinedAudit as exc:
        heuristic['confounds'] = {'decision': 'UNRESOLVED', 'reason': str(exc)}

    if heuristic['shortfall'] or heuristic['confounds']['decision'] != 'PASS':
        report = {**heuristic, 'model': model, 'analysis': 'exploratory', 'stage': 'heuristic_design_audit'}
        output = directory/f'exploratory-heuristic-shortfall-{digest(report)[:16]}.json'
        immutable_json(output, report)
        raise Blocked(f'Heuristic diagnostic supply or confounds are unresolved. See {output.relative_to(root)}')

    degradation = config['degradation']
    settings = policy['analysis']['degradation']
    degradation_bindings(root, degradation, settings)
    manifest = read_json(safe_path(root, degradation))
    text_rows = [row for name in dataset_files(manifest['datasets']['text']) for row in read_json(safe_path(root, name))]
    blocks = text_blocks(text_rows, lambda text: tokenizer.encode(text, add_special_tokens=False), settings)

    def arc_labels(body, label):
        try:
            text, _ = wrap(tokenizer, {'body': body}, spec.chat_template, assistant_prefill=None,
                           enable_thinking=spec.enable_thinking)
            return label_ids(tokenizer, [label], spec.leading_space, text)
        except ValueError as exc:
            raise Blocked('ARC-Easy has an invalid single-label continuation') from exc

    arc_count = sum(len(list(arc_prompts(read_json(safe_path(root, name)), arc_labels)))
                    for name in dataset_files(manifest['datasets']['arc']))
    if arc_count == 0:
        raise Blocked('The pinned ARC-Easy input is empty')
    acceptance = {'manifest_sha256': file_hash(safe_path(root, degradation)), 'tokenizer_revision': spec.tokenizer_revision,
                  'wiki_blocks': len(blocks), 'arc_rows': arc_count}
    pair_path = safe_path(root, sub['pairs'])
    pairs = list(read_parquet(pair_path))
    followup_path = config.get('followup_pairs')
    if followup_path:
        files[followup_path] = file_hash(safe_path(root, followup_path))
        followup = read_json(safe_path(root, followup_path))
    else:
        followup = []
    from econ_interp.stage0.stimuli import fixed_chance

    chance_manifest = fixed_chance.manifest_path(f'artifacts/job1/{model}/pair-inputs/inputs.json')
    chance_settings = policy['analysis']['job2'][fixed_chance.NAME]
    for name in fixed_chance.freeze_bindings(root, chance_manifest, model, chance_settings,
                                             splits=('validation', 'test'), require_complete=False):
        files[name] = file_hash(safe_path(root, name))
        if name != str(chance_manifest):
            chance_pairs = read_json(root/name)
            part = Path(name).stem
            if any(pair['recipient']['split'] != part or pair.get('analysis') != 'exploratory'
                   or pair.get('cell') != fixed_chance.NAME
                   or fixed_chance.movement(pair['recipient']['a'], pair['donor_a']) != pair['direction']
                   for pair in chance_pairs):
                raise Blocked('D69 inventory contains an invalid formal pair')
            followup.extend(chance_pairs)
    maximum = [pair for pair in followup if pair['cell'] == 'max_payoff']
    if not maximum:
        if policy['analysis']['stage2a'].get('max_payoff_pairs') != 'largest_maximum_only_change_per_direction_within_existing_gain_and_token_limits':
            raise Blocked('D10 requires the declared maximum-payoff contrast construction method')
        max_dollars = policy['pairs']['donor_construction']['maximum_payoff']['1']
        maximum = max_payoff_pairs(pairs, max_dollars,
                                   lambda recipient, donor: pair_length(recipient, donor, {'validation', 'test'}))
        followup.extend(maximum)
    if not {'validation', 'test'} <= {pair['recipient']['split'] for pair in maximum}:
        raise Blocked('Supply formal D10 maximum-payoff positives for validation and test')
    for pair in maximum:
        before, after = (cues(Lottery.from_dict(option)) for option in (pair['recipient']['a'], pair['donor_a']))
        if before[:2] != after[:2] or before[2] == after[2]:
            raise Blocked('D10 maximum-payoff positives must hold minimum payoff and its probability fixed')
    framed = cross_frame_pairs([row for row in pairs if row['recipient']['split'] in {'test', 'validation'}])
    audit_path = safe_path(root, config['dissociation_pair_ids'])
    design = publish_design(root, directory, model=model, split_manifest=sub['split_manifest'],
                            rows=[*pairs, *framed, *followup, *value_rows, *transfer_rows], prompts=prompts, audit_pair_ids=read_json(audit_path),
                            ledger=config['ledger'], storage_policy=config['storage_policy'], job2=config['job2'],
                            spans=spans if four_job else None)
    for name in (sub['pairs'], sub['split_manifest'], sub['clusters'], sub['model_config'], config['dissociation_pair_ids'],
                 config['heuristic_authority'], recipients_file, grid_file,
                 *(str(path.relative_to(root)) for path in fit_paths)):
        files[name] = file_hash(safe_path(root, name))
    common = {'model': model, 'design_sha256': file_hash(safe_path(root, design)), 'inputs': files}
    immutable_json(directory/'heuristics.json', {**common, **heuristic, 'degradation_acceptance': acceptance})
    immutable_json(directory/'cross-frame.json', {**common, 'rows': framed})
    return {'design': design, 'heuristics': str((directory/'heuristics.json').relative_to(root)),
            'cross_frame': str((directory/'cross-frame.json').relative_to(root)), 'degradation': degradation,
            'heuristic_shortfall': heuristic['shortfall'], 'confounds': heuristic['confounds']['decision']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    args = parser.parse_args()
    try:
        print(prepare(package_root(), parse_data(args.config.read_bytes())))
    except (Blocked, OSError, ValueError, KeyError) as exc:
        sys.exit(f'BLOCKED: {exc}')

"""Design-only inputs for Job 3. No choice readouts are used here."""
from fractions import Fraction
import re

from econ_interp.shared.frames import describe
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.shared.lotteries import Lottery, priority
from econ_interp.stage0.behavior.noise import probability
from econ_interp.stage0.freeze import safe_path


def cues(lottery):
    low = min(x for _, x in lottery.outcomes)
    return low, sum(p for p, x in lottery.outcomes if x == low), max(x for _, x in lottery.outcomes)


CUES = ('min_payoff', 'probability_of_minimum', 'max_payoff')


def stopping_stage(a, b, gates):
    limits = gates['behavior']['priority_heuristic']
    gain = Fraction(str(limits['gain_aspiration_fraction_of_max_gain']))
    chance = Fraction(str(limits['probability_threshold']))
    choice = priority(a, b, gain, chance)
    minimum, p_min, maximum = cues(a)
    other_min, other_p, other_max = cues(b)
    if minimum != other_min and abs(minimum-other_min) >= gain*max(maximum, other_max):
        return CUES[0]
    if p_min != other_p and abs(p_min-other_p) >= chance:
        return CUES[1]
    return CUES[2] if choice != 'tie' else 'tie'


def heuristic_menus(recipients, candidate_lotteries, *, assignments, value_fit, priority_fit,
                    gates, check_pair, source_splits, risky_only, replacements_per_prompt=None, ev_plus_chance=None):
    """Construct diagnostics from an authorized formal pool and a frozen donor grid."""
    if not source_splits or not set(source_splits) <= {'pilot', 'train', 'validation'}:
        raise Blocked('K4 requires an explicit non-test source pool')
    if (priority_fit['spec']['family'] != 'priority' or
            any(set(fit.get('fit_splits', ())) != {'pilot', 'train'} for fit in (value_fit, priority_fit))):
        raise Blocked('Diagnostic predictions require bound pilot/train behavioral fits')
    grid = sorted({Lottery.from_dict(item) for item in candidate_lotteries}, key=lambda item: item.outcomes)
    grid = [(donor, cues(donor)) for donor in grid if len(donor.outcomes) == 2 and cues(donor)[0] >= 0]
    if replacements_per_prompt is not None and (type(replacements_per_prompt) is not int or replacements_per_prompt < 1):
        raise Blocked('K4 replacement cap must be a positive integer')
    rows = []
    for base in sorted(recipients, key=lambda row: row['id']):
        if assignments.get(base['problem_id']) not in source_splits or base['split'] != assignments[base['problem_id']]:
            raise Blocked('Heuristic menu outside its authorized source pool')
        a, b = (Lottery.from_dict(base[role]) for role in ('a', 'b'))
        if (len(a.outcomes) != 2 or len(b.outcomes) > 2 or (risky_only and len(b.outcomes) != 2)
                or min(cues(a)[0], cues(b)[0]) < 0):
            continue
        predictions = [probability(base, f['spec'], f['params'], gates) for f in (value_fit, priority_fit)]
        if (predictions[0]-.5)*(predictions[1]-.5) >= 0:
            continue
        stage = stopping_stage(a, b, gates)
        if ev_plus_chance is not None:
            combined = ev_plus_chance(base)
            tag = ('tie' if combined == 0 else 'priority' if (combined > 0) == (predictions[1] > .5) else 'value')
        base_cues = cues(a)
        candidates = [donor for donor, ref in grid
                      if [key for key, x, y in zip(CUES, base_cues, ref, strict=True) if x != y] == [stage]]
        if replacements_per_prompt is not None:
            candidates.sort(key=lambda donor: digest([base['id'], donor.as_dict(), 'heuristic']))
        count = 0
        for donor in candidates:
            if not check_pair(base, donor.as_dict()):
                continue
            donor_stage = stopping_stage(donor, b, gates)
            rows.append({'id': digest([base['id'], donor.as_dict(), 'heuristic']), 'recipient': base,
                         'donor_a': donor.as_dict(), 'cue': stage, 'stopping_stage': stage,
                         'donor_stopping_stage': donor_stage, 'cue_switching': stage != donor_stage,
                         'value_p_a': predictions[0], 'priority_p_a': predictions[1]})
            if ev_plus_chance is not None:
                rows[-1]['ev_plus_chance_agrees_with'] = tag
            count += 1
            if count == replacements_per_prompt:
                break
    count = len({digest([row['recipient']['a'], row['recipient']['b']]) for row in rows})
    minimum = gates['stimuli']['heuristic_diagnostic_min']
    return {'rows': rows, 'distinct_menus': count, 'required': minimum,
            'shortfall': max(0, minimum-count)}


def value_separating_pairs(recipients, donor_grid, predictions, *, split, minimum_gap, count, aligned):
    """Select formula-only replacements by hash, with equal listing-order quotas."""
    if split not in {'validation', 'test', 'fixture'} or type(count) is not int or count < 2 or count % 2:
        raise Blocked('Value-separating designs require two equal order quotas in a declared split')
    if set(predictions) != {'ev', 'chance_of_winning', 'utility_curve', 'ev_plus_chance'}:
        raise Blocked('Value-separating design requires all four frozen candidate formulas')
    candidates = {order: [] for order in (-1, 1)}
    for recipient in recipients:
        if recipient['split'] != split or recipient['a_first_sign'] not in candidates:
            raise Blocked('Value-separating design has a different split or listing order')
        if any(key in recipient for key in ('logits', 'observed_p_a', 'observed_gap', 'activation')):
            raise Blocked('Value-separating design accepts formal menus only')
        original = {name: fn(recipient) for name, fn in predictions.items()}
        ordered = sorted(((digest(['value-separating', recipient['id'], donor]), donor)
                          for donor in donor_grid if donor != recipient['a']), key=lambda item: item[0])
        for identifier, donor in ordered:
            swapped = {**recipient, 'a': donor}
            changes = {name: fn(swapped)-original[name] for name, fn in predictions.items()}
            if max(changes.values())-min(changes.values()) < minimum_gap or not aligned(recipient, donor):
                continue
            candidates[recipient['a_first_sign']].append({
                'id': identifier, 'cell': 'value_separating', 'recipient': recipient,
                'donor_a': donor, 'donor_problem_id': recipient['problem_id'], 'prediction_changes': changes,
            })
            break
    supply = {str(order): len(rows) for order, rows in candidates.items()}
    selected = []
    for rows in candidates.values():
        selected.extend(sorted(rows, key=lambda row: row['id'])[:count//2])
    return {'split': split, 'supply': supply, 'required': count, 'shortfall': count-len(selected),
            'rows': sorted(selected, key=lambda row: row['id'])}


def cross_frame_pairs(pairs):
    """Bind two equivalent donor presentations to each canonical Cell 1/3 pair."""
    result = []
    for pair in pairs:
        if pair['cell'] not in (1, 3) or pair['recipient']['frame'] != 'canonical':
            continue
        # Canonical percent rendering must represent the formal probability exactly.
        for item in (pair['donor_a'], pair['recipient']['b']):
            lottery = Lottery.from_dict(item)
            percentages = re.findall(r'([\d.]+)%', describe(item, 'canonical'))
            explicit = lottery.outcomes if len(lottery.outcomes) != 2 else lottery.outcomes[:1]
            if [Fraction(p)/100 for p in percentages] != [p for p, _ in explicit]:
                raise Blocked('Canonical frame rounds a cross-frame probability')
        for frame in ('units', 'fraction'):
            result.append({**pair, 'id': digest([pair['id'], frame]),
                           'within_frame_pair_id': pair['id'], 'donor_frame': frame})
    return result


def max_payoff_pairs(pairs, maximum, length_for):
    """D10 positives from the existing held-out and validation recipient designs."""
    recipients = {pair['recipient']['id']: pair['recipient'] for pair in pairs
                  if pair['recipient']['split'] in {'validation', 'test'} and pair['cell'] in (1, 2, 3, 4)}
    selected = []
    for base in sorted(recipients.values(), key=lambda row: row['id']):
        original = Lottery.from_dict(base['a'])
        if len(original.outcomes) != 2:
            continue
        (_, low), (p_high, high) = sorted(original.outcomes, key=lambda outcome: outcome[1])
        if low < 0 or low.denominator != 1 or high.denominator != 1 or high > maximum:
            continue
        for candidates in (range(int(low)+1, int(high)), range(maximum, int(high), -1)):
            for amount in candidates:
                donor = Lottery.two(p_high, amount, low).as_dict()
                length = length_for(base, donor)
                if length is None:
                    continue
                selected.append({'id': digest(['max_payoff', base['id'], donor]), 'cell': 'max_payoff',
                                 'recipient': base, 'donor_a': donor, 'donor_problem_id': base['problem_id'],
                                 'donor_token_length': length})
                break
    return selected


def dataset_files(item):
    files = item['files']
    order = item.get('order', list(files) if len(files) == 1 else [])
    if not isinstance(order, list) or len(order) != len(files) or set(order) != set(files):
        raise Blocked('Degradation shards must declare their dataset order')
    return order


def degradation_bindings(root, manifest_name, settings):
    path = safe_path(root, manifest_name)
    manifest = read_json(path)
    if manifest.get('schema_version') != 1 or set(manifest.get('datasets', {})) != {'text', 'arc'}:
        raise Blocked('Pin both degradation datasets')
    names = {manifest_name}
    for key, prefix in (('text', 'text'), ('arc', 'QA')):
        item = manifest['datasets'][key]
        expected = {name: settings[f'{prefix}_{name}'] for name in ('dataset', 'configuration', 'split')}
        if (any(item.get(k) != v for k, v in expected.items())
                or not re.fullmatch(r'[0-9a-f]{40}', item.get('revision', ''))
                or not item.get('files')):
            raise Blocked(f'Invalid degradation pin for {key}')
        for name in dataset_files(item):
            if file_hash(safe_path(root, name)) != item['files'][name]:
                raise Blocked(f'Degradation content hash mismatch: {name}')
            names.add(name)
    return names


def arc_prompts(rows, label_ids):
    """Yield canonical ARC prompts and verify all labels in the exact prompt context."""
    from string import ascii_uppercase

    for row in rows:
        labels = row['choices']['label']
        choices = row['choices']['text']
        if not 2 <= len(choices) <= 5 or len(set(labels)) != len(choices) or row['answerKey'] not in labels:
            raise Blocked('Invalid ARC-Easy answer mapping')
        letters = ascii_uppercase[:len(choices)]
        body = '\n'.join([row['question'], *(f'{letter}) {choice}' for letter, choice in zip(letters, choices)),
                          'Return only the letter.', 'Answer:'])
        ids = [label_ids(body, label) for label in 'ABCDE']
        if any(len(item) != 1 for item in ids) or len({item[0] for item in ids}) != 5:
            raise Blocked('ARC labels A–E must be distinct single tokens')
        yield {'id': row['id'], 'body': body, 'question_chars': len(row['question']), 'label_ids': [item[0] for item in ids[:len(choices)]],
               'answer': letters[labels.index(row['answerKey'])]}


def text_blocks(rows, tokenize, settings):
    """Use the first complete blocks of the dataset-order WikiText stream."""
    tokens = tokenize('\n\n'.join(row['text'] for row in rows if row['text']))
    size, count = settings['block_tokens'], settings['block_count']
    if len(tokens) < size*count:
        raise Blocked('Pinned WikiText input has too few complete blocks')
    return [tokens[i:i+size] for i in range(0, size*count, size)]


def freeze_bindings(root, *, entry, model, policy, minimum):
    """Return all pre-freeze Job 3 artifacts after checking their closure."""
    if set(entry) != {'design', 'heuristics', 'cross_frame', 'degradation'}:
        raise Blocked('Job 3 freeze needs design, heuristic, cross-frame, and degradation inputs')
    names = set(entry.values())
    design = read_json(safe_path(root, entry['design']))
    if design.get('model') != model or not design.get('ledger', '').startswith('s3://'):
        raise Blocked('Job 3 design requires its model and permanent study ledger namespace')
    for split in ('validation', 'test'):
        if not design['splits'].get(split):
            raise Blocked(f'Job 3 design has no {split} inputs')
        for record in design['splits'][split].values():
            if file_hash(safe_path(root, record['path'])) != record['file_sha256']:
                raise Blocked('Protected design payload differs from its index')
            names.add(record['path'])
    for kind in ('heuristics', 'cross_frame'):
        artifact = read_json(safe_path(root, entry[kind]))
        if (artifact.get('model'), artifact.get('design_sha256')) != (model, file_hash(safe_path(root, entry['design']))):
            raise Blocked(f'Unbound Job 3 {kind} input')
        if not artifact['rows']:
            raise Blocked(f'Empty Job 3 {kind} input')
        for name, sha in artifact['inputs'].items():
            if file_hash(safe_path(root, name)) != sha:
                raise Blocked(f'Job 3 input changed: {name}')
            names.add(name)
        if kind == 'heuristics':
            if (artifact['distinct_menus'] < minimum or artifact['shortfall']
                    or artifact['confounds']['decision'] != 'PASS'):
                raise Blocked('Heuristic diagnostics miss the menu count or confound gates')
            acceptance = artifact.get('degradation_acceptance', {})
            if (acceptance.get('manifest_sha256') != file_hash(safe_path(root, entry['degradation']))
                    or acceptance.get('wiki_blocks') != policy['analysis']['degradation']['block_count']
                    or acceptance.get('arc_rows', 0) < 1
                    or not re.fullmatch(r'[0-9a-f]{40}', acceptance.get('tokenizer_revision', ''))):
                raise Blocked('Degradation files lack the model-specific tokenizer and input checks')
    return names | degradation_bindings(root, entry['degradation'], policy['analysis']['degradation'])

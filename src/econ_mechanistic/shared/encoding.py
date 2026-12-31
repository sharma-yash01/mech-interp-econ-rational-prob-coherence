"""Replay Stage 0 option-A replacements through the collection tokenizer."""
from econ_interp.shared.guards import Blocked
from econ_interp.shared.models.adapters import tokenize
from econ_interp.stage0.stimuli.label_swap import swap_labels
from econ_interp.stage0.stimuli.pair_inputs import option_a_replacements


def encode_pair(pair, prompts, templates, tokenizer, config, *, revision, assignments, clusters,
                allowed_splits, exploratory_sites=False, cross_frame=False):
    """Input prompt index contains both formal label assignments, keyed by ID."""
    binding = pair['recipient']
    problem = binding['problem_id']
    split = assignments[problem]
    if split not in allowed_splits or binding['split'] != split:
        raise Blocked('Pair is outside the authorized split')
    recipient = prompts[binding['formal_prompt_id']]
    if (recipient['problem_id'] != problem or recipient['split'] not in {'unassigned', split}
            or recipient['template'] != binding['template'] or recipient['frame'] != binding['frame']):
        raise Blocked('Pair does not match its formal prompt binding')
    original = prompts[recipient['unswapped_prompt_id']] if recipient.get('label_assignment') == 'swapped' else recipient
    if recipient is not original and recipient != swap_labels(original):
        raise Blocked('Pair uses a changed label-swapped prompt')
    donor_frame = pair.get('donor_frame')
    if donor_frame is None:
        donor_original, donor_swapped = option_a_replacements(recipient, pair['donor_a'], prompts, templates,
                                                              {'patch_pair_id': pair['id']})
    else:
        from econ_interp.stage0.stimuli.job3_inputs import cross_frame_pairs
        from econ_interp.stage0.stimuli.pair_inputs import substitute

        within = {k: v for k, v in pair.items() if k not in {'donor_frame', 'within_frame_pair_id'}}
        within['id'] = pair.get('within_frame_pair_id')
        if not cross_frame or pair not in cross_frame_pairs([within]):
            raise Blocked('Cross-frame donor must bind an equivalent canonical Cell 1 or 3 pair')
        donor_original = substitute(original, 'a', pair['donor_a'], templates[original['template']],
                                    {'patch_pair_id': pair['id'], 'donor_frame': donor_frame},
                                    role_frames={'a': donor_frame})
        donor_swapped = swap_labels(donor_original)
    donor, counter_label_donor = ((donor_original, donor_swapped) if recipient is original else
                                  (donor_swapped, donor_original))
    order = 1 if recipient['listing_order'][0] == 'a' else -1
    if binding['a_first_sign'] != order:
        raise Blocked('Pair listing order changed')
    if 'a_label_sign' in binding:
        roles = recipient['label_roles']
        label = recipient['labels'][roles.index('a')]
        if (binding['a_label_sign'] != (1 if label == min(recipient['labels']) else -1)
                or any(binding[role] != recipient['formal']['options'][roles.index(role)] for role in ('a', 'b'))):
            raise Blocked('Pair menu or counterbalanced label differs from its formal prompt')
    cluster = clusters[problem]

    def encode(prompt, identifier):
        record = tokenize(tokenizer, prompt, config, assistant_prefill=None)
        if exploratory_sites:
            record['exploratory_sites'] = {'b_final': record['sites']['b']['final']}
        if exploratory_sites and order == 1:
            offsets = record['offsets']
            start = record['body_start']
            a_start = start+prompt['spans']['a']['line'][0]
            instruction_end = start+len(prompt['body'].removesuffix('\nAnswer:').rstrip())
            before = [i for i, (lo, hi) in enumerate(offsets) if lo < hi <= a_start]
            last = [i for i, (lo, hi) in enumerate(offsets) if lo < instruction_end <= hi]
            numbers = record['sites']['a']['numbers']
            if not before or not last or not numbers:
                raise Blocked('Exploratory site positions must align to prompt character offsets')
            record['exploratory_sites'].update(before_a=before[-1], answer_instruction_end=last[-1],
                                               a_last_number=numbers[-1])
        roles = prompt['label_roles']
        label_ids = [record['label_ids'][roles.index(role)] for role in ('a', 'b')]
        return {**record, 'label_ids': label_ids, 'id': identifier, 'split': split, 'problem_id': problem,
                'cluster_id': cluster, 'b_type': binding['b_type'], 'model_revision': revision}

    return {**pair, 'recipient': encode(recipient, binding['id']), 'donor': encode(donor, donor['id']),
            'counter_label_donor': encode(counter_label_donor, counter_label_donor['id']),
            'cluster_id': cluster, 'b_type': binding['b_type'], 'a_first_sign': order,
            'template': binding['template'], 'frame': binding['frame']}

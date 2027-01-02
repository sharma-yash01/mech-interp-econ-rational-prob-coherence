"""Unrelated-corpus checks at the exact frozen layers and intervention strength."""
from bisect import bisect_right
from itertools import accumulate
import math

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json
from econ_interp.shared.models.adapters import label_ids, wrap
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.job3_inputs import arc_prompts, dataset_files, degradation_bindings, text_blocks
from econ_mechanistic.shared.interventions import pyvene_apply
from econ_mechanistic.stage2a.step7 import immutable_json, stable_seed


def donor_indices(groups, seed):
    """A seeded donor order with disjoint source documents or questions."""
    order = np.random.default_rng(seed).permutation(len(groups)).tolist()
    donors = {}
    for index, recipient in enumerate(order):
        donor = next((candidate for candidate in [*order[index+1:], *order[:index]]
                      if not (groups[recipient] & groups[candidate])), None)
        if donor is None:
            raise Blocked('Degradation corpus has no unrelated donor for a declared stimulus')
        donors[recipient] = donor
    return [donors[index] for index in range(len(groups))]


def load_assets(root, name, settings, tokenizer, spec, files):
    expected = degradation_bindings(root, name, settings)
    from econ_interp.shared.io import file_hash
    if any(files.get(item) != file_hash(safe_path(root, item)) for item in expected):
        raise Blocked('Degradation inputs differ from the freeze')
    manifest = read_json(root/name)

    def rows(kind):
        return [row for part in dataset_files(manifest['datasets'][kind]) for row in read_json(root/part)]

    documents = [row['text'] for row in rows('text') if row['text']]
    stream = '\n\n'.join(documents)
    encoding = tokenizer(stream, add_special_tokens=False, return_offsets_mapping=True)
    texts = text_blocks([{'text': text} for text in documents],
                        lambda text: tokenizer.encode(text, add_special_tokens=False), settings)
    starts = [0, *accumulate(len(doc) + 2 for doc in documents)]
    width = settings['block_tokens']
    offsets = encoding['offset_mapping']
    if encoding['input_ids'][:width*len(texts)] != [token for block in texts for token in block]:
        raise Blocked('WikiText offsets and frozen block tokenization differ')
    document_groups = []
    for i in range(len(texts)):
        block = offsets[i*width:(i+1)*width]
        first = bisect_right(starts, min(start for start, _ in block)) - 1
        last = bisect_right(starts, max(stop for _, stop in block)-1) - 1
        document_groups.append(set(range(first, last+1)))

    def rendered(body):
        return wrap(tokenizer, {'body': body}, spec.chat_template, assistant_prefill=None,
                    enable_thinking=spec.enable_thinking)

    questions = list(arc_prompts(rows('arc'), lambda body, label: label_ids(
        tokenizer, [label], spec.leading_space, rendered(body)[0])))
    if not questions or len({q['id'] for q in questions}) != len(questions):
        raise Blocked('ARC-Easy requires a nonempty unique question inventory')
    for row in questions:
        # Chat prompts drop the trailing answer cue, so take the body offset from the renderer.
        text, start = rendered(row['body'])
        row['input_ids'] = tokenizer.encode(text, add_special_tokens=False)
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded['input_ids'] != row['input_ids']:
            raise Blocked('ARC-Easy offsets and prompt tokenization differ')
        # The question line ends before the answer labels.
        row['question_positions'] = [i for i, (lo, hi) in enumerate(encoded['offset_mapping'])
                                     if start <= lo < hi <= start+row['question_chars']]
    return texts, document_groups, questions


class Degradation:
    def __init__(self, model, corpus, settings, gates, seed, output, binding):
        self.model, self.corpus, self.gates, self.output = model, corpus, gates, output
        self.seed, self.settings, self.binding = seed, settings, binding
        texts, groups, questions = corpus
        self.text_donors = donor_indices(groups, stable_seed(seed, 'wikitext'))
        self.arc_donors = donor_indices([{row['id']} for row in questions], stable_seed(seed, 'arc'))

    def _inputs(self, ids):
        device = next(self.model.parameters()).device
        values = torch.tensor([ids], dtype=torch.long, device=device)
        return {'input_ids': values, 'attention_mask': torch.ones_like(values), 'use_cache': False}

    @torch.no_grad()
    def _logits(self, recipient, indices, layers, instrument, donor=None, donor_positions=None):
        from pyvene import CollectIntervention

        inputs = self._inputs(recipient)
        if donor is None:
            return self.model(**inputs).logits[0].float()
        source_count = len(donor_positions)
        if not indices or len(indices) != source_count or not layers:
            raise Blocked('Degradation transfer requires aligned nonempty positions and layers')
        def spec(layer, operation):
            return {'component': layer+'.output', 'unit': 'pos', 'max_number_of_units': source_count,
                    'intervention': operation}

        observed = pyvene_apply(self.model, [spec(layer, CollectIntervention(keep_last_dim=True)) for layer in layers],
                                self._inputs(donor), locations={'sources->base': (None, [[donor_positions] for _ in layers])})
        sources = observed.collected_activations
        if len(sources) != len(layers):
            raise Blocked('Degradation donor capture missed a frozen layer')
        calls = []

        def replace(base, source, **_):
            if base.shape != source.shape:
                raise Blocked('Degradation replacement shape mismatch')
            calls.append(True)
            return source if instrument is None else instrument(base.float(), source.float()).to(base.dtype)

        transferred = pyvene_apply(self.model, [spec(layer, replace) for layer in layers], inputs,
                                   locations={'sources->base': (None, [[indices] for _ in layers])},
                                   sources=sources)
        if len(calls) != len(layers):
            raise Blocked('Degradation transfer missed a frozen layer')
        return transferred.intervened_outputs.logits[0].float()

    def evaluate(self, layers=(), instrument=None):
        texts, _, questions = self.corpus
        if layers:
            weights = next(self.model.parameters())
            estimate = len(layers)*(self.settings['block_tokens']-1)*self.model.config.hidden_size*weights.element_size()
            print(f'Stage 2a degradation donor capture estimate: {estimate} bytes', flush=True)
            immutable_json(self.output/f'degradation-estimate-{digest(list(layers))[:16]}.json',
                           {'bytes_per_example': estimate, 'layers': list(layers)})
        nll, tokens = 0., 0
        for i, text in enumerate(texts):
            positions = list(range(len(text)-1))
            donor = texts[self.text_donors[i]] if layers else None
            logits = self._logits(text, positions, layers, instrument, donor, positions)
            labels = torch.tensor(text[1:], device=logits.device)
            nll += float(cross_entropy(logits[:-1], labels, reduction='sum'))
            tokens += len(positions)
        correct = 0
        for i, question in enumerate(questions):
            ids = question['input_ids']
            donor = questions[self.arc_donors[i]]['input_ids'] if layers else None
            logits = self._logits(ids, [len(ids)-1], layers, instrument, donor,
                                  [len(donor)-1] if donor is not None else None)
            allowed = logits[-1, question['label_ids']]
            correct += int(int(allowed.argmax()) == ord(question['answer'])-ord('A'))
        if not math.isfinite(nll):
            raise Blocked('Nonfinite degradation likelihood')
        return {'mean_nll': nll/tokens, 'arc_accuracy': correct/len(questions),
                'wiki_tokens': tokens, 'arc_questions': len(questions)}

    def evaluate_spans(self, span, layers=(), instrument=None):
        """Patch equal-length spans, as the whole-line sites do. Score only text that a span can affect."""
        texts, _, questions = self.corpus
        nll, tokens = 0., 0
        for i, text in enumerate(texts):
            if not 0 < span < len(text):
                raise Blocked('The whole-line damage span does not fit the text blocks')
            start = stable_seed(self.seed, 'whole-line-span', i) % (len(text)-span)
            positions = list(range(start, start+span))
            donor = texts[self.text_donors[i]] if layers else None
            logits = self._logits(text, positions, layers, instrument, donor, positions)
            labels = torch.tensor(text[start+1:], device=logits.device)
            nll += float(cross_entropy(logits[start:-1], labels, reduction='sum'))
            tokens += len(labels)
        correct, short = 0, 0
        for i, question in enumerate(questions):
            other = questions[self.arc_donors[i]]
            length = min(span, len(question['question_positions']), len(other['question_positions']))
            if length == 0:
                raise Blocked('An ARC-Easy question has no span that ends before its labels')
            short += length < span
            logits = self._logits(question['input_ids'], question['question_positions'][-length:], layers, instrument,
                                  other['input_ids'] if layers else None, other['question_positions'][-length:])
            allowed = logits[-1, question['label_ids']]
            correct += int(int(allowed.argmax()) == ord(question['answer'])-ord('A'))
        if not math.isfinite(nll):
            raise Blocked('Nonfinite degradation likelihood')
        return {'mean_nll': nll/tokens, 'arc_accuracy': correct/len(questions), 'wiki_tokens': tokens,
                'arc_questions': len(questions), 'span_tokens': span, 'arc_shorter_spans': short}

    def corpus_check(self, key, layers, instrument, *, span=None):
        """Reuse a verified external-corpus result for identical intervention semantics."""
        record = {'binding': self.binding, 'instrument': key, 'layers': list(layers),
                  'text_donors': digest(self.text_donors), 'arc_donors': digest(self.arc_donors),
                  **({'placement': 'equal_length_spans', 'span_tokens': span} if span is not None else {})}
        path = self.output/f'degradation-corpus-{digest(record)[:16]}.json'
        if path.exists():
            previous = read_json(path)
            if previous['identity'] != record:
                raise Blocked('Degradation receipt identity changed')
            return previous['result']
        result = self.evaluate(layers, instrument) if span is None else self.evaluate_spans(span, layers, instrument)
        immutable_json(path, {'identity': record, 'result': result})
        return result


def combine(existing, added):
    """Both placements must pass. Neither one replaces the other."""
    states = {existing['decision'], added['decision']}
    return {**existing, 'decision': 'FAIL' if 'FAIL' in states else 'PASS' if states == {'PASS'} else 'UNRESOLVED',
            'existing_placement_decision': existing['decision'], 'whole_line_placement': added}


def judge(clean, patched, masses, limits):
    if not masses or any(mass is None or not math.isfinite(mass) or not 0 <= mass <= 1 for mass in masses):
        return {'decision': 'UNRESOLVED', 'reason': 'missing_valid_label_mass'}
    increase = float(np.expm1(patched['mean_nll']-clean['mean_nll']))
    drop = (clean['arc_accuracy']-patched['arc_accuracy'])*100
    minimum = float(min(masses))
    passed = (minimum >= limits['valid_label_mass_min'] and increase <= limits['ppl_rel_increase_max']
              and drop <= limits['arc_easy_drop_max_pts'])
    return {'decision': 'PASS' if passed else 'FAIL', 'valid_label_mass': minimum,
            'mean_valid_label_mass': float(np.mean(masses)), 'ppl_relative_increase': increase,
            'arc_drop_points': drop, 'baseline': clean, 'patched': patched}

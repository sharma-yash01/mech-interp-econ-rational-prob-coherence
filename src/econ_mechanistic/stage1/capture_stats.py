"""Exploratory summaries measured during the single Step 6 forward pass."""
from dataclasses import dataclass

import torch

from econ_interp.shared.cache.cache import Capture
from econ_interp.shared.guards import Blocked


POSITION_TYPES = ('a_span', 'answer_position', 'a_final', 'a_last_number', 'b_final',
                  'before_a', 'answer_instruction_end')
ATTENTION_GROUPS = ('a_numbers', 'a_other', 'b_numbers', 'b_other', 'rest')
# Index order for the per-layer quality counters.
QUALITY = ('nan_vectors', 'infinite_vectors', 'zero_vectors')


def saved_positions(row, scope):
    if scope != 'd76':
        raise Blocked('Expected the D76 development position scope')
    a, b = (row['sites'][option] for option in ('a', 'b'))
    roles = {'a_span': a['span'], 'answer_position': [row['answer_position']], 'a_final': [a['final']],
             'a_last_number': a['numbers'][-1:], 'b_final': [b['final']]}
    for role in ('before_a', 'answer_instruction_end'):
        roles[role] = [row['exploratory_sites'][role]]
    if any(not tokens for tokens in roles.values()):
        raise Blocked('Missing D76 token positions')
    unique = sorted({token for indices in roles.values() for token in indices})
    if unique[0] < 0 or unique[-1] >= len(row['input_ids']):
        raise Blocked('D76 position outside the encoded prompt')
    return unique, roles


def attention_groups(row):
    groups = []
    for option in ('a', 'b'):
        site = row['sites'][option]
        numbers = set(site['numbers'])
        span = set(site['span'])
        if not numbers <= span:
            raise Blocked('Number tokens must lie inside the option span')
        groups.extend([sorted(numbers), sorted(span-numbers)])
    # A tokenizer can straddle a boundary. Refuse an ambiguous partition.
    used = set().union(*groups)
    if sum(map(len, groups)) != len(used):
        raise Blocked('Option token spans overlap in the attention partition')
    return [*groups, sorted(set(range(len(row['input_ids'])))-used)]


@dataclass(frozen=True)
class CaptureShape:
    width: int
    boundaries: tuple
    outputs: tuple
    attention_heads: int

    @classmethod
    def from_model(cls, model, boundaries):
        return cls(model.config.hidden_size, tuple(boundaries),
                   tuple(b.name for b in boundaries if b.name.endswith('.output')),
                   model.config.num_attention_heads)

    def tensors(self, length, positions, attention):
        sizes = {'residual': ('BF16', (len(self.outputs), positions, self.width)),
                 'token_norm': ('F32', (len(self.boundaries), length)),
                 'saved_absmax': ('F32', (len(self.outputs), positions)),
                 'quality': ('I64', (len(self.outputs), len(QUALITY))),
                 'top_token_ids': ('I64', (20,)),
                 'top_logits': ('F32', (20,)),
                 'top_probabilities': ('F32', (20,))}
        if attention:
            sizes['answer_attention'] = ('F32', (len(self.outputs), self.attention_heads, len(ATTENTION_GROUPS)))
        return sizes


class InvalidCapture(Blocked):
    def __init__(self, prompt_id, boundary, quality):
        self.prompt_id, self.boundary, self.quality = prompt_id, boundary, quality
        super().__init__(f'Non-finite Step 6 capture at {prompt_id} / {boundary}')


class PromptStats:
    def __init__(self, row, shape, scope):
        self.row, self.shape = row, shape
        self.positions, self.roles = saved_positions(row, scope)
        self.residual, self.norms, self.maxima, self.quality = {}, {}, {}, {}

    def write(self, boundary, tensor):
        name = boundary.name
        if tensor.shape != (1, len(self.row['input_ids']), self.shape.width) or name in self.norms:
            raise Blocked('Unexpected or repeated capture boundary')
        values = tensor[0]
        norms = torch.linalg.vector_norm(values, dim=-1, dtype=torch.float32)
        # Full-token norms cover discarded positions too.
        norms_cpu = norms.cpu()
        if not torch.isfinite(norms_cpu).all():
            quality = {'nan_vectors': int(values.isnan().any(-1).sum()),
                       'infinite_vectors': int(values.isinf().any(-1).sum()),
                       'nonfinite_norms': int((~torch.isfinite(norms_cpu)).sum())}
            raise InvalidCapture(self.row['id'], name, quality)
        self.norms[name] = norms_cpu
        if name in self.shape.outputs:
            if values.dtype != torch.bfloat16:
                raise Blocked('D76 capture requires exact bfloat16 layer outputs')
            selected = values[self.positions]
            self.residual[name] = selected.cpu().contiguous()
            self.maxima[name] = selected.abs().amax(dim=-1).float().cpu()
            self.quality[name] = torch.tensor([0, 0, int((norms_cpu == 0).sum())], dtype=torch.int64)

    @torch.inference_mode()
    def measure(self, kernel, *, attention):
        row, shape = self.row, self.shape
        with Capture(kernel.model, shape.boundaries, self):
            result = kernel.model(**kernel.inputs(row), output_attentions=attention, return_dict=True)
        if set(self.norms) != {b.name for b in shape.boundaries}:
            raise Blocked('Incomplete Step 6 hooks')
        logits = result.logits[0, row['answer_position']].float()
        if not torch.isfinite(logits).all():
            raise InvalidCapture(row['id'], 'readout.logits', {})
        probs = logits.softmax(-1)
        a, b = row['label_ids']
        labels = logits[[a, b]]
        choice = {'gap': float(labels[0]-labels[1]), 'label_logits': labels.tolist(),
                  'label_mass': float(probs[[a, b]].sum()), 'p_a': float(labels.softmax(-1)[0])}
        if row.get('job1_gap') is not None:
            choice['job1_gap'] = row['job1_gap']
            choice['gap_difference'] = choice['gap']-row['job1_gap']
        top = logits.topk(20)
        tensors = {'residual': torch.stack([self.residual[b] for b in shape.outputs]),
                   'token_norm': torch.stack([self.norms[b.name] for b in shape.boundaries]),
                   'saved_absmax': torch.stack([self.maxima[b] for b in shape.outputs]),
                   'quality': torch.stack([self.quality[b] for b in shape.outputs]),
                   'top_token_ids': top.indices.cpu(), 'top_logits': top.values.cpu(),
                   'top_probabilities': probs[top.indices].cpu()}
        if attention:
            groups = attention_groups(row)
            if result.attentions is None or len(result.attentions) != len(shape.outputs):
                raise Blocked('Eager attention did not return every layer')
            shares = []
            for weights in result.attentions:
                answer = weights[0, :, row['answer_position'], :].float()
                if answer.shape != (shape.attention_heads, len(row['input_ids'])):
                    raise Blocked('Unexpected answer attention shape')
                if not torch.isfinite(answer).all():
                    raise InvalidCapture(row['id'], 'answer_attention', {})
                shares.append(torch.stack([answer[:, group].sum(-1) for group in groups], dim=-1))
            tensors['answer_attention'] = torch.stack(shares).cpu()
        return tensors, choice


class Moments:
    """Population variance and a mergeable count, mean and sum of squared deviations."""
    def __init__(self, shape):
        size = (len(shape.outputs), len(POSITION_TYPES), shape.width)
        self.count = torch.zeros(size[:-1], dtype=torch.int64)
        self.mean = torch.zeros(size, dtype=torch.float64)
        self.m2 = torch.zeros_like(self.mean)

    def add(self, count, mean, variance):
        count = count.long()
        total = self.count+count
        fraction = (count.double()/total.clamp_min(1)).unsqueeze(-1)
        delta = mean.double()-self.mean
        self.mean += delta*fraction
        self.m2 += variance.double()*count.unsqueeze(-1) + delta.square()*self.count.unsqueeze(-1)*fraction
        self.count = total

    def summarize(self, prompts):
        for index, role in enumerate(POSITION_TYPES):
            selected = [(residual, [positions.index(token) for token in roles[role]])
                        for residual, positions, roles in prompts]
            count = sum(len(indices) for _, indices in selected)
            self.count[:, index] = count
            for start in range(0, len(self.count), 4):
                block = slice(start, start+4)
                values = torch.cat([item[block, indices] for item, indices in selected], dim=1).double()
                variance, mean = torch.var_mean(values, dim=1, correction=0)
                self.mean[block, index] = mean
                self.m2[block, index] = variance*count

    def tensors(self):
        return {'count': self.count, 'mean': self.mean, 'variance': self.m2/self.count.clamp_min(1).unsqueeze(-1)}

"""Same-model live residual interventions with scoped hooks and label readout.

Encoded positions must come from the existing character-offset tokenizer adapter.
This kernel does not choose sites or grant stage access.
"""
from contextlib import contextmanager
from dataclasses import dataclass
import torch

from econ_interp.shared.guards import Blocked


@dataclass(frozen=True)
class Site:
    module: str
    role: str  # a_final, a_span, answer_position


def positions(encoded, role):
    if role == 'answer_position':
        return [encoded['answer_position']]
    if role == 'a_final':
        return [encoded['sites']['a']['final']]
    if role == 'a_span':
        return list(encoded['sites']['a']['span'])
    raise ValueError('Unknown residual site role')


def tensor(output):
    result = output[0] if isinstance(output, tuple) else output
    if not isinstance(result, torch.Tensor) or result.ndim != 3:
        raise ValueError('Expected batch/token/width residual tensor')
    return result


@contextmanager
def hook(module, function):
    handle = module.register_forward_hook(function)
    try:
        yield
    finally:
        handle.remove()


class LiveInterventions:
    def __init__(self, model, revision, *, fixture=False, authorize=None):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Interventions require an eval-mode frozen language model')
        self.model, self.revision = model, revision
        self.fixture, self.authorize = fixture, authorize

    def check(self, records):
        for row in records:
            if row.get('model_revision') != self.revision:
                raise Blocked('Cross-model/revision intervention input')
            if self.fixture:
                if row.get('split') != 'fixture':
                    raise Blocked('Fixture kernel refuses study records')
            elif self.authorize is None:
                raise Blocked('Live study kernel requires a stage authorization validator')
            else:
                self.authorize(row)
                if row.get('split') == 'test':
                    from econ_mechanistic.shared.measurements import require_unit
                    require_unit(row, self.revision)
            if len(row['label_ids']) != 2 or len(set(row['label_ids'])) != 2:
                raise ValueError('Two distinct verified label tokens required')
            if not 0 <= row['answer_position'] < len(row['input_ids']):
                raise ValueError('Answer position outside encoded input')

    def forward(self, row):
        device = next(self.model.parameters()).device
        ids = torch.tensor([row['input_ids']], dtype=torch.long, device=device)
        return self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits

    def readout(self, logits, row):
        full = logits[0, row['answer_position']].float()
        selected = full[row['label_ids']]
        return {'gap': selected[0]-selected[1], 'p_a': selected.softmax(-1)[0],
                'valid_mass': full.softmax(-1)[row['label_ids']].sum()}

    def baseline(self, row):
        self.check([row])
        with torch.no_grad():
            return self.readout(self.forward(row), row)

    def capture(self, row, site):
        self.check([row])
        selected = positions(row, site.role)
        if not selected or min(selected) < 0 or max(selected) >= len(row['input_ids']):
            raise ValueError('Capture positions outside encoded input')
        values = []
        def collect(module, args, output):
            values.append(tensor(output)[:, selected].detach().clone())
        with hook(self.model.get_submodule(site.module), collect), torch.no_grad():
            self.forward(row)
        if len(values) != 1:
            raise ValueError('Residual hook must execute exactly once')
        return values[0]

    def patch(self, recipient, donor, site, *, instrument=None, gradients=False):
        self.check([recipient, donor])
        if recipient['split'] != donor['split']:
            raise Blocked('Donor and recipient must share split')
        indices = positions(recipient, site.role)
        if not indices or min(indices) < 0 or max(indices) >= len(recipient['input_ids']):
            raise ValueError('Patch positions outside encoded input')
        source = self.capture(donor, site)
        if len(indices) != source.shape[1]:
            raise Blocked('Unequal spans need a frozen alignment rule; never truncate')
        calls = []
        def intervene(module, args, output):
            h = tensor(output)
            base = h[:, indices]
            replacement = source if instrument is None else instrument(base.float(), source.float()).to(h.dtype)
            if replacement.shape != base.shape:
                raise ValueError('Intervention changed residual shape')
            patched = h.clone()
            patched[:, indices] = replacement
            calls.append(1)
            return (patched, *output[1:]) if isinstance(output, tuple) else patched
        with hook(self.model.get_submodule(site.module), intervene), torch.set_grad_enabled(gradients):
            result = self.readout(self.forward(recipient), recipient)
        if len(calls) != 1:
            raise ValueError('Patch hook must execute exactly once')
        return result

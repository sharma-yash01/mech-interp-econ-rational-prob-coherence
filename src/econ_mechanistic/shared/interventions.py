"""Same-model pyvene interventions with checked residual locations and label readout.

Encoded positions must come from the existing character-offset tokenizer adapter.
This kernel does not choose sites or grant stage access.
"""
from dataclasses import dataclass
from importlib.metadata import version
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
    if role in encoded.get('exploratory_sites', {}):
        return [encoded['exploratory_sites'][role]]
    raise ValueError('Unknown residual site role')


def tensor(output):
    result = output[0] if isinstance(output, tuple) else output
    if not isinstance(result, torch.Tensor) or result.ndim != 3:
        raise ValueError('Expected batch/token/width residual tensor')
    return result


def pyvene_apply(model, representations, inputs, *, locations=None, sources=None):
    from pyvene import IntervenableModel

    hook_fields = ("_forward_hooks", "_forward_hooks_with_kwargs", "_forward_hooks_always_called",
                   "_forward_pre_hooks", "_forward_pre_hooks_with_kwargs")
    existing = [(getattr(module, field), set(getattr(module, field)))
                for module in model.modules() for field in hook_fields]

    class ScopedIntervenableModel(IntervenableModel):
        def _remove_forward_hooks(self):
            # pyvene 0.1.8 otherwise removes unrelated instrumentation too.
            for hooks, original_keys in existing:
                for handle in hooks.keys() - original_keys:
                    del hooks[handle]

    apparatus = ScopedIntervenableModel(representations, model)
    return apparatus(inputs, unit_locations=locations, source_representations=sources, return_dict=True)


def pyvene_forward(model, component, intervention, inputs, indices, *, source=None):
    representation = {"component": component, "unit": "pos", "max_number_of_units": len(indices),
                      "intervention": intervention}
    sources = None if source is None else [source]
    return pyvene_apply(model, representation, inputs,
                        locations={"sources->base": (None, [[indices]])}, sources=sources)


class LiveInterventions:
    def __init__(self, model, revision, *, fixture=False, authorize=None):
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Interventions require an eval-mode frozen language model')
        self.model, self.revision = model, revision
        self.fixture, self.authorize = fixture, authorize
        self.backend = {'name': 'pyvene', 'version': version('pyvene')}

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

    def inputs(self, row):
        if row.get('split') == 'test':
            self.check([row])
        device = next(self.model.parameters()).device
        ids = torch.tensor([row['input_ids']], dtype=torch.long, device=device)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "use_cache": False}

    def forward(self, row):
        return self.model(**self.inputs(row)).logits

    def readout(self, logits, row, *, label_logits=False):
        full = logits[0, row['answer_position']].float()
        selected = full[row['label_ids']]
        value = {'gap': selected[0]-selected[1], 'p_a': selected.softmax(-1)[0],
                 'valid_mass': full.softmax(-1)[row['label_ids']].sum()}
        if label_logits:
            value['label_logits'] = selected
        return value

    def baseline(self, row):
        self.check([row])
        with torch.no_grad():
            return self.readout(self.forward(row), row)

    def batch_inputs(self, rows, pad_token_id):
        if not rows:
            raise ValueError('Nonempty intervention batch required')
        self.check(rows)
        device = next(self.model.parameters()).device
        width = max(len(row['input_ids']) for row in rows)
        ids = torch.full((len(rows), width), pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            length = len(row['input_ids'])
            ids[i, :length] = torch.tensor(row['input_ids'], device=device)
            mask[i, :length] = 1
        return {'input_ids': ids, 'attention_mask': mask, 'use_cache': False}

    @torch.no_grad()
    def baseline_batch(self, rows, *, pad_token_id):
        logits = self.model(**self.batch_inputs(rows, pad_token_id)).logits
        return [self.readout(logits[i:i+1], row) for i, row in enumerate(rows)]

    @torch.no_grad()
    def patch_batch(self, recipients, donors, site, *, pad_token_id, donor_cache):
        """Batch the recipient pass while reusing same-model donor site values."""
        from pyvene import VanillaIntervention
        from econ_interp.shared.io import digest

        if len(recipients) != len(donors) or not recipients:
            raise ValueError('Explicit matching recipient and donor batches required')
        self.check([*recipients, *donors])
        indices, sources = [], []
        for recipient, donor in zip(recipients, donors):
            selected = positions(recipient, site.role)
            source_positions = positions(donor, site.role)
            if (recipient['split'] != donor['split'] or not selected or not source_positions
                    or len(selected) != len(source_positions) or min(selected) < 0
                    or max(selected) >= len(recipient['input_ids'])):
                raise Blocked('Unaligned batch transfer')
            key = (id(self.model), self.revision, site, digest(donor))
            if key not in donor_cache:
                donor_cache[key] = self.capture(donor, site)[0]
            sources.append(donor_cache[key])
            indices.append(selected)
        swap = VanillaIntervention()
        calls = 0

        def replace(base, source):
            nonlocal calls
            calls += 1
            result = base.clone()
            for i, (selected, replacement) in enumerate(zip(indices, sources)):
                result[i, selected, :] = swap(base[i, selected, :], replacement)
            return result

        result = pyvene_apply(self.model, {'component': site.module+'.output', 'intervention': replace},
                              self.batch_inputs(recipients, pad_token_id)).intervened_outputs.logits
        if calls != 1:
            raise Blocked('Batched swap did not execute once')
        return [self.readout(result[i:i+1], row) for i, row in enumerate(recipients)]

    def capture(self, row, site):
        from pyvene import CollectIntervention

        self.check([row])
        selected = positions(row, site.role)
        if not selected or min(selected) < 0 or max(selected) >= len(row['input_ids']):
            raise ValueError('Capture positions outside encoded input')
        with torch.no_grad():
            result = pyvene_forward(self.model, site.module+".output",
                                    CollectIntervention(keep_last_dim=True), self.inputs(row), selected)
        values = result.collected_activations
        if not values or len(values) != 1:
            raise ValueError('Residual collection must execute exactly once')
        return values[0].detach().clone()

    def capture_sites(self, row, sites):
        """Collect several sites from one clean forward; each value equals `capture` at that site."""
        from pyvene import CollectIntervention

        self.check([row])
        by_module = {}
        for site in sites:
            by_module.setdefault(site.module, {})[site] = positions(row, site.role)
        if not by_module:
            raise ValueError('Explicit capture sites required')
        units = [sorted({p for selected in roles.values() for p in selected}) for roles in by_module.values()]
        if any(not selected for roles in by_module.values() for selected in roles.values()) or any(
                min(u) < 0 or max(u) >= len(row['input_ids']) for u in units):
            raise ValueError('Capture positions outside encoded input')
        with torch.no_grad():
            result = pyvene_apply(self.model, [
                {'component': module+'.output', 'unit': 'pos', 'max_number_of_units': len(u),
                 'intervention': CollectIntervention(keep_last_dim=True)} for module, u in zip(by_module, units)],
                self.inputs(row), locations={'sources->base': (None, [[u] for u in units])})
        values = result.collected_activations
        if not values or len(values) != len(units):
            raise ValueError('Residual collection must execute exactly once per module')
        return {site: value[:, [u.index(p) for p in selected]].detach().clone()
                for roles, u, value in zip(by_module.values(), units, values) for site, selected in roles.items()}

    def reverse_interchange(self, recipient, donor, sites, instrument):
        """DEF-6: restore the clean recipient projection at each donor layer."""
        self.check([recipient, donor])
        if recipient['split'] != donor['split'] or not sites or len({s.module for s in sites}) != len(sites):
            raise Blocked('Reverse interchange requires one aligned site per layer')
        width = self.model.config.hidden_size
        estimate = sum(len(positions(recipient, site.role)) for site in sites)*width*next(self.model.parameters()).element_size()
        print(f'Step 8 reverse-interchange capture estimate: {estimate} bytes', flush=True)
        sources = self.capture_sites(recipient, sites)
        units = [positions(donor, site.role) for site in sites]
        if any(source.shape[1] != len(indices) or not indices or min(indices) < 0
               or max(indices) >= len(donor['input_ids']) for source, indices in zip(sources.values(), units, strict=True)):
            raise Blocked('Reverse interchange has unequal or invalid spans')
        calls = set()

        def replace_at(site):
            def replace(base, source, **_):
                if site in calls or base.shape != source.shape:
                    raise Blocked('Invalid reverse interchange invocation')
                calls.add(site)
                return instrument(base.float(), source.float()).to(base.dtype)
            return replace

        with torch.no_grad():
            output = pyvene_apply(self.model, [
                {'component': site.module+'.output', 'unit': 'pos', 'max_number_of_units': len(indices),
                 'intervention': replace_at(site)}
                for site, indices in zip(sites, units, strict=True)],
                self.inputs(donor), locations={'sources->base': (None, [[u] for u in units])},
                sources=[sources[site] for site in sites])
        if calls != set(sites):
            raise Blocked('Reverse interchange did not execute at every frozen layer')
        return self.readout(output.intervened_outputs.logits, donor)

    def patch(self, recipient, donor, site, *, instrument=None, gradients=False, source=None, label_logits=False):
        """`source` reuses this donor's value from `capture_sites` instead of running the donor again."""
        self.check([recipient, donor])
        if recipient['split'] != donor['split']:
            raise Blocked('Donor and recipient must share split')
        return self._patch_source(recipient, site, self.capture(donor, site) if source is None else source,
                                 instrument=instrument, gradients=gradients, label_logits=label_logits)

    def _patch_source(self, recipient, site, source, *, instrument=None, gradients=False, label_logits=False):
        """Apply a captured same-model site value in the scope of the checked caller."""
        from pyvene import VanillaIntervention

        self.check([recipient])
        indices = positions(recipient, site.role)
        if not indices or min(indices) < 0 or max(indices) >= len(recipient['input_ids']):
            raise ValueError('Patch positions outside encoded input')
        if source.ndim != 3 or source.shape[:2] != (1, len(indices)):
            raise Blocked('Unequal spans need a frozen alignment rule')
        calls = 0
        swap = VanillaIntervention() if instrument is None else None

        def intervene(base, donor, **_):
            nonlocal calls
            calls += 1
            if calls != 1 or base.shape != donor.shape:
                raise ValueError('Patch must execute exactly once and preserve shape')
            if swap is not None:
                return swap(base, donor)
            replacement = instrument(base.float(), donor.float()).to(base.dtype)
            if replacement.shape != base.shape:
                raise ValueError('Intervention changed residual shape')
            return replacement

        with torch.set_grad_enabled(gradients):
            output = pyvene_forward(self.model, site.module+".output", intervene,
                                    self.inputs(recipient), indices, source=source)
            if calls != 1:
                raise ValueError('Patch must execute exactly once')
            return self.readout(output.intervened_outputs.logits, recipient, label_logits=label_logits)

    def rotate_batch(self, recipients, donors, site, *, pad_token_id, instrument=None,
                     sources=None, gradients=False, label_logits=False):
        """Patch ragged positions in one padded forward, with gradients through the instrument."""
        if not recipients or len(recipients) != len(donors):
            raise ValueError('Explicit matching recipient and donor batches required')
        self.check([*recipients, *donors])
        if sources is None:
            sources = [self.capture(row, site) for row in donors]
        selections = []
        for recipient, donor, source in zip(recipients, donors, sources, strict=True):
            selected = positions(recipient, site.role)
            donor_selected = positions(donor, site.role)
            if (recipient['split'] != donor['split'] or not selected or len(selected) != len(donor_selected)
                    or min(selected) < 0 or max(selected) >= len(recipient['input_ids'])
                    or min(donor_selected) < 0 or max(donor_selected) >= len(donor['input_ids'])
                    or source.ndim != 3 or source.shape[:2] != (1, len(selected))):
                raise Blocked('Unaligned batched interchange')
            selections.append((selected, source.detach()))
        calls = 0

        def replace(base, _source):
            nonlocal calls
            calls += 1
            result = base.clone()
            for i, (selected, source) in enumerate(selections):
                current = base[i:i+1, selected]
                source = source.to(device=base.device)
                if source.shape != current.shape or source.dtype != current.dtype:
                    raise Blocked('Batched donor shape or precision differs from the live site')
                # Keep the serial instrument arithmetic for each ragged site.
                changed = source if instrument is None else instrument(current.float(), source.float()).to(base.dtype)
                if changed.shape != current.shape:
                    raise Blocked('Batched instrument changed the residual shape')
                result[i:i+1, selected] = changed
            return result

        with torch.set_grad_enabled(gradients):
            result = pyvene_apply(self.model, {'component': site.module+'.output', 'intervention': replace},
                                  self.batch_inputs(recipients, pad_token_id)).intervened_outputs.logits
            if calls != 1:
                raise Blocked('Batched intervention did not execute exactly once')
            return [self.readout(result[i:i+1], row, label_logits=label_logits) for i, row in enumerate(recipients)]

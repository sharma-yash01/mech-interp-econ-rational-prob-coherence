"""Pyvene eager-attention edge knockouts."""
from contextlib import ExitStack
from functools import wraps
from inspect import signature

import torch
from torch import nn

from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.interventions import pyvene_apply


def expose_mask(module, cleanup):
    """Expose the eager additive mask as a named pyvene component."""
    original = module.forward
    arguments = signature(original)
    name = "y1_attention_mask"
    if hasattr(module, name) or "attention_mask" not in arguments.parameters:
        raise Blocked("The eager attention adapter has no usable mask component")

    class MaskTap(nn.Module):
        def forward(self, mask):
            if mask is None or mask.ndim != 4 or not torch.is_floating_point(mask):
                raise Blocked("Routing requires a four-dimensional additive eager mask")
            return mask.clone()

    module.add_module(name, MaskTap())
    cleanup.callback(delattr, module, name)
    had_forward_override = "forward" in vars(module)
    cleanup.callback(setattr, module, "forward", original) if had_forward_override else cleanup.callback(
        delattr, module, "forward")

    @wraps(original)
    def forward(*args, **kwargs):
        bound = arguments.bind_partial(*args, **kwargs)
        bound.arguments["attention_mask"] = getattr(module, name)(bound.arguments.get("attention_mask"))
        return original(*bound.args, **bound.kwargs)

    module.forward = forward
    return name


def knockout(kernel, row, attention_modules, blocked_positions):
    kernel.check([row])
    answer = row["answer_position"]
    columns = sorted(set(blocked_positions))
    if not attention_modules or len(set(attention_modules)) != len(attention_modules):
        raise ValueError("Unique upper-layer attention modules are required")
    if not columns or columns[0] < 0 or columns[-1] >= answer:
        raise ValueError("Knockout columns must precede the answer position")

    calls = [0]*len(attention_modules)

    def intervention(index):
        def replace(mask, source):
            calls[index] += 1
            if calls[index] != 1 or answer >= mask.shape[-2] or columns[-1] >= mask.shape[-1]:
                raise Blocked("Attention mask did not expose one aligned answer row")
            mask[..., answer, columns] = torch.finfo(mask.dtype).min
            return mask
        return replace

    representations = []
    with ExitStack() as cleanup, torch.no_grad():
        for index, path in enumerate(attention_modules):
            module = kernel.model.get_submodule(path)
            component = expose_mask(module, cleanup)
            representations.append({"component": f"{path}.{component}.output", "intervention": intervention(index)})
        result = pyvene_apply(kernel.model, representations, kernel.inputs(row))
    if calls != [1]*len(calls):
        raise Blocked("An attention knockout was skipped")
    return kernel.readout(result.intervened_outputs.logits, row)

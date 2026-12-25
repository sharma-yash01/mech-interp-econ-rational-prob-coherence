# Wiring: Declares architecture-specific residual boundaries and module resolution for adapters,
# capture sizing and intervention apparatus. Called by econ_interp.shared.cache.cache, econ_interp.shared.capture_budget, among
# other consumers.
"""Architecture-specific residual boundaries, verified against HF decoder code.

Gemma2 normalizes attention/MLP branches before adding residuals; its post-attn
residual is the INPUT of pre_feedforward_layernorm, not post_attention_layernorm.
"""
from dataclasses import dataclass


ARCHITECTURES = frozenset({"qwen2", "qwen3", "llama", "gemma2", "olmo3"})


@dataclass(frozen=True)
class Boundary:
    name: str
    module: str
    when: str
    normalization: str
    aliases: tuple[str, ...] = ()


def boundaries(architecture, n_layers, layer_path="model.layers"):
    if architecture not in ARCHITECTURES:
        raise ValueError("Unregistered architecture")
    result=[]
    if architecture=="gemma2":
        result.append(Boundary("embedding.raw", "model.embed_tokens", "post", "raw_embedding"))
    result.append(Boundary("embedding.residual",f"{layer_path}.0","pre","pre_norm",("layer.0.input",)))
    for i in range(n_layers):
        module = {"gemma2": "pre_feedforward_layernorm", "olmo3": "mlp"}.get(
            architecture, "post_attention_layernorm")
        result.append(Boundary(f"layer.{i}.post_attention",f"{layer_path}.{i}.{module}","pre","pre_norm"))
        aliases=(f"layer.{i+1}.input",) if i+1<n_layers else ("final_norm.input",)
        result.append(Boundary(f"layer.{i}.output",f"{layer_path}.{i}","post","pre_norm",aliases))
    result.append(Boundary("readout.normalized","model.norm","post","post_norm"))
    return result


def resolve(model, path):
    return model.get_submodule(path)

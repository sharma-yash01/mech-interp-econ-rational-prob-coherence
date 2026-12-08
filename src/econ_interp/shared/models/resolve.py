# Wiring: Pins model/tokenizer metadata and verifies label conventions before collection;
# invoked by setup without loading model weights. Called by econ_interp.cli.
"""User-invoked checkpoint/tokenizer resolution; never loads model weights."""
from pathlib import Path
import yaml
from econ_interp.shared.config import ModelConfig, require_step
from econ_interp.shared.guards import Blocked, frozen, no_go, verify_sources
from econ_interp.shared.io import atomic_bytes, file_hash, write_json
from econ_interp.shared.models.adapters import label_ids, validate_labels, wrap


def resolve_checkpoint(root, source, output, revision, leading_space):
    require_step("model.resolve")
    root=Path(root).resolve()
    no_go(root)
    if frozen(root):
        raise Blocked("Resolve checkpoint configs before the study freeze")
    verify_sources(root)
    if type(leading_space) is not bool:
        raise ValueError("Specify leading_space explicitly; no study convention is selected here")
    source=Path(source)
    output=Path(output).resolve()
    if not output.is_relative_to(root/"config/models"):
        raise ValueError("Resolved model output must be under config/models")
    if output.exists():
        raise Blocked("Use a new output path; model resolution never overwrites a config")
    value=yaml.safe_load(source.read_text())
    from huggingface_hub import HfApi
    from transformers import AutoConfig, AutoTokenizer
    pin=HfApi().model_info(value["hf_id"],revision=revision).sha
    cfg=AutoConfig.from_pretrained(value["hf_id"],revision=pin,trust_remote_code=False)
    tok=AutoTokenizer.from_pretrained(value["hf_id"],revision=pin,use_fast=True,trust_remote_code=False)
    if not tok.is_fast or cfg.model_type!=value["architecture"]:
        raise Blocked("Unsupported tokenizer or architecture mismatch")
    if getattr(cfg,"quantization_config",None):
        raise Blocked("Quantized checkpoints need a separately specified precision condition")
    value.update(revision=pin,tokenizer_revision=pin,leading_space=leading_space,
                 n_layers=cfg.num_hidden_layers,d_model=cfg.hidden_size,
                 n_heads=cfg.num_attention_heads,
                 head_dim=getattr(cfg,"head_dim",cfg.hidden_size//cfg.num_attention_heads),
                 cache_layers=list(range(cfg.num_hidden_layers)),
                 verified_label_ids={name:label_ids(tok,labels,leading_space) for name,labels in value["label_sets"].items()})
    resolved=ModelConfig.model_validate(value)
    # Exercise the actual chat/prefill convention for every declared label set,
    # not just labels encoded in isolation. Actual selected prompts are checked
    # again by collection before model weights are loaded.
    text,_=wrap(tok,{"body":"Validate answer labels.\nAnswer:"},resolved.chat_template)
    validate_labels(tok,resolved,text)
    atomic_bytes(output,yaml.safe_dump(resolved.model_dump(),sort_keys=False).encode())
    report={"status":"METADATA_RESOLVED_NOT_MODEL_ACCEPTANCE","hf_id":value["hf_id"],
            "requested_revision":revision,"resolved_revision":pin,
            "source_config_sha256":file_hash(source),"output_sha256":file_hash(output),
            "leading_space":leading_space,"label_ids":resolved.verified_label_ids,
            "label_readout":"single_next_token_on_fixed_prompt_prefix",
            "note":"Exploratory convention only; study leading-space selection still uses paired pilot evidence"}
    write_json(root/"reports/model_resolution"/(output.stem+".json"),report)
    return report

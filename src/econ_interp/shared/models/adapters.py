# Wiring: Loads pinned HF models/tokenizers and maps prompt offsets/labels to architecture hooks
# used by collection and interventions. Called by econ_interp.shared.adaptive, econ_interp.stage0.benchmark, among other
# consumers.
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.models.continuations import validate_continuation


def load_tokenizer(config):
    """Load only tokenizer assets, so invalid inputs fail before weight loading."""
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(config.hf_id,revision=config.tokenizer_revision,use_fast=True,trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("Offset alignment requires a fast tokenizer")
    return tokenizer


def load_model(config, device, precision="bfloat16", *, tokenizer=None):
    import torch
    from transformers import AutoModelForCausalLM
    if tokenizer is None:
        tokenizer=load_tokenizer(config)
    validate_labels(tokenizer,config)
    if precision not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported model precision")
    model=AutoModelForCausalLM.from_pretrained(config.hf_id,revision=config.revision,torch_dtype=getattr(torch,precision),attn_implementation="eager",trust_remote_code=False)
    if model.config.model_type!=config.architecture or model.config.num_hidden_layers!=config.n_layers or model.config.hidden_size!=config.d_model:
        raise ValueError("Checkpoint dimensions/architecture disagree with registry")
    if model.config.num_attention_heads!=config.n_heads or getattr(model.config,"head_dim",config.d_model//config.n_heads)!=config.head_dim:
        raise ValueError("Checkpoint attention dimensions disagree with registry")
    for i in range(config.n_layers):
        model.get_submodule(f"{config.layer_module_path}.{i}.{config.attn_module_path}")
        model.get_submodule(f"{config.layer_module_path}.{i}.{config.o_proj_path}")
    if config.cache_layers != list(range(config.n_layers)):
        raise ValueError("Full residual archive must include every decoder layer")
    model.to(device).eval().requires_grad_(False)
    return model,tokenizer


def validate_pair_sites(recipient, donor, max_length_difference, cross_frame=False):
    if set(recipient["sites"])!=set(donor["sites"]):
        raise ValueError("Donor/recipient option roles do not align")
    if not cross_frame:
        for role in recipient["sites"]:
            a=recipient["sites"][role]; b=donor["sites"][role]
            if abs(len(a["span"])-len(b["span"]))>max_length_difference:
                raise ValueError("Same-format donor exceeds token-length constraint")


def require_closed_thinking(boundary):
    """The answer must follow an empty, closed thinking block, not open reasoning."""
    if not boundary.endswith("<think>\n\n</think>\n\n"):
        raise ValueError("Template did not render thinking off before the answer")


def wrap(tokenizer, prompt, mode, *, assistant_prefill="Answer:", history=None, enable_thinking=None):
    if assistant_prefill not in ("Answer:",None):
        raise ValueError("Supported assistant prefixes are Answer: or an empty generation boundary")
    if history and mode != "instruct":
        raise ValueError("Joint histories require an instruct chat template")
    body=prompt["body"]
    if not body.endswith("\nAnswer:"):
        raise ValueError("Prompt must end immediately after Answer:")
    if mode=="base":
        if assistant_prefill is None:
            raise ValueError("Empty assistant boundary requires an instruct chat template")
        prefix=prompt.get("few_shot","")
        text=prefix+body
        return text,len(prefix)
    user=body[:-len("\nAnswer:")]
    # Passed only when configured, so other templates render exactly as before.
    options={} if enable_thinking is None else {"enable_thinking":enable_thinking}
    if assistant_prefill is None:
        messages=list(history or [])+[{"role":"user","content":user}]
        text=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,**options)
        closed_user=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,**options)
        if not text.startswith(closed_user) or len(text)<=len(closed_user):
            raise ValueError("Chat template must append an explicit assistant-generation boundary")
        if enable_thinking is False:
            require_closed_thinking(text[len(closed_user):])
        return text,text.rindex(user)
    text=tokenizer.apply_chat_template(list(history or [])+[{"role":"user","content":user},{"role":"assistant","content":"Answer:"}],tokenize=False,continue_final_message=True,**options)
    if user not in text or not text.endswith("Answer:"):
        raise ValueError("Chat template cannot preserve exact body/prefill offsets")
    if enable_thinking is False:
        require_closed_thinking(text[text.rindex(user)+len(user):-len("Answer:")])
    return text,text.rindex(user)


def label_ids(tokenizer, labels, leading_space, text=None):
    """Validate single-token next-label readout on an immutable prompt prefix.

    BPE may encode text+label differently from encode(text)+encode(label).
    Choice scoring uses the latter token boundary: the prompt has already been
    encoded and only the next-token logits are read. Validate that appending the
    label ID decodes to exactly the expected continuation, without re-encoding
    (and thereby changing) the prompt. Numerical scoring and archive replay use
    the same continuation validator.
    """
    prefix=None
    if text is not None:
        prefix=tokenizer.encode(text,add_special_tokens=False)
        if not prefix:
            raise ValueError("Empty label-readout prompt")
    ids=[]
    for label in labels:
        suffix=(" " if leading_space else "")+label
        encoded=tokenizer.encode(suffix,add_special_tokens=False)
        if len(encoded)!=1:
            raise ValueError(f"Label {suffix!r} is not exactly one token")
        if encoded[0] in getattr(tokenizer,"all_special_ids",[]):
            raise ValueError(f"Label {suffix!r} is a special token")
        if prefix is not None:
            validate_continuation(tokenizer,prefix,encoded,suffix,single_token=True)
        ids.append(encoded[0])
    if len(set(ids))!=len(ids):
        raise ValueError("Label token IDs collide")
    return ids


def tokenize(tokenizer, prompt, config, *, assistant_prefill="Answer:", history=None):
    text,start=wrap(tokenizer,prompt,config.chat_template,assistant_prefill=assistant_prefill,history=history,enable_thinking=getattr(config,"enable_thinking",None))
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    offsets=[list(x) for x in encoded["offset_mapping"]]
    ids=encoded["input_ids"]
    if not ids: raise ValueError("Empty tokenized prompt")
    sites={}
    for role,spans in prompt["spans"].items():
        def overlap(span):
            a,b=(span[0]+start,span[1]+start)
            positions=[i for i,(x,y) in enumerate(offsets) if y>x and x<b and y>a]
            if not positions: raise ValueError("Missing token/character overlap")
            return positions
        option=overlap(spans["line"])
        sites[role]={"span":option,"final":option[-1],"numbers":sorted({i for s in spans["numbers"] for i in overlap(s)}),"final_token":tokenizer.convert_ids_to_tokens(ids[option[-1]])}
    labels=label_ids(tokenizer,prompt["labels"],config.leading_space,text) if prompt["labels"] else []
    messages=None
    if config.chat_template=="instruct":
        messages=list(history or [])+[{"role":"user","content":prompt["body"][:-len("\nAnswer:")]}]
        if assistant_prefill is not None:
            messages.append({"role":"assistant","content":assistant_prefill})
    result={"text":text,"messages":messages,"input_ids":ids,"attention_mask":[1]*len(ids),"offsets":offsets,"sites":sites,"answer_position":len(ids)-1,"body_start":start,"prefill_start":text.rfind("Answer:") if assistant_prefill is not None else None,"label_ids":labels}
    # Keep baseline encoding bytes stable for reference verification; the new
    # diagnostic condition explicitly records the absence of assistant content.
    if assistant_prefill is None:
        result.update(assistant_prefill=None,chat_rendering={"add_generation_prompt":True,"continue_final_message":False})
    return result


def validate_labels(tokenizer, config, text=None):
    for name,labels in config.label_sets.items():
        ids=label_ids(tokenizer,labels,config.leading_space,text)
        if config.verified_label_ids.get(name)!=ids:
            raise ValueError(f"Label IDs for {name} are not verified in config")


def choose_leading_space(observations):
    """Select on pilot valid-label mass only; ties remain an explicit gap."""
    if not observations or any(r["split"]!="pilot" for r in observations):
        raise ValueError("Leading-space convention may only use pilot observations")
    by={False:[],True:[]}
    for r in observations: by[r["leading_space"]].append(r)
    if not all(by.values()) or {r["prompt_id"] for r in by[False]}!={r["prompt_id"] for r in by[True]}:
        raise ValueError("Both conventions require the same pilot prompts")
    means={k:sum(r["valid_mass"] for r in v)/len(v) for k,v in by.items()}
    if means[False]==means[True]: raise ValueError("Leading-space pilot result tied")
    return means[True]>means[False]

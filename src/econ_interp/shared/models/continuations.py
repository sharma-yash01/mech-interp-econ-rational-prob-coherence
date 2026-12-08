# Wiring: Appends candidate tokens to an immutable prompt prefix; keeps teacher-forced scoring
# and activation recording token-identical. Called by econ_interp.shared.models.adapters,
# econ_interp.shared.readout.teacher_forced, among other consumers.
"""Continuation tokens appended to an immutable, already-tokenized prompt.

Never re-tokenize prompt+answer: BPE can change the last prompt token at that
join. Choice logits, numerical teacher forcing and archive replay must all use
the same fixed prefix. Offsets are composed from the separately encoded pieces.
"""

CONTINUATION_TOKENIZATION = "fixed_prompt_prefix_v1"


def validate_continuation(tokenizer, prefix, tokens, suffix, *, single_token=False):
    kind="Label" if single_token else "Candidate"
    if not prefix or not tokens or not suffix:
        raise ValueError(f"{kind} requires a nonempty prompt and continuation")
    if single_token and len(tokens)!=1:
        raise ValueError(f"Label {suffix!r} is not exactly one token")
    if any(t in getattr(tokenizer,"all_special_ids",[]) for t in tokens):
        raise ValueError(f"{kind} {suffix!r} contains a special token")
    kwargs=dict(skip_special_tokens=False,clean_up_tokenization_spaces=False)
    before=tokenizer.decode(prefix,**kwargs)
    after=tokenizer.decode(prefix+tokens,**kwargs)
    if after!=before+suffix:
        boundary="next-token continuation" if single_token else "continuation"
        raise ValueError(f"{kind} {suffix!r} does not decode as an exact {boundary}")


def _offsets(encoded, text):
    offsets=[list(span) for span in encoded["offset_mapping"]]
    if len(offsets)!=len(encoded["input_ids"]):
        raise ValueError("Continuation token/offset counts disagree")
    for span in offsets:
        if (len(span)!=2 or any(type(x) is not int for x in span)
                or not 0<=span[0]<=span[1]<=len(text)):
            raise ValueError("Continuation offset outside its text segment")
    return offsets


def encode_continuation(tokenizer, text, suffix, *, prefix_encoding=None):
    """Return replayable token IDs, absolute offsets and continuation boundary.

    An optional prefix_encoding must describe `text`; callers can reuse the
    actual prompt IDs/offsets instead of tokenizing the same prompt for every
    candidate. No BOS/EOS or other special tokens are inserted into the answer.
    """
    if not text or not suffix:
        raise ValueError("Nonempty prompt and continuation required")
    if prefix_encoding is None:
        prefix_encoding=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    continuation=tokenizer(suffix,add_special_tokens=False,return_offsets_mapping=True)
    prefix=list(prefix_encoding["input_ids"])
    tokens=list(continuation["input_ids"])
    validate_continuation(tokenizer,prefix,tokens,suffix)
    offsets=_offsets(prefix_encoding,text)
    offsets.extend([[a+len(text),b+len(text)] for a,b in _offsets(continuation,suffix)])
    return {"input_ids":prefix+tokens,"offsets":offsets,"prefix_length":len(prefix),
            "rendered_text":text+suffix,"tokenization":CONTINUATION_TOKENIZATION}

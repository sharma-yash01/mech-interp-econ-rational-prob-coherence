# Wiring: Scores every token of complete candidate menus with fixed prefixes; capture callbacks
# record the same trajectories for collection. Called by econ_interp.shared.ce_diagnostic, econ_interp.shared.collection, among
# other consumers.
from econ_interp.shared.io import digest
from econ_interp.shared.models.continuations import CONTINUATION_TOKENIZATION, encode_continuation


def encode_candidates(tokenizer, text, candidates, leading_space):
    prefix=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    if not prefix["input_ids"] or not candidates or any(not c for c in candidates) or len(set(candidates))!=len(candidates):
        raise ValueError("Nonempty prefix and unique complete candidate grid required")
    trajectories=[]
    for candidate in candidates:
        suffix=(" " if leading_space else "")+candidate
        encoded=encode_continuation(tokenizer,text,suffix,prefix_encoding=prefix)
        trajectories.append({"id":digest([CONTINUATION_TOKENIZATION,text,suffix,encoded["input_ids"]]),
                             "candidate":candidate,**encoded})
    return trajectories


def score(model, trajectories, batch_size, pad_token_id, device, *, capture_context=None):
    from contextlib import nullcontext
    import torch
    if batch_size<=0 or not trajectories: raise ValueError("Empty grid/invalid batch")
    if capture_context is not None and batch_size!=1:
        raise ValueError("Trajectory capture requires candidate_batch_size=1")
    prefix=None
    for t in trajectories:
        k=t["prefix_length"]
        if type(k) is not int or not 0<k<len(t["input_ids"]):
            raise ValueError("Invalid continuation mask")
        actual=t["input_ids"][:k]
        if prefix is None: prefix=actual
        if actual!=prefix:
            raise ValueError("Candidates must share the same fixed prompt prefix")
    sums=[]; token_scores=[]
    for start in range(0,len(trajectories),batch_size):
        batch=trajectories[start:start+batch_size]
        width=max(len(t["input_ids"]) for t in batch)
        ids=torch.full((len(batch),width),pad_token_id,dtype=torch.long,device=device)
        mask=torch.zeros_like(ids)
        for i,t in enumerate(batch):
            n=len(t["input_ids"]); ids[i,:n]=torch.tensor(t["input_ids"],device=device); mask[i,:n]=1
        context=capture_context(batch[0]) if capture_context is not None else nullcontext()
        with torch.inference_mode(),context:
            logits=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
            for i,t in enumerate(batch):
                n=len(t["input_ids"]); k=t["prefix_length"]
                if not 0<k<n: raise ValueError("Invalid continuation mask")
                lp=logits[i,k-1:n-1].float().log_softmax(-1)
                tokens=lp.gather(-1,ids[i,k:n,None]).squeeze(-1)
                total=tokens.sum()
                if not torch.isfinite(total): raise ValueError("Nonfinite candidate score")
                sums.append(float(total))
                token_scores.append(tokens.tolist())
    probabilities=torch.tensor(sums,dtype=torch.float64).softmax(0).tolist()
    return {"candidates":[t["candidate"] for t in trajectories],"trajectory_ids":[t["id"] for t in trajectories],"summed_log_probabilities":sums,"token_log_probabilities":token_scores,"probabilities":probabilities}

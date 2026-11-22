def summarize(logits, ids):
    import torch
    if len(ids)<2 or len(set(ids))!=len(ids): raise ValueError("Distinct label IDs required")
    scores=logits.float()
    if not torch.isfinite(scores).all(): raise ValueError("Nonfinite logits")
    selected=scores[ids]
    return {"label_logits":selected.tolist(),"logit_gap":float(selected[0]-selected[1]),"valid_label_mass":float(torch.exp(torch.logsumexp(selected,0)-torch.logsumexp(scores,0))),"conditional_probabilities":torch.softmax(selected,0).tolist()}


def batch_score(model, encodings, pad_token_id, device):
    import torch
    width=max(len(e["input_ids"]) for e in encodings)
    ids=torch.full((len(encodings),width),pad_token_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,e in enumerate(encodings):
        n=len(e["input_ids"]); ids[i,:n]=torch.tensor(e["input_ids"],device=device); mask[i,:n]=1
    with torch.inference_mode():
        output=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
        return [summarize(output[i,len(e["input_ids"])-1],e["label_ids"]) for i,e in enumerate(encodings)]

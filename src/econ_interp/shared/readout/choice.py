# Wiring: Scores single-token labels at the answer position; supplies logits, conditional
# probabilities and label mass to collectors/diagnostics. Called by econ_interp.shared.adaptive,
# econ_interp.shared.ce_diagnostic, among other consumers.
def summarize(logits, ids, *, menu=False):
    import torch
    if len(ids)<(1 if menu else 2) or len(set(ids))!=len(ids): raise ValueError("Distinct label IDs required")
    scores=logits.float()
    if not torch.isfinite(scores).all(): raise ValueError("Nonfinite logits")
    selected=scores[ids]
    normalizer = torch.logsumexp(scores, 0)
    result = {"label_logits": selected.tolist(),
              "valid_label_mass": float(torch.exp(torch.logsumexp(selected, 0) - normalizer)),
              "conditional_probabilities": torch.softmax(selected, 0).tolist()}
    if menu:
        result["label_log_probabilities"] = (selected - normalizer).tolist()
    if len(ids) > 1:
        result["logit_gap"] = float(selected[0] - selected[1])
    return result


def batch_score(model, encodings, pad_token_id, device):
    import torch
    width=max(len(e["input_ids"]) for e in encodings)
    ids=torch.full((len(encodings),width),pad_token_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    for i,e in enumerate(encodings):
        n=len(e["input_ids"]); ids[i,:n]=torch.tensor(e["input_ids"],device=device); mask[i,:n]=1
    with torch.inference_mode():
        output=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
        return [summarize(output[i,len(e["input_ids"])-1],e["label_ids"], menu=e.get("answer_menu", False)) for i,e in enumerate(encodings)]


def next_token_logits(model, encoding, device):
    """One unpadded prompt forward; no generation, hooks or answer tokens."""
    import torch
    ids=encoding["input_ids"]
    if (not ids or encoding["attention_mask"] != [1]*len(ids)
            or encoding["answer_position"] != len(ids)-1):
        raise ValueError("Diagnostic requires the final position of an unpadded prompt")
    with torch.inference_mode():
        logits=model(input_ids=torch.tensor([ids],dtype=torch.long,device=device),
                     attention_mask=torch.tensor([encoding["attention_mask"]],dtype=torch.long,device=device),
                     use_cache=False).logits
        if logits.ndim != 3 or tuple(logits.shape[:2]) != (1,len(ids)):
            raise ValueError("Unexpected prompt logits shape")
        return logits[0,encoding["answer_position"]].detach().clone()


def vocabulary_diagnostic(logits, tokenizer, label_ids, first_token_ids, top_k, *, atol, rtol):
    """Expose the vocabulary denominator; retain the production choice summary.

    The independent audit normalizes the same raw logits in CPU float64. Token
    ranks use competition ranking (ties share rank), with no probability gate.
    """
    import math
    import torch
    if logits.ndim != 1 or not torch.isfinite(logits).all():
        raise ValueError("Expected a finite one-dimensional vocabulary logit vector")
    if type(top_k) is not int or not 0 < top_k <= logits.numel():
        raise ValueError("top-k must be between one and the vocabulary size")
    for ids in (label_ids,first_token_ids):
        if len(ids)!=len(set(ids)) or any(type(i) is not int or not 0<=i<logits.numel() for i in ids):
            raise ValueError("Invalid diagnostic token IDs")
    production=summarize(logits,label_ids) if label_ids else None
    # Copy in the original dtype first: a combined device/dtype conversion can
    # request unsupported float64 storage along the MPS transfer path.
    scores=logits.detach().cpu().to(dtype=torch.float64)
    normalizer=torch.logsumexp(scores,0)
    probabilities=torch.softmax(scores,0)
    log_probabilities=torch.log_softmax(scores,0)
    def token(token_id):
        decoded=tokenizer.decode([token_id],clean_up_tokenization_spaces=False)
        return {"id":token_id,"text_escaped":ascii(decoded),"logit":float(scores[token_id]),
                "rank":int((scores>scores[token_id]).sum())+1,
                "log_probability":float(log_probabilities[token_id]),
                "probability":float(probabilities[token_id])}
    top=[]; cumulative=0.0
    for token_id in torch.topk(scores,top_k).indices.tolist():
        row=token(token_id); cumulative+=row["probability"]
        top.append({**row,"cumulative_probability":cumulative})
    labels=[token(i) for i in label_ids]
    mass=None; log_mass=None; audit=None
    if labels:
        mass=float(probabilities[label_ids].sum())
        log_mass=float(torch.logsumexp(scores[label_ids],0)-normalizer)
        native=logits.float()
        native_log_mass=float(torch.logsumexp(native[label_ids],0)-torch.logsumexp(native,0))
        for row,p in zip(labels,production["conditional_probabilities"]):
            row["conditional_probability"]=p
        audit={"production_log_valid_mass":native_log_mass,
               "log_mass_difference":native_log_mass-log_mass,
               "mass_difference":production["valid_label_mass"]-mass,
               "mass_relative_difference":(production["valid_label_mass"]-mass)/mass if mass else None,
               "mass_agrees":math.isclose(production["valid_label_mass"],mass,abs_tol=atol,rel_tol=rtol),
               "log_mass_agrees":math.isclose(native_log_mass,log_mass,abs_tol=atol,rel_tol=rtol),
               "atol":atol,"rtol":rtol,
               "note":"Inherited apparatus tolerances, not scientific acceptance thresholds"}
    special_ids=sorted(set(getattr(tokenizer,"all_special_ids",[])))
    special=[token(i) for i in special_ids if 0<=i<scores.numel()]
    inspections=[]
    suffixes=[" ","\n","\t"]+[" "+tokenizer.decode([i],clean_up_tokenization_spaces=False) for i in label_ids]
    for suffix in suffixes:
        ids=tokenizer.encode(suffix,add_special_tokens=False)
        inspections.append({"suffix_escaped":ascii(suffix),"token_ids":ids,
                            "single_token":token(ids[0]) if len(ids)==1 and 0<=ids[0]<scores.numel() else None})
    return {"vocabulary_size":scores.numel(),"finite_logits":True,
            "normalization_audit_dtype":"cpu/float64","logsumexp_all_logits":float(normalizer),
            "production_logsumexp_all_logits":float(torch.logsumexp(logits.float(),0)),
            "total_softmax_sum":float(probabilities.sum()),"top_k":top_k,"top_tokens":top,
            "top_k_mass":cumulative,"labels":labels,"valid_label_mass":mass,"log_valid_mass":log_mass,
            "production_readout":production,"normalization_audit":audit,
            "candidate_first_tokens":[token(i) for i in first_token_ids],
            "special_tokens":special,"suffix_inspections":inspections}

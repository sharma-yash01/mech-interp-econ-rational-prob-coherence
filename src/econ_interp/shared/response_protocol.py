# Wiring: Resolves adopted choice/CE formats and validates token/menu mappings shared by
# construction, diagnostics and collection. Called by econ_interp.shared.adaptive, econ_interp.stage0.behavior.data, among other
# consumers.
"""Versioned response formats shared by diagnostics and normal collection."""
from fractions import Fraction
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.shared.profile_grid import grid

PROTOCOL = "empty_assistant_ce_codes_v1"
CE_CODES = list("ABCDEFGHIJKLMNOPQRSTU")


def transform_prompt(row, protocol):
    if protocol=="legacy":
        return row
    if protocol!=PROTOCOL:
        raise Blocked("Unknown response protocol")
    if not row["labels"] and row["formal"]["kind"]!="ce":
        return row  # Other numerical tasks retain their declared elicitation.
    if row["split"] not in {"pilot","profile","train","validation"}:
        raise Blocked("Response protocol refuses protected/unassigned inputs")
    if row.get("response_protocol") or row.get("source_prompt_id"):
        raise Blocked("Response protocol must be applied exactly once to source prompts")
    variant=ce_amount_prompt(row,{"amount_grid":grid("ce"),"response_codes":CE_CODES}) if not row["labels"] else dict(row)
    variant.update(source_prompt_id=row["id"],response_protocol=protocol)
    variant.pop("id")
    variant["id"]=("exploratory-" if row["analysis"]=="exploratory" else "")+digest(variant)
    return variant


def apply_protocol(root, run, config, records, selection):
    """Bind adopted protocol and derived IDs before preflight/resume checks."""
    if run.response_protocol=="legacy":
        return records,selection,None
    import yaml
    from pathlib import Path
    from copy import deepcopy
    from econ_interp.shared.io import file_hash
    if config.chat_template!="instruct" or config.leading_space is not False:
        raise Blocked("Adopted response protocol requires instruct mode and bare tokens")
    path=Path(root)/"decisions/USER-2026-11-22-response-protocol-adoption.yaml"
    if not path.is_file():
        raise Blocked("Missing response protocol adoption record")
    decision=yaml.safe_load(path.read_text())
    if (decision.get("record_type")!="user_instruction_amendment" or decision.get("response_protocol")!=PROTOCOL
            or decision.get("main_collection_authorized") is not True):
        raise Blocked("Response protocol is not authorized for main collection")
    changed=[transform_prompt(row,run.response_protocol) for row in records]
    mapping={old["id"]:new["id"] for old,new in zip(records,changed)}
    revised=deepcopy(selection)
    revised["selected_prompt_ids"]=sorted(mapping[i] for i in selection["selected_prompt_ids"])
    for unit in revised["units"].values():
        unit["prompt_ids"]=sorted(mapping[i] for i in unit["prompt_ids"])
    revised["response_protocol"]=PROTOCOL
    revised["source_selection"]=selection
    binding={"name":PROTOCOL,"decision_sha256":file_hash(path),"decision_path":str(path.resolve()),
             "source_to_prompt_ids":mapping,"ce_amount_grid":grid("ce"),"ce_response_codes":CE_CODES}
    return changed,revised,binding


def validate_ce_tokens(tokenizer, row, encoding, menus):
    if row.get("response_format")!="single_token_amount_code":
        return
    from econ_interp.shared.models.adapters import label_ids
    ids=label_ids(tokenizer,row["candidates"],False,encoding["text"])
    if len(menus)!=len(ids) or [t["candidate"] for t in menus]!=row["candidates"]:
        raise Blocked("CE token validation requires the complete mapped menu")
    for token_id,t in zip(ids,menus):
        if (t["input_ids"][:t["prefix_length"]]!=encoding["input_ids"] or
                t["input_ids"][t["prefix_length"]:]!=[token_id]):
            raise Blocked("Every CE amount code must occupy exactly one answer token")


def annotate_ce_readout(result, row):
    """Retain code trajectories and explicit dollar semantics without renormalizing mass away."""
    if row.get("response_format")!="single_token_amount_code":
        return result
    import math
    mapping=row["ce_amount_mapping"]
    if (result["candidates"]!=row["candidates"] or len(mapping)!=len(result["probabilities"])
            or any(len(v)!=1 for v in result["token_log_probabilities"])):
        raise Blocked("CE readout must cover every mapped one-token amount")
    lp=result["summed_log_probabilities"]
    peak=max(lp); log_mass=peak+math.log(sum(math.exp(x-peak) for x in lp))
    return {**result,"response_format":"single_token_amount_code","amount_mapping":mapping,
            "allowed_answer_mass":math.exp(log_mass),"log_allowed_answer_mass":log_mass,
            "conditional_mean_dollars":sum(m["amount_dollars"]*p for m,p in zip(mapping,result["probabilities"]))}


def collection_summary(rows):
    import statistics
    def stats(values):
        return {"count":len(values),"minimum":min(values),"mean":statistics.mean(values),"maximum":max(values)} if values else {"count":0}
    choices=[r for r in rows if r["prompt"]["labels"]]
    ce=[r for r in rows if r["prompt"].get("response_format")=="single_token_amount_code"]
    return {"response_protocol":PROTOCOL,"scientific_gate_evidence":False,"formal_gate_result":None,
            "prompt_count":len(rows),"choice_mass":stats([r["readout"]["valid_label_mass"] for r in choices]),
            "ce_answer_mass":stats([r["readout"]["allowed_answer_mass"] for r in ce]),
            "other_numerical_count":len(rows)-len(choices)-len(ce),
            "ce_items":[{"prompt_id":r["id"],"source_prompt_id":r["prompt"]["source_prompt_id"],
                         "allowed_answer_mass":r["readout"]["allowed_answer_mass"],
                         "conditional_mean_dollars":r["readout"]["conditional_mean_dollars"],
                         "selected_response":r["selected_response"]} for r in ce],
            "note":"Apparatus/format summary only; other numerical interfaces and scientific gates require separate validation."}


def ce_amount_prompt(row, scope):
    """Keep all original dollar amounts and lottery terms; change response format."""
    ending="Answer with a dollar amount.\nAnswer:"
    amounts=scope["amount_grid"]; codes=scope["response_codes"]
    if (row["split"] not in {"pilot","profile","train","validation"} or row["formal"]["kind"]!="ce" or row["labels"] or row["spans"]
            or row["candidates"]!=amounts or amounts!=grid("ce") or len(codes)!=len(amounts)
            or len(set(codes))!=len(codes) or not row["body"].endswith(ending)):
        raise Blocked("CE steering requires the complete original menu and recognized CE prompt")
    values=[Fraction(a[1:]) for a in amounts]
    if any(not min(values)<=Fraction(payoff)<=max(values) for _,payoff in row["formal"]["lottery"]["outcomes"]):
        raise Blocked("CE lottery payoffs exceed the original menu; no clipping or rescaling is allowed")
    mapping=[{"code":code,"candidate":amount,"amount_dollars":int(value)}
             for code,amount,value in zip(codes,amounts,values)]
    instruction=("Available guaranteed amounts (letter = dollars):\n"+
        "; ".join(f"{m['code']} = {m['candidate']}" for m in mapping)+
        "\nAnswer with only the letter for the smallest guaranteed amount you would accept. "
        "Do not include a dollar amount, explanation, or other text.\nAnswer:")
    variant={**row,"source_prompt_id":row["id"],"body":row["body"][:-len(ending)]+instruction,
             "candidates":codes,"ce_amount_mapping":mapping,"response_format":"single_token_amount_code"}
    variant.pop("id")
    variant["id"]="exploratory-"+digest(variant)
    return variant


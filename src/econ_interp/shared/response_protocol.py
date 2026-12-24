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

GRID_PROTOCOL = "empty_assistant_grid_letters_v2"
ASSISTANT_PROTOCOLS = {PROTOCOL, GRID_PROTOCOL}


def empty_prefill(row):
    return None if row.get("response_protocol") in ASSISTANT_PROTOCOLS else "Answer:"


def prompt_variants(row, protocol):
    if protocol != GRID_PROTOCOL:
        return [transform_prompt(row, protocol)]
    if row["split"] not in {"pilot", "profile", "train", "validation"}:
        raise Blocked("Grid response protocol refuses protected/unassigned inputs")
    if row.get("response_protocol") or row.get("source_prompt_id"):
        raise Blocked("Response protocol must be applied exactly once")
    if row["formal"]["kind"] in {"afriat", "seu", "belief"}:
        from econ_interp.shared.templates import grid_letter_versions
        rendered = grid_letter_versions(row)
    else:
        rendered = [transform_prompt(row, PROTOCOL)]
    variants = []
    for prompt in rendered:
        derived = {**prompt, "source_prompt_id": row["id"], "response_protocol": protocol}
        derived.pop("id")
        prefix = "exploratory-" if row["analysis"] == "exploratory" else ""
        variants.append({**derived, "id": prefix + digest(derived)})
    return variants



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


def authorize_grid(root, design_sha256):
    """Verify the signed, design-specific authorization for version two."""
    from pathlib import Path
    import yaml
    from econ_interp.shared.io import file_hash
    from econ_interp.stage0.profile.vendor import verify

    root = Path(root)
    path = root/"decisions/USER-grid-letters-v2-adoption.yaml"
    if not path.is_file():
        raise Blocked("Missing signed grid response protocol adoption record")
    record = yaml.safe_load(path.read_text())
    if (not isinstance(record, dict) or record.get("record_type") != "user_instruction_amendment"
            or record.get("response_protocol") != GRID_PROTOCOL or record.get("main_collection_authorized") is not True
            or not record.get("signed_by") or not record.get("signed_at")
            or not isinstance(record.get("approved_design_sha256"), list)
            or design_sha256 not in record["approved_design_sha256"]):
        raise Blocked("Grid protocol adoption does not authorize this design")
    approval = record.get("preregistration_approval")
    if not isinstance(approval, dict) or not approval.get("signed_by") or not approval.get("signed_at"):
        raise Blocked("Stage 0 preregistration amendment approval is missing")
    expected = {"policy": file_hash(root/"config/scientific-spec.yaml"), "gates": file_hash(root/"config/gates.yaml"),
                "bindings": file_hash(root/"config/analysis/profile-bindings.json"), "scorer": verify(root)["sha256"]}
    if record.get("approved_settings_sha256") != expected:
        raise Blocked("Grid adoption does not bind the current policy, thresholds, bindings and scorer")
    return {"decision_sha256": file_hash(path), "design_sha256": design_sha256}


def apply_protocol(root, run, config, records, selection, *, design_sha256=None, fixture_sha256=None):
    """Bind adopted protocol and derived IDs before preflight/resume checks."""
    if run.response_protocol=="legacy":
        return records,selection,None
    import yaml
    from pathlib import Path
    from copy import deepcopy
    from econ_interp.shared.io import file_hash
    if config.chat_template!="instruct" or config.leading_space is not False:
        raise Blocked("Adopted response protocol requires instruct mode and bare tokens")

    if run.response_protocol == GRID_PROTOCOL:
        binding = (authorize_grid(root, design_sha256) if fixture_sha256 is None
                   else {"fixture": True, "design_sha256": fixture_sha256})
        by_source = {row["id"]: prompt_variants(row, GRID_PROTOCOL) for row in records}
        mapping = {key: [r["id"] for r in prompts] for key, prompts in by_source.items()}
        changed = [r for prompts in by_source.values() for r in prompts]
        revised = deepcopy(selection)
        revised["selected_prompt_ids"] = sorted(r["id"] for r in changed)
        for unit in revised["units"].values():
            unit["prompt_ids"] = sorted(rid for i in unit["prompt_ids"] for rid in mapping[i])
        revised.update(response_protocol=GRID_PROTOCOL, source_selection=selection)
        binding.update(name=GRID_PROTOCOL, source_to_prompt_ids=mapping, prompt_maps_sha256=digest(changed))
        return changed, revised, binding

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



def grid_mass_by_template(rows, floor):
    from collections import defaultdict
    from statistics import mean

    grouped = defaultdict(list)
    for row in rows:
        prompt, result = row["prompt"], row["readout"]
        template = prompt["template"]
        if "steps" in result:
            for i, step in enumerate(result["steps"]):
                stage = "conditional" if i else "first"
                grouped[(template, prompt["formal"]["kind"], stage)].append(step["valid_label_mass"])
        elif "valid_label_mass" in result:
            grouped[(template, "choice", "first")].append(result["valid_label_mass"])
    return {"/".join(key): {"mean": mean(values), "minimum": min(values), "count": len(values),
                            "threshold": floor, "at_or_above_floor": mean(values) >= floor}
            for key, values in sorted(grouped.items())}


def collection_summary(rows, *, floor=None):
    if rows and rows[0]['prompt'].get('response_protocol') == GRID_PROTOCOL:
        return {'response_protocol': GRID_PROTOCOL, 'scientific_gate_evidence': False,
                'prompt_count': len(rows), 'valid_mass_by_template': grid_mass_by_template(rows, floor)}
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


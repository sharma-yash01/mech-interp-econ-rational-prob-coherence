# Wiring: Runs explicit exploratory single-token CE-code diagnostics via the shared
# tokenizer/readout; exports descriptive evidence. Called by econ_interp.cli, econ_interp.shared.diagnostics.
"""Exploratory CE elicitation with one-token codes for the complete dollar grid.

One prompt forward scores every code. No generation, residual capture, fitting,
production adoption or scientific gate is performed here.
"""
from pathlib import Path
import math
import statistics
import time

from econ_interp.shared.config import RunConfig
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, write_json
from econ_interp.shared.models.adapters import load_model, load_tokenizer, tokenize, validate_labels
from econ_interp.shared.readout.choice import next_token_logits, vocabulary_diagnostic
from econ_interp.shared.readout.teacher_forced import encode_candidates
from econ_interp.shared.runtime import inspect_runtime, require_headroom, synchronize
from econ_interp.shared.profile_grid import grid


def select_all_ce(records, selection):
    from econ_interp.shared.choice_validation import select_all_choices
    # Reuse complete reference/pilot checks, not the choice-only inference path.
    _, details=select_all_choices(records,selection)
    rows=sorted((r for r in records if not r["labels"]),key=lambda r:(r["problem_id"],r["id"]))
    if not rows or any(r["formal"]["kind"]!="ce" or not r["candidates"] for r in rows):
        raise Blocked("CE diagnostic requires existing CE items only")
    if any(sum(r["id"] in unit["prompt_ids"] for r in rows)!=1 for unit in selection["units"].values()):
        raise Blocked("CE diagnostic requires exactly one CE item in every reference unit")
    return rows,{"rule":"all existing CE items in the original pilot units, sorted by problem/id",
        "parent_units":selection["units"],"unit_count":details["unit_count"],
        "selected_prompt_ids":[r["id"] for r in rows],"ce_count":len(rows),
        "excluded_choice_count":len(records)-len(rows)}


def authorization(root, reference_identity, selection, config):
    import yaml
    path=Path(root)/"decisions/USER-2026-11-22-ce-single-token-diagnostic.yaml"
    if not path.is_file():
        raise Blocked("Missing user instruction record for single-token CE diagnostic")
    decision=yaml.safe_load(path.read_text())
    expected={"record_type":"user_instruction_amendment","diagnostic_variant":"ce_amount_codes",
              "implementation_authorized":True,"user_run_authorized":True,"production_adoption_authorized":False}
    if not isinstance(decision,dict) or any(decision.get(k)!=v for k,v in expected.items()):
        raise Blocked("CE instruction record does not authorize this diagnostic")
    scope=decision.get("scope",{})
    if (scope.get("reference_identity")!=reference_identity or scope.get("ce_count")!=selection["ce_count"]
            or scope.get("unit_count")!=selection["unit_count"] or scope.get("capture")!="off"
            or scope.get("free_generation") is not False or scope.get("complete_collection") is not False
            or scope.get("assistant_prefill")!="empty" or scope.get("amount_grid")!=grid("ce")
            or scope.get("response_codes")!=list("ABCDEFGHIJKLMNOPQRSTU")):
        raise Blocked("CE inputs do not match the authorized reference/scope")
    if config.chat_template!="instruct" or config.leading_space is not False:
        raise Blocked("CE code diagnostic requires instruct mode and bare single-token codes")
    return {"decision_path":str(path),"decision_sha256":file_hash(path),"scope":scope}


def steer_prompt(row, scope):
    from econ_interp.shared.response_protocol import ce_amount_prompt
    if row["split"]!="pilot":
        raise Blocked("CE diagnostic admits pilot items only")
    return ce_amount_prompt(row,scope)


def encode_variant(tokenizer, row, baseline, config, scope):
    from econ_interp.shared.models.adapters import label_ids
    original=tokenize(tokenizer,row,config)
    original_menu=encode_candidates(tokenizer,original["text"],row["candidates"],config.leading_space)
    if original!=baseline["encoding"] or original_menu!=baseline["candidate_encodings"]:
        raise Blocked("Retokenized reference CE prompt/menu differs from saved encodings")
    variant=steer_prompt(row,scope)
    encoding=tokenize(tokenizer,variant,config,assistant_prefill=None)
    codes=variant["candidates"]
    ids=label_ids(tokenizer,codes,False,encoding["text"])
    menus=encode_candidates(tokenizer,encoding["text"],codes,False)
    for token_id,trajectory in zip(ids,menus):
        if (trajectory["input_ids"][:trajectory["prefix_length"]]!=encoding["input_ids"]
                or trajectory["input_ids"][trajectory["prefix_length"]:]!=[token_id]):
            raise Blocked("Every CE answer must be exactly one token on the immutable inference prefix")
    validate_labels(tokenizer,config,encoding["text"])
    return {"prompt":variant,"encoding":encoding,"candidate_encodings":menus,"response_token_ids":ids}


def summarize_menu(diagnostic, mapping):
    labels=diagnostic["labels"]
    if len(labels)!=len(mapping) or not labels:
        raise ValueError("CE summary requires the complete mapped menu")
    # Normalize stably even when allowed mass underflows. Keep absolute mass visible.
    peak=max(t["logit"] for t in labels)
    weights=[math.exp(t["logit"]-peak) for t in labels]
    denominator=sum(weights)
    rows=[{**m,"token_id":t["id"],"probability":t["probability"],
           "log_probability":t["log_probability"],"conditional_probability":w/denominator}
          for m,t,w in zip(mapping,labels,weights)]
    best=[r for r,t in zip(rows,labels) if t["logit"]==peak]
    top=diagnostic["top_tokens"][0]
    return {"allowed_answer_mass":diagnostic["valid_label_mass"],
            "log_allowed_answer_mass":diagnostic["log_valid_mass"],
            "conditional_mean_dollars":sum(r["amount_dollars"]*r["conditional_probability"] for r in rows),
            "argmax_codes":[r["code"] for r in best],"argmax_amounts_dollars":[r["amount_dollars"] for r in best],
            "unconstrained_top_token":top,"unconstrained_top_is_allowed":top["id"] in {t["id"] for t in labels},
            "normalization_audit":diagnostic["normalization_audit"],"menu":rows,
            "interpretation":"Conditional mean is descriptive; low allowed mass invalidates a confident format claim."}


def execute(root, reference, output, *, top_k=10, plan_only=False):
    from econ_interp.shared.diagnostics import prepare
    run,config,rows,saved,manifest,output=prepare(root,reference,output,top_k,all_pilot_ce=True)
    auth=authorization(root,manifest["reference_identity"],manifest["selection"],config)
    variants=[steer_prompt(r,auth["scope"]) for r in rows]
    if plan_only:
        return {"status":"DIAGNOSTIC_PLAN_ONLY","prompt_count":len(rows),"amount_count":len(variants[0]["candidates"]),
                "response_codes":variants[0]["candidates"],"tokenizer_verified":False,"model_loaded":False,
                "files_written":False,"unit_count":manifest["selection"]["unit_count"],"output":str(output)}
    manifest.pop("identity")
    manifest.update(kind="partial_ce_single_token_diagnostic",prompt_condition=auth,
        changed_factor="CE instruction and one-token amount codes; empty assistant; original dollar grid/lotteries",
        ce_scoring="all mapped one-token candidates scored from one prompt forward; conditional mean in dollars")
    manifest["identity"]=digest(manifest)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"exploratory-manifest.json",manifest)
    results=[]; started=time.monotonic()
    def status(value, **extra):
        obj={"status":value,"identity":manifest["identity"],"completed_prompt_forwards":len(results),**extra}
        write_json(output/"exploratory-status.json",obj)
        return obj
    status("RUNNING")
    try:
        tokenizer=load_tokenizer(config)
        validate_labels(tokenizer,config)
        encoded=[encode_variant(tokenizer,r,b,config,auth["scope"]) for r,b in zip(rows,saved)]
        manifest.pop("identity")
        manifest["variant_prompts"]=encoded
        manifest["identity"]=digest(manifest)
        write_json(output/"exploratory-manifest.json",manifest)
        status("RUNNING",tokenizer_verified=True)
        print(f"CE tokenizer verified: {len(encoded)} pilot prompts; {len(variants[0]['candidates'])} distinct one-token answers each; complete original dollar grid",flush=True)
        runtime=inspect_runtime(run.device,run.precision)
        if runtime!=manifest["reference_runtime"]:
            raise Blocked("Runtime differs from reference; preserve reference runtime")
        require_headroom(run.device,run.minimum_free_memory_bytes)
        print(f"Loading {config.hf_id}@{config.revision} on {run.device}/{run.precision}; {len(rows)} forwards, capture off",flush=True)
        model,tokenizer=load_model(config,run.device,run.precision,tokenizer=tokenizer)
        if any(len(e["encoding"]["input_ids"])>model.config.max_position_embeddings for e in encoded):
            raise Blocked("CE diagnostic exceeds context; truncation is forbidden")
        for item in encoded:
            require_headroom(run.device,run.minimum_free_memory_bytes)
            logits=next_token_logits(model,item["encoding"],run.device)
            synchronize(run.device)
            diagnostic=vocabulary_diagnostic(logits,tokenizer,item["response_token_ids"],[],top_k,
                                              atol=run.readout_atol,rtol=run.readout_rtol)
            del logits
            # The first two CE codes are amounts, not a binary economic contrast.
            diagnostic["production_readout"].pop("logit_gap")
            row=item["prompt"]
            summary=summarize_menu(diagnostic,row["ce_amount_mapping"])
            result={"id":row["id"],"source_prompt_id":row["source_prompt_id"],"problem_id":row["problem_id"],
                    "analysis":"exploratory","summary":summary,"diagnostic":diagnostic}
            results.append(result)
            write_json(output/(row["id"]+".json"),result)
            status("RUNNING",requested_prompt_forwards=len(rows))
            print(f"CE {len(results)}/{len(rows)}: mass={summary['allowed_answer_mass']:.9g}; "
                  f"top={summary['unconstrained_top_token']['text_escaped']}; "
                  f"allowed={summary['unconstrained_top_is_allowed']}; conditional mean=${summary['conditional_mean_dollars']:.6g}",flush=True)
        masses=[r["summary"]["allowed_answer_mass"] for r in results]
        summary={"analysis":"exploratory","identity":manifest["identity"],"formal_gate_result":None,
            "scientific_gate_evidence":False,"complete_collection":False,"prompt_count":len(results),
            "amount_mapping":encoded[0]["prompt"]["ce_amount_mapping"],
            "allowed_answer_mass":{"minimum":min(masses),"mean":statistics.mean(masses),"maximum":max(masses)},
            "unconstrained_top_outside_menu_count":sum(not r["summary"]["unconstrained_top_is_allowed"] for r in results),
            "normalization_disagreement_count":sum(not all(r["summary"]["normalization_audit"][k] for k in ("mass_agrees","log_mass_agrees")) for r in results),
            "items":[{"source_prompt_id":r["source_prompt_id"],**{k:v for k,v in r["summary"].items() if k not in ("menu","interpretation")}} for r in results],
            "next_step":"Review absolute code mass and all item distributions before adopting the CE format; no CE gate threshold is introduced."}
        write_json(output/"exploratory-ce-summary.json",summary)
        write_json(output/"exploratory-report.json",{"status":"EXPLORATORY_DIAGNOSTIC_COMPLETE",
            "identity":manifest["identity"],"analysis":"exploratory","complete_collection":False,
            "scientific_gate_evidence":False,"conclusion":"unresolved","runtime":runtime,
            "prompt_forward_count":len(results),"elapsed_seconds":time.monotonic()-started,
            "capture":"off","summary":summary,"results":results})
        return status("EXPLORATORY_DIAGNOSTIC_COMPLETE",summary=str(output/"exploratory-ce-summary.json"),
                      report=str(output/"exploratory-report.json"))
    except BaseException as exc:
        status("INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED",reason=str(exc))
        raise


def from_arguments(args):
    forbidden=set(vars(args)) & (set(RunConfig.model_fields)-{"output_path"})
    if args.config is not None or args.dotted or forbidden or args.assistant_prefill is not None or args.all_pilot_choices:
        raise ValueError("CE diagnostic inherits reference settings and its recorded prompt condition")
    if args.reference_run is None or not getattr(args,"output_path",None):
        raise ValueError("--diagnose-ce-single-token requires --reference-run and --output-path")
    return execute(args.root,args.reference_run,args.output_path,
                   top_k=10 if args.top_k is None else args.top_k,plan_only=args.diagnostic_plan_only)

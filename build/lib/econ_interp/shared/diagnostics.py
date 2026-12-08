# Wiring: Runs explicit exploratory next-token diagnostics on saved pilot selections; reuses
# collection encoding/readout and writes diagnostic reports. Called by econ_interp.shared.ce_diagnostic, econ_interp.cli,
# among other consumers.
"""Iteration 1: a partial, capture-off view of an existing exploratory pilot.

No collection completion, economic score, gate verdict or archive access is
produced. Selection uses only source IDs and presentation metadata.
"""
import math
from pathlib import Path
import time

from econ_interp.shared.collection import inputs, authorize, implementation_blockers
from econ_interp.shared.config import RunConfig, require_step
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.models.adapters import load_model, load_tokenizer, tokenize, validate_labels
from econ_interp.shared.readout.choice import next_token_logits, vocabulary_diagnostic
from econ_interp.shared.readout.teacher_forced import encode_candidates
from econ_interp.shared.runtime import inspect_runtime, synchronize, reset_peak, memory, require_headroom


SELECTION_RULE = ("lexicographically first existing dependency-unit ID; first canonical "
                  "forward A/B prompt by (problem_id, template, id); matched numeric "
                  "forward and linked CE with the same problem/template")


def select_prompts(records, selection):
    if not records or any(r["split"]!="pilot" for r in records):
        raise Blocked("Next-token diagnostic admits only existing pilot prompts")
    if not selection["units"]:
        raise Blocked("Reference contains no complete pilot units")
    unit_id=sorted(selection["units"])[0]
    unit=selection["units"][unit_id]
    rows=[r for r in records if r["id"] in unit["prompt_ids"]]
    if sorted(r["id"] for r in rows)!=sorted(unit["prompt_ids"]):
        raise Blocked("Diagnostic parent unit is incomplete")
    canonical=sorted((r for r in rows if r["frame"]=="canonical" and
                      r["order"]=="forward" and r["labels"]==["A","B"]),
                     key=lambda r:(r["problem_id"],r["template"],r["id"]))
    if not canonical:
        raise Blocked("First pilot unit has no canonical forward A/B prompt")
    choice=canonical[0]
    linked=[r for r in rows if r["problem_id"]==choice["problem_id"] and r["template"]==choice["template"]]
    numeric=[r for r in linked if r["frame"]=="labels" and r["order"]==choice["order"] and r["labels"]==["1","2"]]
    ce=[r for r in linked if not r["labels"] and r["candidates"]]
    if len(numeric)!=1 or len(ce)!=1:
        raise Blocked("First pilot unit needs one matched numeric choice and one linked CE")
    return [choice,numeric[0],ce[0]],{"rule":SELECTION_RULE,"parent_unit_id":unit_id,
        "parent_unit":unit,"selected_prompt_ids":[choice["id"],numeric[0]["id"],ce[0]["id"]]}


def _saved_record(reference, prompt_id):
    key=prompt_id if prompt_id.startswith("exploratory-") else "exploratory-"+prompt_id
    path=reference/"records"/("exploratory-"+digest(key)+".json")
    obj=read_json(path)
    if obj["id"]!=key or obj["sha256"]!=digest(obj["record"]):
        raise Blocked("Corrupt reference behavioral record")
    return obj["record"],file_hash(path)


def prepare(root, reference, output, top_k, *, all_pilot_choices=False, all_pilot_ce=False):
    """Check identities and choose inputs without importing Torch or loading assets."""
    require_step("collect.pilot-inference")
    root=Path(root).resolve(); reference=(root/reference).resolve(); output=(root/output).resolve()
    if type(top_k) is not int or top_k<1:
        raise ValueError("top-k must be a positive integer")
    if (not output.name.startswith("exploratory") or output==reference or
            output.is_relative_to(reference) or reference.is_relative_to(output)):
        raise Blocked("Use a separate exploratory output directory outside the reference run")
    if output.exists():
        raise Blocked("Diagnostic output already exists; use a fresh directory (no overwrite/resume)")
    original=RunConfig.model_validate(read_json(reference/"resolved_config.json"))
    if (original.phase!="pilot-inference" or original.purpose!="exploratory" or
            original.context_mode!="independent" or original.batch_size!=1):
        raise Blocked("Reference must be an independent, batch-one exploratory pilot")
    binding=read_json(reference/"records/identity.json")
    prior=binding["inputs"]
    complete=read_json(reference/"complete.json")
    if (binding["hash"]!=digest(prior) or complete.get("identity")!=binding["hash"] or
            complete.get("status")!="COMPLETE_EXPLORATORY" or
            original.model_dump(exclude={"resume"})!=prior["run"]):
        raise Blocked("Reference identity/configuration/completion mismatch")
    values=original.model_dump()
    values.update(output_path=str(output),capture="off",recording={},resume=False)
    run=RunConfig.model_validate(values)
    blockers=implementation_blockers(run)
    if blockers:
        raise Blocked("; ".join(blockers))
    model,records,identity=inputs(root,run)
    identity["authorization"]=authorize(root,model,run)
    for key in ("model","stimuli_manifest","selection","dependency_lock_sha256","gates_sha256","splits_sha256"):
        if identity[key]!=prior[key]:
            raise Blocked(f"Reference changed: {key}; iteration 1 must preserve baseline inputs")
    if complete["prompt_count"]!=len(records):
        raise Blocked("Reference completion does not cover the full selected pilot")
    if all_pilot_choices and all_pilot_ce:
        raise ValueError("Choose one diagnostic scope")
    if all_pilot_ce:
        from econ_interp.shared.ce_diagnostic import select_all_ce
        selected,selection=select_all_ce(records,identity["selection"])
    elif all_pilot_choices:
        from econ_interp.shared.choice_validation import select_all_choices
        selected,selection=select_all_choices(records,identity["selection"])
    else:
        selected,selection=select_prompts(records,identity["selection"])
    saved=[]; hashes={}
    for row in selected:
        baseline,h=_saved_record(reference,row["id"])
        if (baseline["prompt"]!=row or baseline["id"]!=row["id"] or baseline["split"]!="pilot" or
                baseline["model_revision"]!=model.revision or baseline["tokenizer_revision"]!=model.tokenizer_revision):
            raise Blocked("Saved prompt/model differs from eligible source")
        saved.append(baseline); hashes[row["id"]]=h
    manifest={"schema_version":1,"analysis":"exploratory","kind":"partial_next_token_diagnostic",
              "scientific_gate_evidence":False,"analysis_authorized":False,"capture":"off",
              "complete_collection":False,"ce_scoring":"first-token inspection only; no CE menu score",
              "changed_factor":"observability only; residual capture disabled",
              "reference_run":str(reference),"reference_identity":binding["hash"],
              "reference_file_hashes":{name:file_hash(reference/name) for name in
                                      ("resolved_config.json","complete.json","records/identity.json")},
              "reference_record_hashes":hashes,"reference_runtime":prior["runtime"],
              "resolved_config":run.model_dump(),"current_inputs":identity,
              "selection":selection,"top_k":top_k,
              "prompts":[{"prompt":r,"saved_encoding":b["encoding"],
                          "saved_candidate_encodings":b["candidate_encodings"]} for r,b in zip(selected,saved)]}
    if all_pilot_choices:
        manifest.update(kind="partial_extended_choice_validation",ce_scoring="excluded; choice-only diagnostic")
    manifest["identity"]=digest(manifest)
    return run,model,selected,saved,manifest,output


def compare_baseline(diagnostic, baseline, *, atol, rtol):
    prior=baseline["readout"]
    if diagnostic["production_readout"] is not None:
        actual=diagnostic["production_readout"]
        differences=[a-b for a,b in zip(actual["label_logits"],prior["label_logits"])]
        old_mass=prior["valid_label_mass"]
        old_log_mass=math.log(old_mass) if old_mass>0 else None
        return {"prior_label_logits":prior["label_logits"],"label_logit_differences":differences,
                "label_logits_agree":len(actual["label_logits"])==len(prior["label_logits"]) and all(
                    math.isclose(a,b,abs_tol=atol,rel_tol=rtol) for a,b in zip(actual["label_logits"],prior["label_logits"])),
                "logit_gap_difference":actual["logit_gap"]-prior["logit_gap"],
                "prior_valid_label_mass":old_mass,"prior_log_valid_mass":old_log_mass,
                "log_mass_difference":diagnostic["log_valid_mass"]-old_log_mass if old_log_mass is not None else None,
                "log_mass_agrees":math.isclose(diagnostic["log_valid_mass"],old_log_mass,abs_tol=atol,rel_tol=rtol)
                    if old_log_mass is not None else None,
                "atol":atol,"rtol":rtol}
    tokens={t["id"]:t for t in diagnostic["candidate_first_tokens"]}
    if len(baseline["candidate_encodings"])!=len(prior["token_log_probabilities"]):
        raise Blocked("Reference CE first-token records do not cover the full menu")
    comparisons=[]
    for trajectory,previous in zip(baseline["candidate_encodings"],prior["token_log_probabilities"]):
        token_id=trajectory["input_ids"][trajectory["prefix_length"]]
        current=tokens[token_id]["log_probability"]
        comparisons.append({"candidate":trajectory["candidate"],"first_token_id":token_id,
                            "prior_first_token_log_probability":previous[0],
                            "log_probability_difference":current-previous[0],
                            "agrees":math.isclose(current,previous[0],abs_tol=atol,rel_tol=rtol)})
    return {"ce_first_token_comparisons":comparisons,"atol":atol,"rtol":rtol,
            "note":"Original CE used candidate-length forwards; prompt-only forward may differ numerically"}


def empty_prefill_condition(root, config):
    """Record the user's narrow DEF-4 diagnostic exception; never select it."""
    import yaml
    if config.chat_template!="instruct" or config.leading_space is not False:
        raise Blocked("Empty assistant diagnostic requires instruct mode and the original bare labels")
    path=Path(root)/"decisions/USER-2026-11-22-empty-assistant-diagnostic.yaml"
    if not path.is_file():
        raise Blocked("Missing user decision for the empty assistant diagnostic")
    decision=yaml.safe_load(path.read_text())
    required={"record_type":"user_instruction_amendment","diagnostic_variant":"empty_assistant",
              "implementation_authorized":True,"user_run_authorized":True,"production_adoption_authorized":False}
    if not isinstance(decision,dict) or any(decision.get(k)!=v for k,v in required.items()):
        raise Blocked("User decision does not authorize this empty assistant diagnostic")
    return {"name":"empty_assistant","assistant_prefill":None,"add_generation_prompt":True,
            "free_generation":False,"decision_path":str(path),"decision_sha256":file_hash(path),
            "production_adoption_authorized":False}


def empty_prefill_encoding(tokenizer, row, config, baseline_encoding):
    encoding=tokenize(tokenizer,row,config,assistant_prefill=None)
    # Verify the tokenizer retained the *entire* rendered system/user/header
    # context. Only the literal assistant prefill may disappear, not a newline
    # or hidden system message. Tokenize the full revised text normally.
    if baseline_encoding["text"]!=encoding["text"]+"Answer:":
        raise Blocked("Empty assistant rendering changes more than the Answer: prefill")
    for key in ("body_start","sites","label_ids"):
        if encoding[key]!=baseline_encoding[key]:
            raise Blocked(f"Empty assistant rendering changes {key}")
    validate_labels(tokenizer,config,encoding["text"])
    return encoding


def compare_prompt_variant(diagnostic, baseline):
    """Changes are the experiment's measurements, not reproduction failures."""
    prior=baseline["readout"]
    result={"comparison_kind":"prompt_condition_effect","expected_to_reproduce_baseline":False}
    if diagnostic["production_readout"] is not None:
        old_mass=prior["valid_label_mass"]
        new_mass=diagnostic["valid_label_mass"]
        result.update(prior_valid_label_mass=old_mass,valid_label_mass=new_mass,
                      valid_label_mass_difference=new_mass-old_mass,
                      valid_label_mass_ratio=new_mass/old_mass if old_mass else None,
                      log_valid_mass_difference=diagnostic["log_valid_mass"]-math.log(old_mass) if old_mass else None,
                      prior_logit_gap=prior["logit_gap"],
                      logit_gap_difference=diagnostic["production_readout"]["logit_gap"]-prior["logit_gap"],
                      label_logit_differences=[a-b for a,b in zip(diagnostic["production_readout"]["label_logits"],prior["label_logits"])])
        old_scores=prior["label_logits"]; new_scores=diagnostic["production_readout"]["label_logits"]
        old_tied=[i for i,v in enumerate(old_scores) if v==max(old_scores)]
        new_tied=[i for i,v in enumerate(new_scores) if v==max(new_scores)]
        result.update(prior_argmax_index=old_tied[0],argmax_index=new_tied[0],
                      prior_tied_indices=old_tied,tied_indices=new_tied,
                      argmax_changed=old_tied[0]!=new_tied[0],tie_rule="first in declared label order; ties retained")
    else:
        tokens={t["id"]:t for t in diagnostic["candidate_first_tokens"]}
        if len(baseline["candidate_encodings"])!=len(prior["token_log_probabilities"]):
            raise Blocked("Reference CE first-token records do not cover the full menu")
        result["ce_first_token_comparisons"]=[]
        for trajectory,previous in zip(baseline["candidate_encodings"],prior["token_log_probabilities"]):
            token_id=trajectory["input_ids"][trajectory["prefix_length"]]
            token=tokens[token_id]
            result["ce_first_token_comparisons"].append({"candidate":trajectory["candidate"],"first_token_id":token_id,
                "prior_first_token_probability":math.exp(previous[0]),"first_token_probability":token["probability"],
                "prior_first_token_log_probability":previous[0],
                "log_probability_difference":token["log_probability"]-previous[0]})
    return result


def execute(root, reference, output, *, top_k=10, plan_only=False, assistant_prefill="answer",all_pilot_choices=False):
    if assistant_prefill not in ("answer","empty"):
        raise ValueError("Unsupported diagnostic assistant prefill")
    if all_pilot_choices and assistant_prefill!="empty":
        raise ValueError("--all-pilot-choices requires --assistant-prefill empty")
    started=time.monotonic()
    run,config,records,saved,manifest,output=prepare(root,reference,output,top_k,all_pilot_choices=all_pilot_choices)
    variant=assistant_prefill=="empty"
    if variant:
        manifest.pop("identity")
        manifest.update(iteration=4,prompt_condition=empty_prefill_condition(root,config),
                        changed_factor="assistant Answer: prefill removed; original user/system context retained; capture off")
        manifest["identity"]=digest(manifest)
    selection=manifest["selection"]
    if all_pilot_choices:
        import yaml
        from econ_interp.shared.choice_validation import authorization
        manifest.pop("identity")
        manifest["extended_choice_authorization"]=authorization(root,manifest["reference_identity"],selection,records)
        requirement=yaml.safe_load((Path(root)/"config/gates.yaml").read_text())["behavior"]["valid_label_mass_min"]
        if type(requirement) not in (int,float) or not 0<=requirement<=1:
            raise Blocked("Invalid configured valid-label mass requirement")
        manifest["descriptive_valid_label_mass_requirement"]=requirement
        manifest["identity"]=digest(manifest)
        print(f"Exploratory choice validation: {selection['unit_count']} pilot units; {len(records)} choices; CE excluded",flush=True)
    else:
        print(f"Exploratory diagnostic: {selection['parent_unit_id']}\nRule: {SELECTION_RULE}",flush=True)
    for row in records:
        print(f"  {row['id']}  {row['frame']} / {row['order']} / {'choice' if row['labels'] else 'CE prefix'}",flush=True)
    if plan_only:
        return {"status":"DIAGNOSTIC_PLAN_ONLY","model":config.hf_id,"revision":config.revision,
                "device":run.device,"precision":run.precision,"capture":"off","top_k":top_k,
                "assistant_prefill":assistant_prefill,
                "all_pilot_choices":all_pilot_choices,"prompt_count":len(records),
                "selection":selection,"output":str(output),"model_loaded":False,"files_written":False}
    # Atomic directory claim: never overwrite a prior diagnostic or its reference.
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"exploratory-manifest.json",manifest)
    write_json(output/"exploratory-status.json",{"status":"RUNNING","identity":manifest["identity"]})
    timings={"input_verification_seconds":time.monotonic()-started}
    results=[]
    try:
        runtime=inspect_runtime(run.device,run.precision)
        if runtime!=manifest["reference_runtime"]:
            changed=[key for key in set(runtime)|set(manifest["reference_runtime"])
                     if runtime.get(key)!=manifest["reference_runtime"].get(key)]
            raise Blocked(f"Runtime differs from reference ({', '.join(sorted(changed))}); preserve reference runtime")
        clock=time.monotonic()
        tokenizer=load_tokenizer(config)
        validate_labels(tokenizer,config)
        encodings=[]; menus=[]
        for row,baseline in zip(records,saved):
            encoding=tokenize(tokenizer,row,config)
            candidates=encode_candidates(tokenizer,encoding["text"],row["candidates"],config.leading_space) if row["candidates"] else []
            if encoding!=baseline["encoding"] or candidates!=baseline["candidate_encodings"]:
                raise Blocked("Retokenized prompt/candidates differ from exact saved encodings")
            if variant:
                encoding=empty_prefill_encoding(tokenizer,row,config,baseline["encoding"])
                candidates=encode_candidates(tokenizer,encoding["text"],row["candidates"],config.leading_space) if row["candidates"] else []
            encodings.append(encoding); menus.append(candidates)
        if variant:
            # Bind revised IDs, positions, offsets and full candidate metadata
            # before any model forward; no old archive/replay identity is reused.
            manifest.pop("identity")
            manifest["variant_prompts"]=[{"prompt_id":r["id"],"encoding":e,"candidate_encodings":c,
                                          "encoding_sha256":digest(e)} for r,e,c in zip(records,encodings,menus)]
            manifest["identity"]=digest(manifest)
            write_json(output/"exploratory-manifest.json",manifest)
            write_json(output/"exploratory-status.json",{"status":"RUNNING","identity":manifest["identity"]})
        timings["tokenizer_load_and_verification_seconds"]=time.monotonic()-clock
        require_headroom(run.device,run.minimum_free_memory_bytes)
        print(f"Loading {config.hf_id}@{config.revision} on {run.device}/{run.precision}; assistant_prefill={assistant_prefill}; {len(records)} forwards, capture off",flush=True)
        clock=time.monotonic()
        model,tokenizer=load_model(config,run.device,run.precision,tokenizer=tokenizer)
        synchronize(run.device)
        timings["model_load_seconds"]=time.monotonic()-clock
        require_headroom(run.device,run.minimum_free_memory_bytes)
        if any(len(e["input_ids"])>model.config.max_position_embeddings for e in encodings):
            raise Blocked("Diagnostic prompt exceeds context; truncation is forbidden")
        reset_peak(run.device)
        memory_samples=[memory(run.device)]
        for row,encoding,candidates,baseline in zip(records,encodings,menus,saved):
            require_headroom(run.device,run.minimum_free_memory_bytes)
            synchronize(run.device); clock=time.monotonic()
            logits=next_token_logits(model,encoding,run.device)
            synchronize(run.device); forward_seconds=time.monotonic()-clock
            memory_samples.append(memory(run.device))
            first_ids=sorted({t["input_ids"][t["prefix_length"]] for t in candidates})
            clock=time.monotonic()
            diagnostic=vocabulary_diagnostic(logits,tokenizer,encoding["label_ids"],first_ids,top_k,
                                              atol=run.readout_atol,rtol=run.readout_rtol)
            del logits
            inspection_seconds=time.monotonic()-clock
            record={"id":row["id"],"analysis":"exploratory","problem_id":row["problem_id"],
                    "frame":row["frame"],"order":row["order"],"template":row["template"],
                    "encoding":encoding,"prompt_sha256":digest(encoding["text"]),
                    "prompt_suffix_escaped":ascii(encoding["text"][-160:]),
                    "final_token_id":encoding["input_ids"][-1],
                    "final_token_text_escaped":ascii(tokenizer.decode([encoding["input_ids"][-1]],clean_up_tokenization_spaces=False)),
                    "final_token_offset":encoding["offsets"][-1],
                    "candidate_first_token_mapping":[{"candidate":t["candidate"],
                        "token_id":t["input_ids"][t["prefix_length"]]} for t in candidates],
                    "diagnostic":diagnostic,"baseline_comparison":compare_prompt_variant(diagnostic,baseline) if variant else compare_baseline(diagnostic,baseline,atol=run.readout_atol,rtol=run.readout_rtol),
                    "forward_seconds":forward_seconds,"inspection_seconds":inspection_seconds}
            results.append(record)
            write_json(output/("exploratory-"+digest(row["id"])+".json"),record)
            if all_pilot_choices:
                write_json(output/"exploratory-status.json",{"status":"RUNNING","identity":manifest["identity"],
                           "completed_prompt_forwards":len(results),"requested_prompt_forwards":len(records)})
            print(f"\n{row['frame']} / {'choice' if row['labels'] else 'CE prefix'}: {row['id']}",flush=True)
            print(f"  suffix={record['prompt_suffix_escaped']}")
            print(f"  label mass={diagnostic['valid_label_mass']}  log mass={diagnostic['log_valid_mass']}  top-{top_k} mass={diagnostic['top_k_mass']:.8g}")
            for token in diagnostic["top_tokens"]:
                print(f"  {token['id']:>7} {token['text_escaped']:<22} logit={token['logit']:.7g} p={token['probability']:.7g} cumulative={token['cumulative_probability']:.7g}")
            for token in diagnostic["labels"]+diagnostic["candidate_first_tokens"]:
                print(f"  inspected {token['text_escaped']} id={token['id']} rank={token['rank']} p={token['probability']:.7g}")
            print(f"  normalization audit={diagnostic['normalization_audit']}",flush=True)
            comparison=record["baseline_comparison"]
            if variant and row["labels"]:
                print(f"  condition effect: label mass {comparison['prior_valid_label_mass']:.7g} -> {comparison['valid_label_mass']:.7g}; log-mass change={comparison['log_valid_mass_difference']}",flush=True)
            elif variant:
                first=comparison["ce_first_token_comparisons"][0]
                print(f"  condition effect: first CE candidate's initial token probability {first['prior_first_token_probability']:.7g} -> {first['first_token_probability']:.7g}",flush=True)
            elif row["labels"]:
                print(f"  baseline: label_logits_agree={comparison['label_logits_agree']} log_mass_agrees={comparison['log_mass_agrees']} log_mass_difference={comparison['log_mass_difference']}",flush=True)
            else:
                print(f"  baseline: all CE first-token comparisons agree={all(c['agrees'] for c in comparison['ce_first_token_comparisons'])}",flush=True)
        timings.update(prompt_forward_seconds=sum(r["forward_seconds"] for r in results),
                       vocabulary_inspection_seconds=sum(r["inspection_seconds"] for r in results),
                       numerical_menu_scoring_seconds=0.0,capture_seconds=0.0,
                       total_seconds=time.monotonic()-started)
        report={"status":"EXPLORATORY_DIAGNOSTIC_COMPLETE","identity":manifest["identity"],
                "analysis":"exploratory","complete_collection":False,"scientific_gate_evidence":False,
                "conclusion":"unresolved","next_step":("Review the empty-assistant condition effect; three prompts do not establish production eligibility."
                    if variant else "Review token mass and baseline comparisons before choosing iteration 2 or 6"),
                "runtime":runtime,"model":config.model_dump(),"selection":selection,
                "capture":"off","prompt_forward_count":len(results),"timings":timings,
                "memory_samples":memory_samples,
                "peak_sampled_host_rss_bytes":max(m["host_rss_bytes"] for m in memory_samples),
                "peak_sampled_device_allocated_bytes":max((m["device_allocated_bytes"] or 0) for m in memory_samples),
                "memory_note":"MPS/CPU have sampled memory only; samples do not measure transient peaks. CUDA peak is in memory_samples.",
                "results":results}
        if variant:
            report.update(iteration=4,prompt_condition=manifest["prompt_condition"])
        if all_pilot_choices:
            from econ_interp.shared.choice_validation import summarize
            summary=summarize(results,requirement)
            summary.update(identity=manifest["identity"],reference_identity=manifest["reference_identity"],
                           unit_count=selection["unit_count"])
            report.update(scope="all_pilot_choices",choice_summary=summary,
                          next_step="Review all presentation masses and normalization checks; CE remains unresolved and production adoption is pending.")
            write_json(output/"exploratory-choice-summary.json",summary)
            stats=summary["overall"]
            print(f"\nChoice summary: count={stats['count']} min={stats['minimum']:.8g} mean={stats['mean']:.8g} below configured requirement={stats['below_requirement_count']} normalization disagreements={stats['normalization_disagreement_count']} changed argmax={stats['changed_argmax_count']}",flush=True)
        report_path=output/"exploratory-report.json"
        write_json(report_path,report)
        status={"status":report["status"],"identity":manifest["identity"],"report":str(report_path),
                "output_bytes_before_status":sum(p.stat().st_size for p in output.iterdir() if p.is_file())}
        if all_pilot_choices:
            status.update(summary=str(output/"exploratory-choice-summary.json"),prompt_forward_count=len(results))
        write_json(output/"exploratory-status.json",status)
        return status
    except BaseException as exc:
        write_json(output/"exploratory-status.json",{"status":"INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED",
                   "identity":manifest["identity"],"reason":str(exc),"completed_prompt_forwards":len(results)})
        raise


def from_arguments(args):
    forbidden={key for key in vars(args) if key in RunConfig.model_fields and key!="output_path"}
    if args.config is not None or args.dotted or forbidden:
        raise ValueError("Diagnostic inherits reference settings; only --output-path and --top-k may change")
    if args.reference_run is None or not getattr(args,"output_path",None):
        raise ValueError("--diagnose-next-token requires --reference-run and --output-path")
    return execute(args.root,args.reference_run,args.output_path,
                   top_k=10 if args.top_k is None else args.top_k,plan_only=args.diagnostic_plan_only,
                   assistant_prefill=args.assistant_prefill or "answer",all_pilot_choices=args.all_pilot_choices)

# Wiring: Runs independent scoring/preflight from resolved inputs; joins readouts to recording
# sessions and delegates joint runs to joint.py. Called by econ_interp.shared.adaptive, econ_interp.cli, among other
# consumers.
"""Eligible independent collection, explicit exploratory subsets and residuals.

No generation, optimizers or mechanistic selection. Joint/component collectors
remain explicit blockers until their separate implementations are accepted.
"""
from pathlib import Path
import shutil
import tempfile
import time
from contextlib import nullcontext

from econ_interp.shared.config import load, ModelConfig, require_step, stage0_requirements
from econ_interp.shared.guards import Blocked, eligible, execution_scope, frozen, verify_sources, no_go
from econ_interp.shared.io import (RecordStore, canonical, digest, file_hash, git_revision, read_json,
                   source_hash, write_json, write_parquet)
from econ_interp.shared.models.adapters import load_model, load_tokenizer, validate_labels
from econ_interp.shared.readout.choice import batch_score
from econ_interp.shared.readout.teacher_forced import encode_candidates, score
from econ_interp.shared.runtime import inspect_runtime, synchronize, reset_peak, memory, require_headroom
from econ_interp.stage0.stimuli.subset import select_units
from econ_interp.shared.response_protocol import ASSISTANT_PROTOCOLS, GRID_PROTOCOL, apply_protocol, annotate_ce_readout
from econ_interp.shared.readout.grid import is_grid, maximum_length, prepare, score_batch as score_grids


def inputs(root, run):
    root=Path(root)
    with execution_scope(run.phase):
        no_go(root)
    frozen(root)
    verify_sources(root)
    model=load(root/run.model_config_path,ModelConfig)
    directory=(root/run.stimuli_path).resolve()
    manifest=read_json(directory/"design_manifest.json")
    fixture = manifest["purpose"] == "fixture" and run.purpose == "exploratory" and run.response_protocol == GRID_PROTOCOL
    permitted={"study"} if run.purpose=="study" else {"study","exploratory","fixture"} if fixture else {"study","exploratory"}
    if manifest["purpose"] not in permitted:
        raise Blocked("Fixture/unaccepted design cannot enter this collection condition")
    for name,h in manifest["files"].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory) or file_hash(path)!=h:
            raise Blocked("Stimulus integrity failure")
    if manifest["purpose"]=="study":
        if "construction_acceptance.json" not in manifest["files"] or read_json(directory/"construction_acceptance.json")["status"]!="PASS":
            raise Blocked("Study construction acceptance is missing")
    elif not fixture and "exploratory_construction.json" not in manifest["files"]:
        raise Blocked("Exploratory design requires its construction record")
    if not set(manifest["prompt_files"])<=manifest["files"].keys():
        raise Blocked("Unhashed prompt files")
    records=[r for name in manifest["prompt_files"] for r in read_json(directory/name)]
    if fixture:
        fixture_split = {"pilot-inference": "pilot", "profile-inference": "profile"}.get(run.phase)
        if fixture_split is None or any(r["split"] != "fixture" for r in records):
            raise Blocked("Grid collection fixtures require an isolated fixture split")
        records = [{**r, "split": fixture_split, "analysis": "exploratory"} for r in records]
    # Check dependency units before phase filtering; a history/matched set may
    # never conceal a cross-split dependency behind the selected phase.
    select_units(records)
    allowed={"pilot-inference":{"pilot"},"profile-inference":{"profile"},
             "train-validation-inference":{"train","validation","unassigned"}}[run.phase]
    selected=[r for r in records if r["split"] in allowed]
    split_path=root/run.split_manifest if run.split_manifest else None
    if run.phase=="train-validation-inference":
        if split_path is None: raise Blocked("Step 1b manifest required")
        split=read_json(split_path)
        from econ_interp.shared.splits import validate_manifest
        import yaml
        gates=yaml.safe_load((root/"config/gates.yaml").read_text())
        validate_manifest(split,{r["problem_id"] for r in selected},gates["stimuli"]["splits"])
        selected=[r for r in selected if split["assignments"][r["problem_id"]] in {"train","validation"}]
    records=list(eligible(selected,run.phase,split_path))
    records,selection=select_units(records,run.subset_count,run.subset_seed)
    manifest_sha = file_hash(directory/"design_manifest.json")
    records,selection,protocol=apply_protocol(root,run,model,records,selection,
                                               design_sha256=manifest_sha, fixture_sha256=manifest_sha if fixture else None)
    if run.shard is not None:
        wanted = set(run.shard['problem_ids'])
        if not wanted <= {r['problem_id'] for r in records}:
            raise Blocked('Shard refers to ineligible/unknown problems')
        # Dependency groups may never be cut by a physical shard.
        # select_units already validates dependency closure; check selected rows
        # again below with their complete group membership.
        selected = [r for r in records if r['problem_id'] in wanted]
        if any(set(unit['problem_ids']) & wanted and not set(unit['problem_ids']) <= wanted for unit in selection['units'].values()):
            raise Blocked('Shard cuts a dependency group')
        records = selected
        selection = {**selection, 'selected_prompt_ids': [r['id'] for r in records], 'shard': run.shard}
    identity={"run":run.model_dump(exclude={"resume"}),"model":model.model_dump(),
              "stimuli_manifest":digest(manifest),"selection":selection,
              "source_sha256":source_hash(),"git_commit":git_revision(root),
              "dependency_lock_sha256":file_hash(root/run.dependency_lock_path),
              "gates_sha256":file_hash(root/"config/gates.yaml"),
              "splits_sha256":file_hash(split_path) if split_path else None}
    if protocol is not None:
        identity["response_protocol"]=protocol
    from econ_interp.shared.checkpoint import adopted_identity
    return model,records,adopted_identity(root,identity)


def authorize(root, model, run):
    from econ_interp.shared.guards import execution_scope
    with execution_scope(run.phase, getattr(model, 'name', None)):
        no_go(root)
        if run.purpose=="exploratory":
            return {"mode":"raw_exploratory_collection","economic_scorers":"not_invoked",
                    "scientific_gate_evidence":False}
        return stage0_requirements(root)


def implementation_blockers(run):
    blockers=[]
    if run.response_protocol == GRID_PROTOCOL and run.capture != "off":
        blockers.append("Job 1 letter grids require capture off")
    if run.context_mode=="joint" and not run.sequence_manifest:
        blockers.append("Joint collection requires a sequence manifest")
    if "experts" in run.recording.components:
        blockers.append("Expert capture requires a registered MoE adapter")
    if run.purpose=="study" and run.precision!="bfloat16":
        blockers.append("Non-bf16 runs must be explicitly exploratory")
    if run.minimum_free_memory_bytes is None:
        blockers.append("Specify minimum_free_memory_bytes for runtime headroom")
    if run.readout_atol is None or run.readout_rtol is None:
        blockers.append("Specify readout_atol and readout_rtol for apparatus acceptance")
    if run.capture!="off":
        for field in ("metadata_bytes","temporary_bytes","io_bytes_per_second"):
            if getattr(run.recording,field) is None:
                blockers.append(f"Capture requires explicit recording.{field}")
    return blockers


def assert_readout_close(expected, actual, run):
    import torch
    if "steps" in expected:
        if len(expected["steps"]) != len(actual["steps"]):
            raise ValueError("Apparatus comparison changed the grid steps")
        for a, b in zip(expected["steps"], actual["steps"]):
            for key in ("prompt_id", "labels", "label_options"):
                if a[key] != b[key]:
                    raise ValueError("Apparatus comparison changed a grid mapping")
            assert_readout_close(a, b, run)
        torch.testing.assert_close(torch.tensor(expected["probabilities"]), torch.tensor(actual["probabilities"]),
                                   atol=run.readout_atol, rtol=run.readout_rtol)
        if expected["probabilities"].index(max(expected["probabilities"])) != actual["probabilities"].index(max(actual["probabilities"])):
            raise ValueError("Apparatus comparison changed the selected grid response")
        return
    keys=("label_logits","conditional_probabilities","valid_label_mass") if "label_logits" in expected else ("summed_log_probabilities","probabilities")
    for key in keys:
        torch.testing.assert_close(torch.tensor(expected[key],dtype=torch.float64),
                                   torch.tensor(actual[key],dtype=torch.float64),
                                   atol=run.readout_atol,rtol=run.readout_rtol)
    probabilities="conditional_probabilities" if "label_logits" in expected else "probabilities"
    a,b=expected[probabilities],actual[probabilities]
    if a.index(max(a))!=b.index(max(b)):
        raise ValueError("Apparatus comparison changed the selected response")


def selected_response(result, record):
    probabilities=result.get("conditional_probabilities",result.get("probabilities"))
    option_ids = result.get("option_ids")
    values = probabilities if option_ids else result.get("label_logits", result.get("summed_log_probabilities"))
    tied = [i for i, x in enumerate(values) if x == max(values)]
    answers = option_ids or record["labels"] or record["candidates"]
    order=sorted(values,reverse=True)
    response={"answer":answers[tied[0]],"index":tied[0],"tied_indices":tied,
            "tie_rule":"first_in_declared_menu","score_gap":order[0]-order[1],
            "answer_probability":probabilities[tied[0]],"unique_highest_score":len(tied)==1}
    if option_ids and "letter_answers" in result:
        response["history_answer"] = result["letter_answers"][tied[0]]
        response["tie_rule"] = "first_in_frozen_grid"
    if record.get("ce_amount_mapping"):
        response["amount_dollars"]=record["ce_amount_mapping"][tied[0]]["amount_dollars"]
        response["tied_amounts_dollars"]=[record["ce_amount_mapping"][i]["amount_dollars"] for i in tied]
    return response


from econ_interp.shared.storage_lifetime import collection_reader


@collection_reader
def execute(root,run,preflight=False,dry_run=False,*,provenance=None,model_session=None):
    require_step(f"collect.{run.phase}")
    if (run.storage and run.storage.remote and run.storage.transfer_interval_seconds is not None
            and run.capture != 'off' and not run.parallel and not preflight and not dry_run):
        from econ_interp.shared.storage_runtime import collect
        return collect(root, run, _execute, provenance=provenance, model_session=model_session)
    return _execute(root, run, preflight, dry_run, provenance=provenance, model_session=model_session)


def _execute(root,run,preflight=False,dry_run=False,*,provenance=None,model_session=None):
    require_step(f"collect.{run.phase}")
    if run.context_mode == "joint":
        from econ_interp.shared.joint import execute_joint
        return execute_joint(root, run, preflight, dry_run, provenance=provenance,model_session=model_session)
    require_step(f"collect.{run.phase}")
    root=Path(root).resolve()
    blockers=implementation_blockers(run)
    output=root/run.output_path
    if not preflight and not dry_run and not run.resume and output.exists() and any(output.iterdir()):
        raise Blocked("--no-resume requires an empty output directory")
    if dry_run:
        preview={"status":"DRY_RUN","resolved_config":run.model_dump(),
                 "config_provenance":provenance,"blockers":blockers,
                 "capture_estimate":None,"tokenized_context_lengths":None,
                 "note":"Configuration/design preview only; model-aware capacity check is part of preflight"}
        try:
            config,records,identity=inputs(root,run)
            preview.update(prompts=len(records),identity=digest(identity),
                           eligible_units=len(identity["selection"]["units"]),
                           selection=identity["selection"],
                           candidate_trajectories=sum(len(r["candidates"]) for r in records),
                           prompt_examples=[{key:r.get(key) for key in ("id","body","labels","candidates")} for r in records[:3]])
        except (Blocked,ValueError,FileNotFoundError,KeyError) as exc:
            blockers.append(str(exc))
        return preview
    if blockers: raise Blocked("; ".join(blockers))
    config,records,identity=inputs(root,run)
    identity["authorization"]=authorize(root,config,run)
    identity["runtime"]=inspect_runtime(run.device,run.precision)
    from econ_interp.shared.checkpoint import adopted_identity
    identity=adopted_identity(root,identity)
    run_id=digest(identity)
    report_path=root/"reports/preflight"/(run_id+".json")
    if not preflight:
        if not report_path.exists(): raise Blocked("Run --preflight for this exact model/config/runtime first")
        prior=read_json(report_path)
        if prior.get("status")!="PASS" or prior.get("identity")!=run_id:
            raise Blocked("Preflight does not match this exact run identity")
    else:
        write_json(report_path,{"status":"RUNNING","identity":run_id})
    # Check an existing run binding before loading model weights.
    if not preflight and (output/"records/identity.json").exists():
        previous=read_json(output/"records/identity.json")
        if previous!={"hash":run_id,"inputs":identity}:
            raise Blocked("Resume identity mismatch")
    if not preflight and not (output/"records/identity.json").exists() and output.exists() and any(output.iterdir()):
        raise Blocked("Unbound nonempty output directory; use a new run directory")
    try:
        tokenizer=load_tokenizer(config)
        validate_labels(tokenizer,config)
        encodings, candidates = map(list, zip(*(prepare(tokenizer, r, config) for r in records)))
        recording_menus=[encode_candidates(tokenizer,e["text"],r["labels"],config.leading_space)
                         if r["labels"] and run.capture!="off" and run.recording.trajectories=="all_candidates" else menus
                         for r,e,menus in zip(records,encodings,candidates)]
        if run.response_protocol in ASSISTANT_PROTOCOLS:
            print(f"Response protocol {run.response_protocol}: {sum(bool(r['labels']) for r in records)} choices, "
                  f"{sum(r.get('response_format')=='single_token_amount_code' for r in records)} CE menus; "
                  f"tokenizer verified; capture={run.capture}",flush=True)
        pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad is None: raise Blocked("No valid padding token available")
        require_headroom(run.device,run.minimum_free_memory_bytes)
        model,tokenizer=(model_session.load(config,run,load_model,tokenizer) if model_session is not None
                         else load_model(config,run.device,run.precision,tokenizer=tokenizer))
        require_headroom(run.device,run.minimum_free_memory_bytes)
        for e,menus in zip(encodings,recording_menus):
            if maximum_length(e, menus)>model.config.max_position_embeddings:
                raise Blocked("Prompt/candidate exceeds model context; truncation is forbidden")
    except BaseException as exc:
        if preflight:
            write_json(report_path,{"status":"FAILED","identity":run_id,"reason":str(exc)})
        raise
    choices=[i for i,r in enumerate(records) if r["labels"] and not is_grid(r)]
    grids=[i for i,r in enumerate(records) if r["candidates"]]
    indices=list(range(len(records)))
    if preflight:
        indices=sorted(choices,key=lambda i:len(encodings[i]["input_ids"]),reverse=True)[:run.batch_size]
        if grids:
            indices+=list(dict.fromkeys([max(grids,key=lambda i:len(candidates[i])),
                                         max(grids,key=lambda i:max(len(t["input_ids"]) for t in candidates[i]))]))
    if preflight and run.response_protocol == GRID_PROTOCOL:
        shapes = {}
        for i, row in enumerate(records):
            if is_grid(row):
                key = (row["template"], row["formal"]["kind"], row.get("payout_arm"), row.get("order"), row.get("wording_id"))
                shapes.setdefault(key, i)
        indices = list(dict.fromkeys([*indices, *shapes.values()]))
    if not indices: raise Blocked("No preflight/collection trajectories")
    estimated_results=sum(len(canonical(e))+len(canonical(r))+len(canonical(menu))+1024
                          for r,e,menu in zip(records,encodings,candidates))*3
    # Preflight uses disposable archive data; only the apparatus report persists.
    # Collection estimates cover the entire declared subset, including continuations.
    try:
        if preflight and run.capture != 'off':
            from econ_interp.shared.capture_budget import check_capacity
            lengths = [len(e['input_ids']) for e in encodings]
            if run.recording.trajectories == 'all_candidates':
                lengths.extend(len(t['input_ids']) for menu in recording_menus for t in menu)
            check_capacity(output, report_path.with_name(run_id+'-capacity.json'), lengths,
                           model, config, run, extra_bytes=estimated_results)
        # Disposable capture must be tested on the actual output filesystem.
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix=".y1-preflight-", dir=output.parent) if preflight else nullcontext(str(output))
        with temporary as work:
            work=Path(work)
            work.mkdir(parents=True,exist_ok=True)
            if shutil.disk_usage(work).free<estimated_results:
                raise Blocked("Insufficient disk for behavioral records")
            store=None if preflight else RecordStore(work/"records",identity)
            if store:
                (work/"complete.json").unlink(missing_ok=True)
            session=None
            if run.capture!="off":
                from econ_interp.shared.recording import ResidualSession,prepare_trajectories
                capture_indices=indices if preflight else list(range(len(records)))
                meta,per_prompt=prepare_trajectories([records[i] for i in capture_indices],
                    [encodings[i] for i in capture_indices],[recording_menus[i] for i in capture_indices],
                    tokenizer,config,run,run_id)
                from econ_interp.shared.components import ComponentSession
                Session = ComponentSession if run.capture == "components" else ResidualSession
                session=Session(root,work/"residuals",model,config,run.model_copy(update={"parallel":{**run.parallel,"asynchronous_storage":False}}) if preflight and run.parallel else run,identity,meta,per_prompt,
                                        extra_output_bytes=estimated_results)
                session.verify_copies=preflight
            if store:
                write_json(work/"resolved_config.json",run.model_dump(mode="json",exclude={"resume"}))
                write_json(work/"exploratory_subset.json" if run.purpose=="exploratory" else work/"selection.json",identity["selection"])
                invocation={"config_provenance":provenance,"identity":run_id,"invocation_config":run.model_dump(mode="json")}
                write_json(work/"invocations"/(digest(invocation)+".json"),invocation)
            reset_peak(run.device); synchronize(run.device)
            started=time.monotonic(); results=[]; checks=[]; memory_samples=[]; reused_count=0
            def progress(status="RUNNING",error=None):
                if store:
                    write_json(work/"progress.json",{"status":status,"identity":run_id,
                        "requested":len(records),"completed":len(results),"remaining":len(records)-len(results),
                        "error":error})
                    if run.response_protocol in ASSISTANT_PROTOCOLS:
                        print(f"Collection {status}: {len(results)}/{len(records)} prompts complete",flush=True)
            progress()
            from econ_interp.shared.checkpoint import units
            from econ_interp.shared.checkpoint_rng import bind_numerics
            if not preflight: bind_numerics(root, work, run, model)
            rng_directory = None if preflight else work
            batched_iterator = ((i,None) for i in units(indices, rng_directory))
            if run.parallel is not None:
                from econ_interp.shared.batching import resource_batches, evaluate_batch
                plan_path = work/'batch-plan.json'
                if plan_path.exists():
                    plan = read_json(plan_path)
                else:
                    plan = list(resource_batches(model,config,run,indices,lambda i:len(encodings[i]['input_ids']),run.batch_size))
                    write_json(plan_path,plan)
                if sorted(i for batch in plan for i in batch) != sorted(indices):
                    raise Blocked('Batch plan coverage mismatch')
                def batch_iterator():
                    from econ_interp.shared.batching import local_write_window, write_groups, overlap_batches
                    asynchronous=bool(run.parallel.get('asynchronous_local_writes',False) and not preflight)
                    count=run.parallel.get('maximum_pending_write_batches',2) if asynchronous else 1
                    window_run=run if asynchronous else run.model_copy(update={'parallel':{**run.parallel,'asynchronous_local_writes':False}})
                    def compute(batch):
                        if model_session is not None: model_session.check()
                        keys=[('exploratory-' if run.purpose=='exploratory' and not records[i]['id'].startswith('exploratory-') else '')+records[i]['id'] for i in batch]
                        old=[store.get(k) if store else None for k in keys]
                        if all(row is not None for row in old): return None
                        require_headroom(run.device,run.minimum_free_memory_bytes)
                        return evaluate_batch(model,config,run,[encodings[i] for i in batch],
                            [records[i] for i in batch],[recording_menus[i] for i in batch],
                            [session]*len(batch),[records[i]['id'] for i in batch],pad)
                    for group in units(list(write_groups(plan,count)), rng_directory):
                        with local_write_window(window_run,[session]) as pipeline:
                            for batch,answers in overlap_batches(group,compute,pipeline):
                                yield from ((i,None) for i in batch) if answers is None else zip(batch,answers)
                            if pipeline is not None:
                                write_json(work/'local-write-metrics.json',pipeline.metrics())
                batched_iterator=batch_iterator()
            try:
                for i,parallel_result in batched_iterator:
                    if model_session is not None: model_session.check()
                    r,e=records[i],encodings[i]
                    key=("exploratory-" if run.purpose=="exploratory" and not r["id"].startswith("exploratory-") else "")+r["id"]
                    existing=store.get(key) if store else None
                    if existing is not None:
                        if run.response_protocol == GRID_PROTOCOL and (existing["prompt"] != r or existing["encoding"] != e):
                            raise Blocked("Saved grid prompt or encoding changed on resume")
                        if parallel_result is not None:assert_readout_close(existing['readout'],parallel_result,run)
                        if session: session.verify_references(r["id"],existing["archive_records"])
                        reused_count+=1
                        results.append(existing); progress(); continue
                    require_headroom(run.device,run.minimum_free_memory_bytes)
                    baseline=None
                    if preflight:
                        baseline=(score_grids(model,[r],[e],[candidates[i]],pad,run.device,run.candidate_batch_size)[0]
                                  if is_grid(r) else batch_score(model,[e],pad,run.device)[0] if r["labels"]
                                  else score(model,candidates[i],run.candidate_batch_size,pad,run.device))
                    if run.parallel is not None:
                        result=parallel_result
                    elif is_grid(r):
                        result=score_grids(model,[r],[e],[candidates[i]],pad,run.device,run.candidate_batch_size)[0]
                    elif r["labels"]:
                        context=session.capture(r["id"]) if session else nullcontext()
                        with context:
                            result=batch_score(model,[e],pad,run.device)[0]
                        if session and run.recording.trajectories=="all_candidates":
                            from econ_interp.shared.recording import capture_answer_candidates
                            capture_answer_candidates(model,session,r["id"],recording_menus[i],run.device)
                    else:
                        if session:
                            # The prompt state exists independently of numerical continuations.
                            import torch
                            with session.capture(r["id"]),torch.inference_mode():
                                model(input_ids=torch.tensor([e["input_ids"]],device=run.device),
                                      attention_mask=torch.ones((1,len(e["input_ids"])),dtype=torch.long,device=run.device),use_cache=False)
                        callback=(lambda t:session.capture(r["id"],t["id"])) if session and run.recording.trajectories=="all_candidates" else None
                        result=score(model,candidates[i],run.candidate_batch_size,pad,run.device,capture_context=callback)
                        result=annotate_ce_readout(result,r)
                    if preflight:
                        assert_readout_close(baseline,result,run)
                        if session and r["labels"] and set(run.recording.components)&{"residual","normalization"}:
                            replay=session.replay_labels(r["id"],e,run.precision,run.device)
                            assert_readout_close(result,replay,run)
                        checks.append({"prompt_id":r["id"],"capture_readout_match":session is not None,
                                       "normalized_state_replay":bool(session and r["labels"] and set(run.recording.components)&{"residual","normalization"})})
                    row={"id":r["id"],"problem_id":r["problem_id"],"ledger_id":r["ledger_id"],
                         "split":r["split"],"analysis":"exploratory" if run.purpose=="exploratory" else r["analysis"],
                         "condition":run.context_mode,"model_revision":config.revision,"tokenizer_revision":config.tokenizer_revision,
                         "prompt":r,"encoding":e,"readout":result,"selected_response":selected_response(result,r),
                         "candidate_encodings":candidates[i],
                         "archive_records":session.references(r["id"]) if session else []}
                    if session and run.recording.trajectories=="all_candidates":
                        selected_candidate=recording_menus[i][row["selected_response"]["index"]]["id"]
                        row["selected_answer_trajectory"]=session.per_prompt[r["id"]][selected_candidate]
                    if store: store.put(key,row)
                    results.append(row); memory_samples.append(memory(run.device)); progress()
                # Exercise configured choice batch size even when collection is serial.
                if preflight and choices:
                    selected=sorted(choices,key=lambda i:len(encodings[i]["input_ids"]),reverse=True)[:run.batch_size]
                    batched=batch_score(model,[encodings[i] for i in selected],pad,run.device)
                    for i,actual in zip(selected,batched):
                        assert_readout_close(batch_score(model,[encodings[i]],pad,run.device)[0],actual,run)
                synchronize(run.device)
            except BaseException as exc:
                progress("INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED",str(exc))
                raise
            finally:
                if hasattr(batched_iterator,'close'): batched_iterator.close()
            elapsed=time.monotonic()-started
            report={"status":"PASS" if preflight or run.purpose=="study" else "COMPLETE_EXPLORATORY",
                    "identity":run_id,"runtime":identity["runtime"],"model":config.model_dump(),
                    "purpose":run.purpose,"condition":run.context_mode,"prompt_count":len(results),
                    "seconds":elapsed,"timed_phase":"scoring_recording_and_resume_verification",
                    "newly_scored_prompts":len(results)-reused_count,"reused_prompts":reused_count,
                    "prompts_per_second":(len(results)-reused_count)/elapsed,
                    "tested_input_lengths":[len(encodings[i]["input_ids"]) for i in indices],
                    "tested_candidate_counts":[len(candidates[i]) for i in indices],
                    "batch_size":run.batch_size,"effective_choice_batch_size":max(map(len,plan)) if run.parallel else 1,
                    "candidate_batch_size":run.candidate_batch_size,"memory_samples":memory_samples,
                    "free_disk_bytes":shutil.disk_usage(work).free,"estimated_result_bytes":estimated_results,
                    "capture":run.capture,"sequestered":run.capture!="off","training":False,
                    "storage_status":"UPLOADS_PENDING" if session and session.archive.asynchronous else "LOCAL_COMPLETE",
                    "apparatus_checks":checks,"scientific_gate_evidence":False}
            if session:
                report["cache_estimate"]=session.archive.estimate
                report["archive_identity"]=session.archive.store.identity
            if run.response_protocol in ASSISTANT_PROTOCOLS:
                from econ_interp.shared.response_protocol import collection_summary
                import yaml
                floor = (yaml.safe_load((root/"config/gates.yaml").read_text())["behavior"]["valid_label_mass_min"]
                         if run.response_protocol == GRID_PROTOCOL else None)
                report["response_format_summary"]=collection_summary(results, floor=floor)
            if preflight:
                write_json(report_path,report)
            else:
                if run.response_protocol in ASSISTANT_PROTOCOLS:
                    summary_name=("exploratory-" if run.purpose=="exploratory" else "")+"response-format-summary.json"
                    write_json(work/summary_name,report["response_format_summary"])
                    report["response_format_summary_file"]={"path":summary_name,"sha256":file_hash(work/summary_name)}
                report["results_sha256"]={}
                for suffix,exploratory in [("",False),("_exploratory",True)]:
                    rows=[r for r in results if (r["analysis"]=="exploratory")==exploratory]
                    if rows:
                        name=f"scores{suffix}.parquet"
                        report["results_sha256"][name]=write_parquet(work/name,rows)
                if run.purpose=="exploratory":
                    from econ_interp.shared.handoff import export_exploratory_run
                    report["handoff"]=export_exploratory_run(work,run,config,identity,results,
                                                           report["results_sha256"],session)
                if session and session.archive.objects: session.archive.objects.flush_local() if run.parallel else session.archive.objects.drain()
                progress("COMPLETE")
                write_json(work/"complete.json",report)
            return report
    except BaseException as exc:
        if preflight:
            write_json(report_path,{"status":"FAILED","identity":run_id,"reason":str(exc)})
        raise

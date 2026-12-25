# Wiring: Builds histories from verified independent baselines; collects full-transcript turns
# through shared readouts/recorders with resumable parent joins. Called by
# scripts/make_joint_schedule.py, econ_interp.shared.collection, among other consumers.
"""Secondary full-transcript collection with atomic turns and deterministic resume."""
from pathlib import Path
from contextlib import nullcontext
import tempfile
import time
import shutil
from pydantic import Field
from econ_interp.shared.config import Strict, require_step
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, digest, read_json, write_json, file_hash, write_parquet
from econ_interp.shared.checkpoint import units
from econ_interp.shared.readout.teacher_forced import encode_candidates, score
from econ_interp.shared.readout.choice import batch_score
from econ_interp.shared.response_protocol import GRID_PROTOCOL, empty_prefill, annotate_ce_readout
from econ_interp.shared.readout.grid import is_grid, maximum_length, next_history as append_history, prepare, score_batch as score_grids


class Sequence(Strict):
    id: str = Field(min_length=1)
    prompt_ids: list[str] = Field(min_length=1)


class Schedule(Strict):
    schema_version: int
    independent_baseline: str
    maximum_turns: int = Field(gt=0)
    maximum_context_tokens: int = Field(gt=0)
    sequences: list[Sequence] = Field(min_length=1)
    analysis_grouping: str = Field(min_length=1)


def validate_schedule(value,records):
    schedule=Schedule.model_validate(value)
    if schedule.schema_version!=1: raise ValueError('Unsupported sequence schema')
    by_id={r['id']:r for r in records}
    if len({s.id for s in schedule.sequences})!=len(schedule.sequences): raise ValueError('Duplicate sequence ID')
    used=set()
    for seq in schedule.sequences:
        if len(seq.prompt_ids)>schedule.maximum_turns or len(seq.prompt_ids)!=len(set(seq.prompt_ids)):
            raise ValueError('Invalid sequence length or duplicate turn')
        if not set(seq.prompt_ids)<=by_id.keys(): raise ValueError('Sequence contains ineligible/unknown prompts')
        selected=[by_id[k] for k in seq.prompt_ids]
        if len({r['split'] for r in selected})!=1 or any(r['split'] not in {'pilot','profile','train','validation'} for r in selected):
            raise Blocked('Joint history crosses splits or includes protected data')
        used.update(seq.prompt_ids)
    if used!=set(by_id): raise ValueError('Sequence schedule must cover every selected prompt')
    return schedule


def schedule_from_baseline(baseline_path, baseline_relative_path, *, group_by,
                           sort_by, maximum_turns, maximum_context_tokens, analysis_grouping,
                           sequence_orders=('forward',), profile_afriat_block_turns=None):
    """Bind a declared history policy to verified completed same-condition prompts."""
    from collections import defaultdict
    from econ_interp.shared.io import read_parquet
    baseline_path = Path(baseline_path).resolve()
    report = read_json(baseline_path/'complete.json')
    if report.get('condition') != 'independent' or report.get('status') not in {'PASS', 'COMPLETE_EXPLORATORY'}:
        raise ValueError('Completed independent baseline required')
    if group_by not in {'problem_id', 'matched_set_id', 'profile_dataset'} or not sort_by or not set(sort_by) <= {'template', 'frame', 'order', 'item_index', 'wording_id', 'id'}:
        raise ValueError('Explicit supported sequence grouping and ordering required')
    rows = []
    for name, sha in report['results_sha256'].items():
        path = (baseline_path/name).resolve()
        if not path.is_relative_to(baseline_path) or file_hash(path) != sha:
            raise ValueError('Baseline score integrity failure')
        rows.extend(r['prompt'] for r in read_parquet(path))
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Empty or duplicate baseline prompts')
    return schedule_from_records(rows, baseline_relative_path,group_by=group_by,sort_by=sort_by,
        maximum_turns=maximum_turns,maximum_context_tokens=maximum_context_tokens,
        analysis_grouping=analysis_grouping,sequence_orders=sequence_orders,
        profile_afriat_block_turns=profile_afriat_block_turns)


def schedule_from_records(rows,baseline_relative_path,*,group_by,sort_by,maximum_turns,
                          maximum_context_tokens,analysis_grouping,sequence_orders=('forward',), profile_afriat_block_turns=None):
    """Construction-only policy expansion; collection separately verifies its baseline."""
    from collections import defaultdict
    if not sequence_orders or len(set(sequence_orders))!=len(sequence_orders) or not set(sequence_orders)<={'forward','reverse'}:
        raise ValueError('Declare distinct forward/reverse sequence orders')
    groups = defaultdict(list)
    for r in rows:
        if group_by == 'profile_dataset':
            dataset = r.get('formal', {}).get('dataset_id') or r.get('matched_set_id')
            if not dataset or r.get('split') != 'profile':
                raise ValueError('Profile histories require an explicit formal dataset or matched-set identity')
            if any(k not in r for k in ('family', 'template', 'frame', 'order')):
                raise ValueError('Profile history presentation identity is incomplete')
            wording = r.get("wording_id", 0)
            presentation = [r['family'], dataset, wording, r['template'], r['frame'], r['order']]
            if r.get("response_protocol") == GRID_PROTOCOL:
                presentation.extend([r.get("payout_arm"), r.get("formal", {}).get("role")])
            group_id = 'profile-' + digest(presentation)
        elif group_by in {'problem_id', 'matched_set_id'}:
            group_id = r[group_by]
        else:
            raise ValueError('Unknown joint grouping')
        groups[group_id].append(r)
    def key(row):
        return tuple(int(row.get(k, -1)) if k in {'item_index', 'wording_id'}
                     else str(row.get(k, '')) for k in sort_by)+(row['id'],)
    sequences = []
    for group_id, items in sorted(groups.items()):
        for order in sequence_orders:
            ordered = sorted(items, key=key, reverse=order == "reverse")
            sequence_id = group_id if list(sequence_orders) == ["forward"] else group_id+":"+order
            is_afriat = group_by == "profile_dataset" and all(
                row.get("formal", {}).get("kind") == "afriat" for row in ordered)
            block_turns = profile_afriat_block_turns if is_afriat else None
            if block_turns is None:
                sequences.append({"id": sequence_id, "prompt_ids": [row["id"] for row in ordered]})
            else:
                if type(block_turns) is not int or not 0 < block_turns <= maximum_turns:
                    raise ValueError("Afriat reset block must fit the declared turn cap")
                for i in range(0, len(ordered), block_turns):
                    sequences.append({"id": f"{sequence_id}:block-{i//block_turns:02d}",
                                      "prompt_ids": [row["id"] for row in ordered[i:i+block_turns]]})
    value = {'schema_version': 1, 'independent_baseline': baseline_relative_path,
             'maximum_turns': maximum_turns, 'maximum_context_tokens': maximum_context_tokens,
             'analysis_grouping': analysis_grouping, 'sequences': sequences}
    validate_schedule(value, rows)
    return value


def turn_key(sequence_id,turn,prompt_id):
    return 'exploratory-joint-'+digest([sequence_id,turn,prompt_id])


def collect_sequences(records,schedule,tokenizer,config,run,store,evaluator,on_commit=None,rng_directory=None):
    """Common engine: evaluator receives the exact prefix; candidates stay private.

    A committed record includes the next history. Resume recomputes all prefix and
    parent hashes and rejects a missing earlier turn with later committed children.
    """
    by_id={r['id']:r for r in records}; rows=[]
    for sequence in schedule.sequences:
        history=[]; parent=None; gap=False
        for turn,prompt_id in units(enumerate(sequence.prompt_ids), rng_directory):
            record=by_id[prompt_id]; key=turn_key(sequence.id,turn,prompt_id)
            encoding, menus = prepare(tokenizer, record, config, history=history)
            if maximum_length(encoding, menus)>schedule.maximum_context_tokens:
                raise Blocked('Joint context bound exceeded; truncation/reset is forbidden')
            binding={'source_prompt_id':prompt_id,'sequence_id':sequence.id,'turn':turn,
                     'parent_transcript_hash':parent,'encoding_sha256':digest(encoding),
                     'candidate_encodings_sha256':digest(menus)}
            existing=store.get(key)
            if existing is not None:
                if gap: raise ValueError('Committed joint child follows a missing parent')
                if existing['joint']!=binding: raise ValueError('Joint transcript resume binding mismatch')
                expected_history=append_history(history, record, existing['history_answer'])
                if existing['next_history']!=expected_history or existing['transcript_hash']!=digest(expected_history):
                    raise ValueError('Corrupt joint next-history state')
                row=existing
                evaluator(record,encoding,menus,key,existing)
            else:
                gap=True
                result,refs=evaluator(record,encoding,menus,key,None)
                from econ_interp.shared.collection import selected_response
                selected=selected_response(result,record)
                # Preserve the complete assistant prefix if legacy mode is explicitly requested.
                answer=('Answer:' if empty_prefill(record) else '')+(' ' if config.leading_space else '')+selected.get('history_answer', selected['answer'])
                next_history=append_history(history, record, answer)
                row={'id':key,'problem_id':record['problem_id'],'ledger_id':record['ledger_id'],
                    'split':record['split'],'analysis':'exploratory' if run.purpose=='exploratory' else 'secondary',
                    'condition':'joint','model_revision':config.revision,'tokenizer_revision':config.tokenizer_revision,
                    'prompt':record,'encoding':encoding,'candidate_encodings':menus,'readout':result,
                    'selected_response':selected,'history_answer':answer,'next_history':next_history,
                    'transcript_hash':digest(next_history),'joint':binding,'archive_records':refs}
                store.put(key,row)
            history=row['next_history']; parent=row['transcript_hash']; rows.append(row)
            if on_commit is not None: on_commit(len(rows))
    return rows


def collect_sequences_batched(records,schedule,tokenizer,config,run,store,evaluator,evaluate_many,on_commit=None,plan_directory=None,rng_directory=None):
    """Deterministic rounds: one ready turn per conversation, durable parents first."""
    by_id={r['id']:r for r in records}; rows=[]
    states={s.id:{'history':[],'parent':None,'gap':False} for s in schedule.sequences}
    for turn in units(range(max(len(s.prompt_ids) for s in schedule.sequences)), rng_directory):
        ready=[]; bindings=[]
        for sequence in schedule.sequences:
            if turn>=len(sequence.prompt_ids): continue
            state=states[sequence.id]; prompt_id=sequence.prompt_ids[turn]
            record=by_id[prompt_id]; key=turn_key(sequence.id,turn,prompt_id)
            e, menu = prepare(tokenizer, record, config, history=state['history'])
            if maximum_length(e, menu)>schedule.maximum_context_tokens:
                raise Blocked('Joint context bound exceeded; truncation is forbidden')
            binding={'source_prompt_id':prompt_id,'sequence_id':sequence.id,'turn':turn,
                'parent_transcript_hash':state['parent'],'encoding_sha256':digest(e),'candidate_encodings_sha256':digest(menu)}
            ready.append((record,e,menu,key)); bindings.append((sequence.id,binding))
        # Membership is deterministic from declared sequence order/turn, not readiness time.
        if plan_directory is not None:
            path=Path(plan_directory)/(str(turn)+'.json'); plan=[{'key':item[3],'binding':binding} for item,(_,binding) in zip(ready,bindings)]
            if path.exists() and read_json(path)!=plan: raise ValueError('Joint batch-plan identity changed')
            write_json(path,plan)
        existing=[store.get(item[3]) for item in ready]
        # Recompute missing rounds with their original peers to preserve batch shape;
        # existing rows are verified and remain authoritative.
        values=evaluate_many(ready) if any(r is None for r in existing) else [None]*len(ready)
        for item,(sequence_id,binding),old,value in zip(ready,bindings,existing,values):
            record,e,menu,key=item; state=states[sequence_id]
            if old is not None:
                if state['gap']: raise ValueError('Committed joint child follows a missing parent')
                if value is not None and getattr(run,'parallel',None):
                    from econ_interp.shared.collection import assert_readout_close
                    assert_readout_close(old['readout'],value[0],run)
                if old['joint']!=binding: raise ValueError('Joint transcript resume binding mismatch')
                expected=append_history(state['history'], record, old['history_answer'])
                if old['next_history']!=expected or old['transcript_hash']!=digest(expected): raise ValueError('Corrupt joint next-history state')
                evaluator(record,e,menu,key,old); row=old
            else:
                from econ_interp.shared.collection import selected_response
                state['gap']=True; result,refs=value; selected=selected_response(result,record)
                answer=('Answer:' if empty_prefill(record) else '')+(' ' if config.leading_space else '')+selected.get('history_answer', selected['answer'])
                history=append_history(state['history'], record, answer)
                row={'id':key,'problem_id':record['problem_id'],'ledger_id':record['ledger_id'],'split':record['split'],
                    'analysis':'exploratory' if run.purpose=='exploratory' else 'secondary','condition':'joint',
                    'model_revision':config.revision,'tokenizer_revision':config.tokenizer_revision,'prompt':record,'encoding':e,
                    'candidate_encodings':menu,'readout':result,'selected_response':selected,'history_answer':answer,
                    'next_history':history,'transcript_hash':digest(history),'joint':binding,'archive_records':refs}
                store.put(key,row)
            state['history']=row['next_history']; state['parent']=row['transcript_hash']; rows.append(row)
            if on_commit: on_commit(len(rows))
    order={turn_key(s.id,i,p):n for n,(s,i,p) in enumerate((s,i,p) for s in schedule.sequences for i,p in enumerate(s.prompt_ids))}
    return sorted(rows,key=lambda r:order[r['id']])


def validate_afriat_histories(records, schedule, tokenizer, config, baseline):
    """Check rendered modal and constant-label histories before the first D15 forward."""
    by_id = {record["id"]: record for record in records}
    peak = count = 0
    for sequence in schedule.sequences:
        rows = [by_id[prompt] for prompt in sequence.prompt_ids]
        if not all(row.get("formal", {}).get("kind") == "afriat" for row in rows):
            continue
        if ":block-" not in sequence.id or len(rows) > 8:
            raise Blocked("D15 requires the approved eight-budget reset schedule")
        for repeated in [None, *rows[0]["labels"]]:
            history = []
            for row in rows:
                encoding, menus = prepare(tokenizer, row, config, history=history)
                peak = max(peak, maximum_length(encoding, menus))
                count += 1
                if peak > schedule.maximum_context_tokens:
                    raise Blocked("D15 tokenizer validation exceeds the approved context bound")
                selected = baseline[row["id"]]["selected_response"]
                answer = repeated if repeated is not None else selected.get("history_answer", selected["answer"])
                if answer not in row["labels"]:
                    raise Blocked("D15 history does not contain a valid scored menu letter")
                prefix = ("Answer:" if empty_prefill(row) else "") + (" " if config.leading_space else "")
                history = append_history(history, row, prefix+answer)
    return {"checked_prefixes": count, "maximum_tokens": peak,
            "maximum_context_tokens": schedule.maximum_context_tokens,
            "tokenizer_revision": config.tokenizer_revision}


def execute_joint(root,run,preflight=False,dry_run=False,*,provenance=None,model_session=None):
    from econ_interp.shared import collection as c
    require_step(f'collect.{run.phase}')
    root=Path(root).resolve(); blockers=c.implementation_blockers(run)
    if blockers and not dry_run: raise Blocked("; ".join(blockers))
    config,records,identity=c.inputs(root,run)
    raw_schedule=read_json(root/run.sequence_manifest)
    if run.shard is not None:
        selected={r['id'] for r in records}
        raw_schedule={**raw_schedule,'sequences':[seq for seq in raw_schedule['sequences'] if set(seq['prompt_ids'])<=selected]}
    schedule=validate_schedule(raw_schedule,records)
    if config.chat_template!='instruct': blockers.append('Joint collection requires instruct model')
    if dry_run: return {'status':'DRY_RUN','blockers':blockers,'sequences':len(schedule.sequences),'turns':sum(len(s.prompt_ids) for s in schedule.sequences),'schedule':schedule.model_dump()}
    if blockers: raise Blocked('; '.join(blockers))
    baseline_path=root/schedule.independent_baseline
    baseline=read_json(baseline_path/'complete.json')
    if baseline.get('condition')!='independent' or baseline.get('model',{}).get('revision')!=config.revision or baseline.get('status') not in {'PASS','COMPLETE_EXPLORATORY'}:
        raise Blocked('Joint mode requires a completed same-model independent baseline')
    # Verify baseline files and match every source prompt against its exact independent counterpart.
    from econ_interp.shared.io import read_parquet
    baseline_rows={}
    for name,sha in baseline['results_sha256'].items():
        path=(baseline_path/name).resolve()
        if not path.is_relative_to(baseline_path.resolve()) or file_hash(path)!=sha: raise Blocked('Independent baseline integrity failure')
        for row in read_parquet(path): baseline_rows[row['id']]=row
    if any(r['id'] not in baseline_rows or baseline_rows[r['id']]['prompt']!=r for r in records):
        raise Blocked('Independent baseline does not cover the exact joint prompts')
    identity.update(sequence_schedule=schedule.model_dump(),baseline_sha256=digest({'identity':baseline['identity'],'results_sha256':baseline['results_sha256']}),
                    runtime=c.inspect_runtime(run.device,run.precision))
    from econ_interp.shared.checkpoint import adopted_identity
    identity=adopted_identity(root,identity)
    run_id=digest(identity); output=root/run.output_path; report_path=root/'reports/preflight'/f'{run_id}.json'
    if not preflight:
        if not run.resume and output.exists() and any(output.iterdir()): raise Blocked('--no-resume requires an empty directory')
        if (output/'records/identity.json').exists() and read_json(output/'records/identity.json')!={'hash':run_id,'inputs':identity}: raise Blocked('Joint resume identity mismatch')
    else: write_json(report_path,{'status':'RUNNING','identity':run_id})
    try:
        tokenizer=c.load_tokenizer(config); c.validate_labels(tokenizer,config)
        if any(r.get("formal", {}).get("kind") == "afriat" for r in records):
            d15 = validate_afriat_histories(records, schedule, tokenizer, config, baseline_rows)
            print("D15 joint history tokenizer check:", d15, flush=True)
        # Validate every fresh prompt before loading weights; actual history prefixes are checked per turn.
        for r in records:
            e, menus = prepare(tokenizer, r, config)
            if maximum_length(e, menus) > schedule.maximum_context_tokens:
                raise Blocked("Joint context bound exceeded before model load")
        c.require_headroom(run.device,run.minimum_free_memory_bytes)
        model,tokenizer=(model_session.load(config,run,c.load_model,tokenizer) if model_session is not None
                         else c.load_model(config,run.device,run.precision,tokenizer=tokenizer))
        if schedule.maximum_context_tokens>model.config.max_position_embeddings: raise Blocked('Declared joint context exceeds model capacity')
        pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad is None: raise Blocked('No padding token')
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='.y1-joint-preflight-',dir=output.parent) if preflight else nullcontext(str(output))
        with temporary as location:
            work=Path(location); work.mkdir(parents=True,exist_ok=True)
            # Conservative bound covers every full history and every candidate trajectory.
            if run.capture!='off':
                from econ_interp.shared.components import sites,shape
                from econ_interp.shared.models.registry import boundaries
                import math
                count=sum(1+(len(next(r for r in records if r['id']==p)['candidates'] or next(r for r in records if r['id']==p)['labels']) if run.recording.trajectories=='all_candidates' else 0) for seq in schedule.sequences for p in seq.prompt_ids)
                if run.capture=='components': per=sum(math.prod(shape(s,schedule.maximum_context_tokens,model,config)) for s in sites(config,run.recording.components,consolidated=run.storage is not None))
                else: per=schedule.maximum_context_tokens*config.d_model*len(boundaries(config.architecture,config.n_layers,config.layer_module_path))
                tensor_bytes=count*per*(4 if run.recording.storage_dtype=='float32' else 2)
                from econ_interp.shared.storage import chunk_count
                selected=sites(config,run.recording.components,consolidated=run.storage is not None) if run.capture=='components' else boundaries(config.architecture,config.n_layers,config.layer_module_path)
                chunk_bound=sum(chunk_count(shape(s,schedule.maximum_context_tokens,model,config) if run.capture=='components' else [1,schedule.maximum_context_tokens,config.d_model],
                    2 if getattr(s,'selector','').startswith('interface_') or getattr(s,'selector','')=='attention' else 1,
                    run.recording.shard_bytes,4 if run.recording.storage_dtype=='float32' else 2,run.storage) for s in selected)
                if run.storage and run.capture=='components' and 'heads' in run.recording.components:
                    tensor_bytes+=count*config.n_layers*(config.d_model*config.n_heads*config.head_dim*(4 if run.precision=='float32' else 2)+schedule.maximum_context_tokens*config.n_heads*config.head_dim*(4 if run.recording.storage_dtype=='float32' else 2))
                    chunk_bound+=config.n_layers*config.n_heads
                overhead=count*(run.recording.metadata_bytes+(16384 if run.storage else 4096)*chunk_bound+schedule.maximum_context_tokens*512)
                estimate={'tensor_bytes_upper_bound':tensor_bytes,'metadata_bytes_upper_bound':overhead,'trajectory_bound':count,'context_bound':schedule.maximum_context_tokens,
                    'required_bytes':tensor_bytes+overhead+run.recording.temporary_bytes,'available_bytes':shutil.disk_usage(work).free}
                from econ_interp.shared.storage import storage_budget
                estimate=storage_budget(estimate,run.storage,metadata_bytes=overhead,temporary_bytes=run.recording.temporary_bytes)
                estimate['status']='CAPACITY_VERIFIED' if estimate['required_bytes']<=estimate['available_bytes'] else 'INSUFFICIENT_DISK'
                print('Joint cache worst-case estimate:',estimate,flush=True); write_json(work/'cache_estimate.json',estimate)
                write_json(report_path.with_name(run_id+'-capacity.json'),estimate)
                if estimate['required_bytes']>estimate['available_bytes']: raise Blocked('Insufficient disk for declared joint workload')
                from econ_interp.shared.storage import reserve_remote
                reserve_remote(output,estimate,run.storage)
            store=RecordStore(work/'records',identity); (work/'complete.json').unlink(missing_ok=True)
            write_json(work/'resolved_config.json',run.model_dump(exclude={'resume'})); write_json(work/'sequence_manifest.json',schedule.model_dump())
            completed=0; checks=[]; start=time.monotonic()
            def evaluate(record,e,menus,key,existing):
                if model_session is not None: model_session.check()
                nonlocal completed
                c.require_headroom(run.device,run.minimum_free_memory_bytes)
                session=None
                capture_menus=encode_candidates(tokenizer,e['text'],record['labels'],config.leading_space) if record['labels'] and run.capture!='off' and run.recording.trajectories=='all_candidates' else menus
                if any(len(t['input_ids'])>schedule.maximum_context_tokens for t in capture_menus): raise Blocked('Appended answer exceeds declared joint context')
                if run.capture!='off':
                    from econ_interp.shared.recording import prepare_trajectories,ResidualSession
                    from econ_interp.shared.components import ComponentSession
                    rr={**record,'id':key}
                    meta,per=prepare_trajectories([rr],[e],[capture_menus],tokenizer,config,run,run_id)
                    session_type=ComponentSession if run.capture=='components' else ResidualSession
                    session=session_type(root,work/'recordings'/key,model,config,run.model_copy(update={'parallel':{**run.parallel,'asynchronous_storage':False}}) if preflight and run.parallel else run,identity,meta,per)
                    session.verify_copies=preflight
                if existing is not None:
                    if session: session.verify_references(key,existing['archive_records'])
                    return None
                def forward(capture):
                    if is_grid(record):
                        return score_grids(model,[record],[e],[menus],pad,run.device,run.candidate_batch_size)[0]
                    if record['labels']:
                        with session.capture(key) if capture and session else nullcontext(): return batch_score(model,[e],pad,run.device)[0]
                    if capture and session:
                        import torch
                        with session.capture(key),torch.inference_mode(): model(input_ids=torch.tensor([e['input_ids']],device=run.device),use_cache=False)
                    callback=(lambda t:session.capture(key,t['id'])) if capture and session and run.recording.trajectories=='all_candidates' else None
                    return annotate_ce_readout(score(model,menus,run.candidate_batch_size,pad,run.device,capture_context=callback),record)
                expected=forward(False) if preflight else None
                result=forward(True)
                if session and record['labels'] and run.recording.trajectories=='all_candidates':
                    from econ_interp.shared.recording import capture_answer_candidates
                    capture_answer_candidates(model,session,key,capture_menus,run.device)
                if preflight: c.assert_readout_close(expected,result,run); checks.append({'turn':key,'capture_fidelity':session is not None})
                return result,session.references(key) if session else []
            def evaluate_many(items):
                from econ_interp.shared.batching import resource_batches,evaluate_batch
                sessions=[]; capture_menus=[]
                for record,e,menus,key in items:
                    cm=encode_candidates(tokenizer,e['text'],record['labels'],config.leading_space) if record['labels'] and run.capture!='off' and run.recording.trajectories=='all_candidates' else menus
                    if any(len(t['input_ids'])>schedule.maximum_context_tokens for t in cm): raise Blocked('Appended answer exceeds joint context')
                    session=None
                    if run.capture!='off':
                        from econ_interp.shared.recording import prepare_trajectories,ResidualSession
                        from econ_interp.shared.components import ComponentSession
                        meta,per=prepare_trajectories([{**record,'id':key}],[e],[cm],tokenizer,config,run,run_id)
                        kind=ComponentSession if run.capture=='components' else ResidualSession
                        session=kind(root,work/'recordings'/key,model,config,run.model_copy(update={'parallel':{**run.parallel,'asynchronous_storage':False}}) if preflight else run,identity,meta,per)
                        session.verify_copies=preflight
                    sessions.append(session); capture_menus.append(cm)
                answers={}
                from econ_interp.shared.batching import local_write_window, write_groups, overlap_batches
                window_run=run.model_copy(update={'parallel':{**run.parallel,'asynchronous_local_writes':False}}) if preflight else run
                plan=list(resource_batches(model,config,run,range(len(items)),lambda i:len(items[i][1]['input_ids']),run.batch_size))
                count=run.parallel.get('maximum_pending_write_batches',2) if window_run.parallel.get('asynchronous_local_writes',False) else 1
                def compute(selected):
                    if model_session is not None: model_session.check()
                    c.require_headroom(run.device,run.minimum_free_memory_bytes)
                    return evaluate_batch(model,config,run,[items[i][1] for i in selected],[items[i][0] for i in selected],
                        [capture_menus[i] for i in selected],[sessions[i] for i in selected],[items[i][3] for i in selected],pad)
                for group in write_groups(plan,count):
                    with local_write_window(window_run,sessions) as pipeline:
                        for selected,values in overlap_batches(group,compute,pipeline):
                            for i,value in zip(selected,values):
                                if preflight:
                                    record,e,menu,key=items[i]
                                    baseline=(score_grids(model,[record],[e],[menu],pad,run.device,run.candidate_batch_size)[0] if is_grid(record)
                                              else batch_score(model,[e],pad,run.device)[0] if record['labels']
                                              else annotate_ce_readout(score(model,menu,run.candidate_batch_size,pad,run.device),record))
                                    c.assert_readout_close(baseline,value,run)
                                    checks.append({'turn':key,'capture_fidelity':sessions[i] is not None,'batched':True})
                                answers[i]=(value,sessions[i].references(items[i][3]) if sessions[i] else [])
                        if pipeline is not None: write_json(work/'local-write-metrics.json',pipeline.metrics())
                return [answers[i] for i in range(len(items))]
            def committed(count):
                nonlocal completed
                completed=count
                write_json(work/'progress.json',{'status':'RUNNING','completed':completed})
                print(f'Joint collection: {completed} committed turns',flush=True)
            try:
                from econ_interp.shared.checkpoint_rng import bind_numerics
                if not preflight: bind_numerics(root, work, run, model)
                rng_directory = None if preflight else work
                if run.parallel:
                    rows=collect_sequences_batched(records,schedule,tokenizer,config,run,store,evaluate,evaluate_many,committed,work/'joint-batch-plan',rng_directory)
                else: rows=collect_sequences(records,schedule,tokenizer,config,run,store,evaluate,committed,rng_directory)
            except BaseException as exc:
                write_json(work/'progress.json',{'status':'INTERRUPTED','completed':completed,'reason':str(exc)}); raise
            from econ_interp.shared.storage_runtime import periodic_active
            pending_storage = run.storage and run.storage.remote and not preflight and (
                run.parallel and run.parallel['asynchronous_storage'] or periodic_active())
            report={'status':'PASS' if preflight else 'COMPLETE_EXPLORATORY' if run.purpose=='exploratory' else 'PASS',
                'identity':run_id,'condition':'joint','prompt_count':len(rows),'seconds':time.monotonic()-start,
                'model':config.model_dump(),'runtime':identity['runtime'],'capture':run.capture,
                'apparatus_checks':checks,'scientific_gate_evidence':False,'analysis_grouping':schedule.analysis_grouping,
                'storage_status':'UPLOADS_PENDING' if pending_storage else 'LOCAL_COMPLETE'}
            if run.response_protocol == GRID_PROTOCOL:
                import yaml
                from econ_interp.shared.response_protocol import collection_summary
                floor = yaml.safe_load((root/"config/gates.yaml").read_text())["behavior"]["valid_label_mass_min"]
                report["response_format_summary"] = collection_summary(rows, floor=floor)
            if preflight: write_json(report_path,report)
            else:
                name='scores_exploratory.parquet' if run.purpose=='exploratory' else 'scores_secondary.parquet'
                report['results_sha256']={name:write_parquet(work/name,rows)}
                write_json(work/'transcripts.json',[{k:r[k] for k in ('id','joint','next_history','transcript_hash','selected_response')} for r in rows])
                from econ_interp.shared.release import write_joint_handoff
                report['handoff']=write_joint_handoff(work,identity,rows,report)
                write_json(work/'progress.json',{'status':'COMPLETE','completed':completed}); write_json(work/'complete.json',report)
            return report
    except BaseException as exc:
        if preflight: write_json(report_path,{'status':'FAILED','identity':run_id,'reason':str(exc)})
        raise

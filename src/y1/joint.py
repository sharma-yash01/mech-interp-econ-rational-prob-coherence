"""Secondary full-transcript collection with atomic turns and deterministic resume."""
from pathlib import Path
from contextlib import nullcontext
import tempfile
import time
import shutil
from pydantic import Field
from y1.config import Strict, require_step
from y1.guards import Blocked
from y1.io import RecordStore, digest, read_json, write_json, file_hash, write_parquet
from y1.models.adapters import tokenize
from y1.readout.teacher_forced import encode_candidates, score
from y1.readout.choice import batch_score
from y1.response_protocol import PROTOCOL, validate_ce_tokens, annotate_ce_readout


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
                           sequence_orders=('forward',)):
    """Bind a declared history policy to verified completed same-condition prompts."""
    from collections import defaultdict
    from y1.io import read_parquet
    baseline_path = Path(baseline_path).resolve()
    report = read_json(baseline_path/'complete.json')
    if report.get('condition') != 'independent' or report.get('status') not in {'PASS', 'COMPLETE_EXPLORATORY'}:
        raise ValueError('Completed independent baseline required')
    if group_by not in {'problem_id', 'matched_set_id'} or not sort_by or not set(sort_by) <= {'template', 'frame', 'order', 'item_index', 'wording_id', 'id'}:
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
        analysis_grouping=analysis_grouping,sequence_orders=sequence_orders)


def schedule_from_records(rows,baseline_relative_path,*,group_by,sort_by,maximum_turns,
                          maximum_context_tokens,analysis_grouping,sequence_orders=('forward',)):
    """Construction-only policy expansion; collection separately verifies its baseline."""
    from collections import defaultdict
    if not sequence_orders or len(set(sequence_orders))!=len(sequence_orders) or not set(sequence_orders)<={'forward','reverse'}:
        raise ValueError('Declare distinct forward/reverse sequence orders')
    groups = defaultdict(list)
    for r in rows: groups[r[group_by]].append(r)
    def key(row):
        return tuple(int(row.get(k, -1)) if k in {'item_index', 'wording_id'}
                     else str(row.get(k, '')) for k in sort_by)+(row['id'],)
    value = {'schema_version': 1, 'independent_baseline': baseline_relative_path,
             'maximum_turns': maximum_turns, 'maximum_context_tokens': maximum_context_tokens,
             'analysis_grouping': analysis_grouping,
             'sequences': [{'id': group_id if list(sequence_orders)==['forward'] else group_id+':'+order,
                           'prompt_ids': [r['id'] for r in sorted(items,key=key,reverse=order=='reverse')]}
                 for group_id, items in sorted(groups.items()) for order in sequence_orders]}
    validate_schedule(value, rows)
    return value


def turn_key(sequence_id,turn,prompt_id):
    return 'exploratory-joint-'+digest([sequence_id,turn,prompt_id])


def collect_sequences(records,schedule,tokenizer,config,run,store,evaluator,on_commit=None):
    """Common engine: evaluator receives the exact prefix; candidates stay private.

    A committed record includes the next history. Resume recomputes all prefix and
    parent hashes and rejects a missing earlier turn with later committed children.
    """
    by_id={r['id']:r for r in records}; rows=[]
    for sequence in schedule.sequences:
        history=[]; parent=None; gap=False
        for turn,prompt_id in enumerate(sequence.prompt_ids):
            record=by_id[prompt_id]; key=turn_key(sequence.id,turn,prompt_id)
            encoding=tokenize(tokenizer,record,config,assistant_prefill=None if record.get('response_protocol')==PROTOCOL else 'Answer:',history=history)
            menus=encode_candidates(tokenizer,encoding['text'],record['candidates'],config.leading_space) if record['candidates'] else []
            validate_ce_tokens(tokenizer,record,encoding,menus)
            if max([len(encoding['input_ids'])]+[len(m['input_ids']) for m in menus])>schedule.maximum_context_tokens:
                raise Blocked('Joint context bound exceeded; truncation/reset is forbidden')
            binding={'source_prompt_id':prompt_id,'sequence_id':sequence.id,'turn':turn,
                     'parent_transcript_hash':parent,'encoding_sha256':digest(encoding),
                     'candidate_encodings_sha256':digest(menus)}
            existing=store.get(key)
            if existing is not None:
                if gap: raise ValueError('Committed joint child follows a missing parent')
                if existing['joint']!=binding: raise ValueError('Joint transcript resume binding mismatch')
                expected_history=history+[{'role':'user','content':record['body'][:-len('\nAnswer:')]},
                    {'role':'assistant','content':existing['history_answer']}]
                if existing['next_history']!=expected_history or existing['transcript_hash']!=digest(expected_history):
                    raise ValueError('Corrupt joint next-history state')
                row=existing
                evaluator(record,encoding,menus,key,existing)
            else:
                gap=True
                result,refs=evaluator(record,encoding,menus,key,None)
                from y1.collection import selected_response
                selected=selected_response(result,record)
                # Preserve the complete assistant prefix if legacy mode is explicitly requested.
                answer=('Answer:' if record.get('response_protocol')!=PROTOCOL else '')+(' ' if config.leading_space else '')+selected['answer']
                next_history=history+[{'role':'user','content':record['body'][:-len('\nAnswer:')]},{'role':'assistant','content':answer}]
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


def execute_joint(root,run,preflight=False,dry_run=False,*,provenance=None):
    from y1 import collection as c
    require_step(f'collect.{run.phase}')
    root=Path(root).resolve(); blockers=c.implementation_blockers(run)
    if blockers and not dry_run: raise Blocked("; ".join(blockers))
    config,records,identity=c.inputs(root,run)
    schedule=validate_schedule(read_json(root/run.sequence_manifest),records)
    if config.chat_template!='instruct': blockers.append('Joint collection requires instruct model')
    if dry_run: return {'status':'DRY_RUN','blockers':blockers,'sequences':len(schedule.sequences),'turns':sum(len(s.prompt_ids) for s in schedule.sequences),'schedule':schedule.model_dump()}
    if blockers: raise Blocked('; '.join(blockers))
    baseline_path=root/schedule.independent_baseline
    baseline=read_json(baseline_path/'complete.json')
    if baseline.get('condition')!='independent' or baseline.get('model',{}).get('revision')!=config.revision or baseline.get('status') not in {'PASS','COMPLETE_EXPLORATORY'}:
        raise Blocked('Joint mode requires a completed same-model independent baseline')
    # Verify baseline files and match every source prompt against its exact independent counterpart.
    from y1.io import read_parquet
    baseline_rows={}
    for name,sha in baseline['results_sha256'].items():
        path=(baseline_path/name).resolve()
        if not path.is_relative_to(baseline_path.resolve()) or file_hash(path)!=sha: raise Blocked('Independent baseline integrity failure')
        for row in read_parquet(path): baseline_rows[row['id']]=row
    if any(r['id'] not in baseline_rows or baseline_rows[r['id']]['prompt']!=r for r in records):
        raise Blocked('Independent baseline does not cover the exact joint prompts')
    identity.update(sequence_schedule=schedule.model_dump(),baseline_sha256=digest({'identity':baseline['identity'],'results_sha256':baseline['results_sha256']}),
                    authorization=c.authorize(root,config,run),runtime=c.inspect_runtime(run.device,run.precision))
    run_id=digest(identity); output=root/run.output_path; report_path=root/'reports/preflight'/f'{run_id}.json'
    if not preflight:
        if not report_path.exists() or read_json(report_path).get('status')!='PASS': raise Blocked('Run joint preflight for this exact identity first')
        if not run.resume and output.exists() and any(output.iterdir()): raise Blocked('--no-resume requires an empty directory')
        if (output/'records/identity.json').exists() and read_json(output/'records/identity.json')!={'hash':run_id,'inputs':identity}: raise Blocked('Joint resume identity mismatch')
    else: write_json(report_path,{'status':'RUNNING','identity':run_id})
    try:
        tokenizer=c.load_tokenizer(config); c.validate_labels(tokenizer,config)
        # Validate every fresh prompt before loading weights; actual history prefixes are checked per turn.
        for r in records:
            e=tokenize(tokenizer,r,config,assistant_prefill=None if r.get('response_protocol')==PROTOCOL else 'Answer:')
            menus=encode_candidates(tokenizer,e['text'],r['candidates'],config.leading_space) if r['candidates'] else []
            validate_ce_tokens(tokenizer,r,e,menus)
        c.require_headroom(run.device,run.minimum_free_memory_bytes)
        model,tokenizer=c.load_model(config,run.device,run.precision,tokenizer=tokenizer)
        if schedule.maximum_context_tokens>model.config.max_position_embeddings: raise Blocked('Declared joint context exceeds model capacity')
        pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        if pad is None: raise Blocked('No padding token')
        output.parent.mkdir(parents=True,exist_ok=True)
        temporary=tempfile.TemporaryDirectory(prefix='.y1-joint-preflight-',dir=output.parent) if preflight else nullcontext(str(output))
        with temporary as location:
            work=Path(location); work.mkdir(parents=True,exist_ok=True)
            # Conservative bound covers every full history and every candidate trajectory.
            if run.capture!='off':
                from y1.components import sites,shape
                from y1.models.registry import boundaries
                import math
                count=sum(1+(len(next(r for r in records if r['id']==p)['candidates'] or next(r for r in records if r['id']==p)['labels']) if run.recording.trajectories=='all_candidates' else 0) for seq in schedule.sequences for p in seq.prompt_ids)
                if run.capture=='components': per=sum(math.prod(shape(s,schedule.maximum_context_tokens,model,config)) for s in sites(config,run.recording.components))
                else: per=schedule.maximum_context_tokens*config.d_model*len(boundaries(config.architecture,config.n_layers,config.layer_module_path))
                tensor_bytes=count*per*(4 if run.recording.storage_dtype=='float32' else 2)
                overhead=count*(run.recording.metadata_bytes+4096*math.ceil(per*4/run.recording.shard_bytes)+schedule.maximum_context_tokens*512)
                estimate={'tensor_bytes_upper_bound':tensor_bytes,'metadata_bytes_upper_bound':overhead,'trajectory_bound':count,'context_bound':schedule.maximum_context_tokens,
                    'required_bytes':tensor_bytes+overhead+run.recording.temporary_bytes,'available_bytes':shutil.disk_usage(work).free}
                estimate['status']='CAPACITY_VERIFIED' if estimate['required_bytes']<=estimate['available_bytes'] else 'INSUFFICIENT_DISK'
                print('Joint cache worst-case estimate:',estimate,flush=True); write_json(work/'cache_estimate.json',estimate)
                write_json(report_path.with_name(run_id+'-capacity.json'),estimate)
                if estimate['required_bytes']>estimate['available_bytes']: raise Blocked('Insufficient disk for declared joint workload')
            store=RecordStore(work/'records',identity); (work/'complete.json').unlink(missing_ok=True)
            write_json(work/'resolved_config.json',run.model_dump(exclude={'resume'})); write_json(work/'sequence_manifest.json',schedule.model_dump())
            completed=0; checks=[]; start=time.monotonic()
            def evaluate(record,e,menus,key,existing):
                nonlocal completed
                c.require_headroom(run.device,run.minimum_free_memory_bytes)
                session=None
                capture_menus=encode_candidates(tokenizer,e['text'],record['labels'],config.leading_space) if record['labels'] and run.capture!='off' and run.recording.trajectories=='all_candidates' else menus
                if any(len(t['input_ids'])>schedule.maximum_context_tokens for t in capture_menus): raise Blocked('Appended answer exceeds declared joint context')
                if run.capture!='off':
                    from y1.recording import prepare_trajectories,ResidualSession
                    from y1.components import ComponentSession
                    rr={**record,'id':key}
                    meta,per=prepare_trajectories([rr],[e],[capture_menus],tokenizer,config,run,run_id)
                    session_type=ComponentSession if run.capture=='components' else ResidualSession
                    session=session_type(root,work/'recordings'/key,model,config,run,identity,meta,per)
                if existing is not None:
                    if session: session.verify_references(key,existing['archive_records'])
                    return None
                def forward(capture):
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
                    from y1.recording import capture_answer_candidates
                    capture_answer_candidates(model,session,key,capture_menus,run.device)
                if preflight: c.assert_readout_close(expected,result,run); checks.append({'turn':key,'capture_fidelity':session is not None})
                return result,session.references(key) if session else []
            def committed(count):
                nonlocal completed
                completed=count
                write_json(work/'progress.json',{'status':'RUNNING','completed':completed})
                print(f'Joint collection: {completed} committed turns',flush=True)
            try: rows=collect_sequences(records,schedule,tokenizer,config,run,store,evaluate,committed)
            except BaseException as exc:
                write_json(work/'progress.json',{'status':'INTERRUPTED','completed':completed,'reason':str(exc)}); raise
            report={'status':'PASS' if preflight else 'COMPLETE_EXPLORATORY' if run.purpose=='exploratory' else 'PASS',
                'identity':run_id,'condition':'joint','prompt_count':len(rows),'seconds':time.monotonic()-start,
                'model':config.model_dump(),'runtime':identity['runtime'],'capture':run.capture,
                'apparatus_checks':checks,'scientific_gate_evidence':False,'analysis_grouping':schedule.analysis_grouping}
            if preflight: write_json(report_path,report)
            else:
                name='scores_exploratory.parquet' if run.purpose=='exploratory' else 'scores_secondary.parquet'
                report['results_sha256']={name:write_parquet(work/name,rows)}
                write_json(work/'transcripts.json',[{k:r[k] for k in ('id','joint','next_history','transcript_hash','selected_response')} for r in rows])
                from y1.release import write_joint_handoff
                report['handoff']=write_joint_handoff(work,identity,rows,report)
                write_json(work/'progress.json',{'status':'COMPLETE','completed':completed}); write_json(work/'complete.json',report)
            return report
    except BaseException as exc:
        if preflight: write_json(report_path,{'status':'FAILED','identity':run_id,'reason':str(exc)})
        raise

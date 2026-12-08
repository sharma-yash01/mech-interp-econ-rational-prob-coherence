# Wiring: Defines prompt/all-candidate replay metadata and residual sessions; connects
# collection forwards to archives, score references and replay checks. Called by econ_interp.shared.collection,
# econ_interp.shared.components, among other consumers.
"""Bounded collection-time residual recording and apparatus checks only."""
from contextlib import contextmanager
from dataclasses import asdict

from econ_interp.shared.cache.cache import Archive, Capture, read_slice, verify_record
from econ_interp.shared.cache.estimate import estimate, authorize
from econ_interp.shared.io import digest, canonical
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.models.continuations import CONTINUATION_TOKENIZATION, encode_continuation


def prepare_trajectories(records, encodings, candidates, tokenizer, model_config, run, run_id):
    metadata={}; per_prompt={}
    for record, encoding, menus in zip(records,encodings,candidates):
        trajectories=[(None,encoding["text"],encoding["input_ids"],encoding["offsets"],None)]
        if run.recording.trajectories=="all_candidates":
            for t in menus:
                suffix=(" " if model_config.leading_space else "")+t["candidate"]
                replay=encode_continuation(tokenizer,encoding["text"],suffix,
                    prefix_encoding={"input_ids":encoding["input_ids"],"offset_mapping":encoding["offsets"]})
                if any(t.get(key)!=value for key,value in replay.items()):
                    raise ValueError("Candidate replay tokenization/offset mismatch")
                trajectories.append((t["id"],replay["rendered_text"],t["input_ids"],t["offsets"],t["prefix_length"]))
        per_prompt[record["id"]]={}
        for candidate_id,text,ids,offsets,prefix_length in trajectories:
            trajectory_id=("exploratory-" if run.purpose=="exploratory" else "")+digest([record["id"],candidate_id])
            per_prompt[record["id"]][candidate_id]=trajectory_id
            metadata[trajectory_id]={"id":trajectory_id,"prompt_id":record["id"],
                "problem_id":record["problem_id"],"ledger_id":record["ledger_id"],
                "split":record["split"],"family":record["family"],
                "analysis":"exploratory" if run.purpose=="exploratory" else record["analysis"],
                "model_revision":model_config.revision,"tokenizer_revision":model_config.tokenizer_revision,
                "input_ids":ids,"attention_mask":[1]*len(ids),"offsets":offsets,
                "answer_position":encoding["answer_position"],"body_start":encoding["body_start"],
                "prefill_start":encoding["prefill_start"],"rendered_text":text,
                "run_id":run_id,"candidate_id":candidate_id,"candidate_prefix_length":prefix_length,
                "trajectory_kind":"prompt" if candidate_id is None else "answer_candidate",
                "candidate_text":next((t["candidate"] for t in menus if t["id"]==candidate_id),None),
                "continuation_tokenization":CONTINUATION_TOKENIZATION,
                "intervention_id":None,"condition":run.context_mode,"sequestered":True}
    return metadata,per_prompt


class ResidualSession:
    def __init__(self, root, output, model, config, run, identity, metadata, per_prompt, *, extra_output_bytes=0):
        self.run=run; self.metadata=metadata; self.per_prompt=per_prompt; self.model=model
        self.boundaries=boundaries(config.architecture,config.n_layers,config.layer_module_path)
        settings=run.recording
        trajectory_list=[{"id":r["id"],"length":len(r["input_ids"]),
                          "candidate_id":r["candidate_id"],"intervention_id":None} for r in metadata.values()]
        # Include actual replay metadata and conservative per-chunk container/index
        # overhead in addition to the user's extra metadata allowance.
        bytes_per_value=4 if settings.storage_dtype=="float32" else 2
        rows_per_chunk=settings.shard_bytes//(config.d_model*bytes_per_value)
        if rows_per_chunk<1:
            raise ValueError("Shard limit is smaller than one residual row")
        if run.storage:
            rows_per_chunk=min(rows_per_chunk,run.storage.chunk_tokens,(run.storage.max_object_bytes-4096)//(config.d_model*bytes_per_value))
            if rows_per_chunk<1: raise ValueError('Storage object is smaller than one residual row')
        temporary_bytes=settings.temporary_bytes
        chunks=sum((t["length"]+rows_per_chunk-1)//rows_per_chunk for t in trajectory_list)*len(self.boundaries)
        if run.storage and run.storage.representation == 'intact_tensor_v1':
            from econ_interp.shared.storage import chunk_count
            for t in trajectory_list:
                chunk_count([1,t['length'],config.d_model],1,settings.shard_bytes,bytes_per_value,run.storage)
            chunks=len(trajectory_list)*len(self.boundaries)
            temporary_bytes=max(temporary_bytes,max(t["length"] for t in trajectory_list)*config.d_model*bytes_per_value+4096)
        overhead=4*len(canonical(metadata))+chunks*(16384 if run.storage else 4096)+settings.metadata_bytes+extra_output_bytes
        report=estimate([t["length"] for t in trajectory_list],[b.name for b in self.boundaries],
                        config.d_model,settings.shard_bytes,overhead,temporary_bytes,
                        settings.io_bytes_per_second,dtype=settings.storage_dtype)
        from econ_interp.shared.storage import storage_budget, contained
        report=storage_budget(report, run.storage, metadata_bytes=overhead, temporary_bytes=temporary_bytes)
        report=authorize(output,report)
        archive_identity={"run_identity":digest(identity),"model_revision":config.revision,
                          "tokenizer_revision":config.tokenizer_revision,
                          "collection_phase":run.phase,"sequestered":True,
                          "compute_dtype":run.precision,"trajectories":trajectory_list,
                          "requested_components":["residual"],"captured_components":["residual"],
                          "sites":[asdict(b) for b in self.boundaries]}
        if run.storage: archive_identity["archive_schema"]=3
        if run.parallel:
            from econ_interp.shared.config import PARALLEL_ARCHIVE_SCHEMA
            archive_identity['archive_schema']=PARALLEL_ARCHIVE_SCHEMA
        self.archive=Archive(output,archive_identity,report,study_root=root,storage=run.storage,object_pool=contained(root,run.output_path)/'objects',asynchronous=bool(run.parallel and run.parallel['asynchronous_storage']),pooled_transport=bool(run.parallel))

    @contextmanager
    def capture(self, prompt_id, candidate_id=None):
        identifier=self.per_prompt[prompt_id][candidate_id]
        expected=self.metadata[identifier]
        existing=self.archive.store.get(identifier)
        if existing is not None:
            verify_record(self.archive.root,existing)
            if existing["metadata"]!=expected:
                raise ValueError("Resume trajectory metadata mismatch")
            yield
            return
        self.archive.begin(expected)
        try:
            with Capture(self.model,self.boundaries,self.archive):
                yield
        except Exception as exc:
            exc.add_note(f'Capture prompt_id={prompt_id} candidate_id={candidate_id} trajectory_id={identifier}')
            raise
        finally:
            if self.archive.objects and not self.archive.asynchronous: self.archive.objects.drain()
        self.archive.finish({"prompt_id":prompt_id,"candidate_id":candidate_id,
                             "score_join":"scores record with this prompt_id"})

    def references(self,prompt_id):
        pipeline=getattr(self,'local_write_pipeline',None)
        if pipeline is not None:
            pipeline.submit_task(lambda: None).result()
            pipeline.check()
        references=[]
        for identifier in self.per_prompt[prompt_id].values():
            record=self.archive.store.get(identifier)
            if record is None:
                raise ValueError("Cannot commit a score with missing requested trajectories")
            verify_record(self.archive.root,record)
            references.append({"id":identifier,"sha256":digest(record)})
        return references

    def verify_references(self,prompt_id,references):
        if self.references(prompt_id)!=references:
            raise ValueError("Score/archive join changed during resume")

    def replay_labels(self,prompt_id,encoding,precision,device):
        import torch
        from econ_interp.shared.readout.choice import summarize
        identifier=self.per_prompt[prompt_id][None]
        record=self.archive.store.get(identifier)
        position=encoding["answer_position"]
        slices=list(read_slice(self.archive.root,record,"readout.normalized",position,position+1))
        if len(slices)!=1 or slices[0][0]!=[position]:
            raise ValueError("Missing normalized readout state")
        hidden=slices[0][1].to(device=device,dtype=getattr(torch,precision))
        with torch.inference_mode():
            logits=self.model.lm_head(hidden)[0]
            cap=getattr(self.model.config,"final_logit_softcapping",None)
            if cap is not None:
                logits=torch.tanh(logits/cap)*cap
        return summarize(logits,encoding["label_ids"])


def capture_answer_candidates(model,session,prompt_id,menus,device):
    """Record appended single-label candidates after scoring the prompt logits.

    This does not generate or rescore the choice. Every permitted continuation
    is retained so the selected and tied answers remain explicitly joinable.
    """
    import torch
    for trajectory in menus:
        with session.capture(prompt_id,trajectory['id']),torch.inference_mode():
            ids=torch.tensor([trajectory['input_ids']],device=device)
            model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False)

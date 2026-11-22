"""Synchronous streaming provides backpressure with one bounded CPU chunk.

Each safetensors shard is a token slice of one boundary. A record index is
committed only after every boundary is complete. Orphan chunks are reusable.
"""
from dataclasses import asdict
from pathlib import Path
import os
from y1.io import RecordStore, digest, file_hash, read_json, write_json
from y1.models.registry import resolve


class Archive:
    def __init__(self, root, identity, estimate, *, study_root, fixture=False):
        self.root=Path(root)
        self.study_root=study_root
        self.fixture=fixture
        self.identity=identity
        if not (self.root/"cache_estimate.json").is_file() or read_json(self.root/"cache_estimate.json")!=estimate:
            raise ValueError("A printed and logged cache estimate is required")
        if estimate["required_bytes"]>estimate["available_bytes"]:
            raise ValueError("Insufficient capacity")
        self.estimate=estimate
        if not fixture:
            trajectories=identity.get("trajectories",[])
            if not trajectories or len({t["id"] for t in trajectories})!=len(trajectories):
                raise ValueError("Explicit unique capture trajectories required")
            if [t["length"] for t in trajectories]!=estimate["sequence_lengths"]:
                raise ValueError("Capture trajectories do not match the storage estimate")
        self.store=RecordStore(self.root/"records",{**identity,"capture_contract":{k:estimate[k] for k in ("boundaries","width","dtype","shard_bytes")}})
        (self.root/"shards").mkdir(exist_ok=True)

    def begin(self, record):
        if self.store.get(record["id"]) is not None:
            raise ValueError("Completed capture exists; skip before forward")
        from y1.guards import archive_permission
        archive_permission(self.study_root,[record],fixture=self.fixture,
                           collection_phase=self.identity.get("collection_phase"),
                           sequestered=self.identity.get("sequestered", False))
        if not self.fixture:
            required={"problem_id","prompt_id","ledger_id","model_revision","tokenizer_revision","input_ids","offsets","attention_mask","answer_position","body_start","prefill_start","run_id","candidate_id","intervention_id"}
            if not required<=record.keys():
                raise ValueError(f"Missing replay metadata: {required-record.keys()}")
            selected=next((t for t in self.identity["trajectories"] if t["id"]==record["id"]),None)
            if selected is None or selected["length"]!=sum(record["attention_mask"]):
                raise ValueError("Unestimated capture trajectory")
            for field in ("model_revision","tokenizer_revision"):
                if self.identity.get(field)!=record[field]: raise ValueError("Cross-model archive metadata mismatch")
            for field in ("candidate_id","intervention_id"):
                if selected.get(field)!=record[field]: raise ValueError("Undeclared candidate/intervention trajectory")
        self.record=record; self.entries=[]; self.seen=set()

    def write(self, boundary, tensor):
        import torch
        from safetensors.torch import save_file
        if boundary.name in self.seen: raise ValueError("Boundary fired twice")
        self.seen.add(boundary.name)
        # Capture a single trajectory; the driver deliberately never batches archives.
        if tensor.ndim!=3 or tensor.shape[0]!=1 or tensor.shape[2]!=self.estimate["width"]:
            raise ValueError("Unexpected residual shape")
        mask=self.record["attention_mask"]
        if tensor.shape[1]!=len(mask): raise ValueError("Mask/sequence mismatch")
        positions=[i for i,v in enumerate(mask) if v]
        dtype=self.estimate["dtype"]
        chunk_rows=self.estimate["shard_bytes"]//(tensor.shape[-1]*(4 if dtype=="float32" else 2))
        if chunk_rows < 1: raise ValueError("Shard cannot contain one residual row")
        for lo in range(0,len(positions),chunk_rows):
            selected=positions[lo:lo+chunk_rows]
            chunk=tensor[0,selected,:].detach().to(device="cpu",dtype=getattr(torch,dtype)).contiguous().clone()
            name=digest([self.store.identity,self.record["id"],boundary.name,lo])+".safetensors"
            path=self.root/"shards"/name
            tmp=path.with_suffix(".partial")
            save_file({"residual":chunk},str(tmp)); os.replace(tmp,path)
            self.entries.append({"file":"shards/"+name,"sha256":file_hash(path),"boundary":asdict(boundary),"token_positions":selected,"shape":list(chunk.shape),"dtype":dtype,"compute_dtype":str(tensor.dtype).removeprefix("torch.")})
            del chunk

    def finish(self, choice):
        if self.seen!=set(self.estimate["boundaries"]):
            raise ValueError("Incomplete capture; no completion record written")
        result={"metadata":self.record,"choice":choice,"chunks":self.entries}
        self.store.put(self.record["id"],result)
        return result


class Capture:
    def __init__(self, model, boundaries, archive):
        self.model=model; self.boundaries=boundaries; self.archive=archive; self.handles=[]

    def __enter__(self):
        try:
            for boundary in self.boundaries:
                module=resolve(self.model,boundary.module)
                if boundary.when=="pre":
                    def pre(mod,args,kwargs,b=boundary):
                        tensor=args[0] if args else kwargs["hidden_states"]
                        self.archive.write(b,tensor)
                    self.handles.append(module.register_forward_pre_hook(pre,with_kwargs=True))
                else:
                    def post(mod,args,output,b=boundary):
                        self.archive.write(b,output[0] if isinstance(output,tuple) else output)
                    self.handles.append(module.register_forward_hook(post))
            return self
        except Exception:
            self.__exit__(None,None,None); raise

    def __exit__(self,*args):
        for handle in self.handles: handle.remove()
        self.handles=[]


def read_slice(root, completed_record, boundary, token_start, token_stop):
    """Yield bounded token slices, verifying shard checksums before reading."""
    from safetensors import safe_open
    root=Path(root)
    for chunk in completed_record["chunks"]:
        b=chunk["boundary"]
        if boundary!=b["name"] and boundary not in b["aliases"]: continue
        positions=chunk["token_positions"]
        selected=[i for i,p in enumerate(positions) if token_start<=p<token_stop]
        if not selected: continue
        path=root/chunk["file"]
        if not path.resolve().is_relative_to(root.resolve()): raise ValueError("Escaping residual shard path")
        if file_hash(path)!=chunk["sha256"]: raise ValueError("Corrupt residual shard")
        with safe_open(path,framework="pt",device="cpu") as f:
            yield [positions[i] for i in selected], f.get_slice("residual")[selected[0]:selected[-1]+1,:]


def verify_record(root, record):
    """Check every persisted chunk before accepting a resumed trajectory."""
    root=Path(root).resolve()
    if not record.get("chunks"):
        raise ValueError("Completed archive has no chunks")
    for chunk in record["chunks"]:
        path=(root/chunk["file"]).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_hash(path)!=chunk["sha256"]:
            raise ValueError("Missing or corrupt residual shard")

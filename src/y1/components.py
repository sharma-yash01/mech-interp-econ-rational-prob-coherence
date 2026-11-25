"""Bounded dense-decoder component recording; no internal analysis.

Q/K/V includes raw projections and the actual post-RoPE attention inputs.
Attention patterns are post-softmax.
Head contributions are the per-head terms of the output projection (bias is not
allocated to heads). Unsupported architectures/components fail before inference.
"""
from dataclasses import dataclass, asdict
from contextlib import contextmanager
from pathlib import Path
import math
import os
import importlib
import threading

_ATTENTION_CAPTURE_LOCK = threading.Lock()
from y1.models.registry import boundaries
from y1.cache.cache import Archive, verify_record
from y1.cache.estimate import authorize
from y1.io import canonical, digest, file_hash
from y1.recording import ResidualSession


@dataclass(frozen=True)
class Site:
    name: str
    module: str
    when: str
    normalization: str
    aliases: tuple = ()
    component: str = "residual"
    selector: str = "tensor"


def sites(config, requested):
    if config.architecture not in {'qwen2','llama','gemma2'}:
        raise ValueError('Component adapter not registered')
    if not set(requested)<={'residual','qkv','attention','heads','mlp','normalization'}:
        raise ValueError('Requested component is unsupported by dense decoder adapter')
    result=[]
    if 'residual' in requested:
        result.extend(Site(**asdict(b)) for b in boundaries(config.architecture,config.n_layers,config.layer_module_path))
    for i in range(config.n_layers):
        base=f'{config.layer_module_path}.{i}'
        attn=f'{base}.{config.attn_module_path}'
        if 'qkv' in requested:
            for name in ('q','k','v'):
                result.append(Site(f'layer.{i}.{name}.pre_rope',f'{attn}.{name}_proj','post','projection_output',component='qkv'))
            for name in ('q','k','v'):
                result.append(Site(f'layer.{i}.{name}.attention_input',attn,'interface','post_rope_for_qk_unscaled',component='qkv',selector='interface_'+name))
        if 'attention' in requested:
            result.append(Site(f'layer.{i}.attention.pattern',attn,'post','post_softmax',component='attention',selector='attention'))
        if 'heads' in requested:
            result.append(Site(f'layer.{i}.heads.contributions',f'{base}.{config.o_proj_path}','pre','output_projection_per_head_without_bias',component='heads',selector='heads'))
        if 'mlp' in requested:
            for name in ('gate_proj','up_proj','down_proj'):
                result.append(Site(f'layer.{i}.mlp.{name}',f'{base}.mlp.{name}','post','projection_output',component='mlp'))
            result.append(Site(f'layer.{i}.mlp.gated',f'{base}.mlp.down_proj','pre','activated_gate_times_up',component='mlp'))
        if 'normalization' in requested:
            names=['input_layernorm','post_attention_layernorm']
            if config.architecture=='gemma2': names+=['pre_feedforward_layernorm','post_feedforward_layernorm']
            for name in names:
                result.append(Site(f'layer.{i}.norm.{name}',f'{base}.{name}','post','post_norm',component='normalization'))
    if 'normalization' in requested:
        result.append(Site('normalization.final','model.norm','post','post_norm',component='normalization'))
    return result


def shape(site,length,model,config):
    if site.selector.startswith('interface_'):
        heads=config.n_heads if site.selector=='interface_q' else model.config.num_key_value_heads
        return [1,heads,length,config.head_dim]
    if site.selector=='attention': return [1,config.n_heads,length,length]
    if site.selector=='heads': return [1,length,config.n_heads,config.d_model]
    module=model.get_submodule(site.module)
    width=getattr(module,'out_features',config.d_model)
    if site.when=='pre': width=getattr(module,'in_features',config.d_model)
    return [1,length,width]


class ComponentArchive(Archive):
    def write(self,boundary,tensor):
        import torch
        from safetensors.torch import save_file
        if boundary.name in self.seen: raise ValueError('Component fired twice')
        expected=self.identity['shapes'][self.record['id']][boundary.name]
        if list(tensor.shape)!=expected: raise ValueError(f'Component shape differs: {boundary.name}: {list(tensor.shape)} != {expected}')
        self.seen.add(boundary.name)
        dtype=self.estimate['dtype']; size=4 if dtype=='float32' else 2
        flat=tensor.detach().reshape(-1)
        limit=self.estimate['shard_bytes']//size
        for lo in range(0,flat.numel(),limit):
            chunk=flat[lo:lo+limit].to(device='cpu',dtype=getattr(torch,dtype)).contiguous().clone()
            path=self.root/'shards'/(digest([self.store.identity,self.record['id'],boundary.name,lo])+'.safetensors')
            tmp=path.with_suffix('.partial'); save_file({'activation':chunk},str(tmp)); os.replace(tmp,path)
            self.entries.append({'file':'shards/'+path.name,'sha256':file_hash(path),'boundary':asdict(boundary),
                'flat_start':lo,'flat_stop':lo+len(chunk),'tensor_shape':expected,'shape':list(chunk.shape),
                'dtype':dtype,'compute_dtype':str(tensor.dtype).removeprefix('torch.')})


def read_component(root,record,name):
    """Explicit full-tensor reader; large consumers should read individual chunks."""
    import torch
    from safetensors.torch import load_file
    verify_record(root,record)
    chunks=sorted([c for c in record['chunks'] if c['boundary']['name']==name],key=lambda c:c['flat_start'])
    if not chunks: raise ValueError('Missing component')
    end=0; parts=[]
    for c in chunks:
        if c['flat_start']!=end: raise ValueError('Missing or overlapping component slice')
        part=load_file(str(Path(root)/c['file']))['activation']
        if len(part)!=c['flat_stop']-end: raise ValueError('Corrupt component shape')
        parts.append(part); end=c['flat_stop']
    return torch.cat(parts).reshape(chunks[0]['tensor_shape'])


class ComponentCapture:
    def __init__(self,model,sites,archive,config):
        self.model=model; self.sites=sites; self.archive=archive; self.config=config; self.handles=[]
    def __enter__(self):
        try:
            for site in self.sites:
                module=self.model.get_submodule(site.module)
                if site.when=='interface': continue
                def emit(mod,tensor,s=site):
                    if s.selector=='heads':
                        import torch
                        h=tensor.reshape(*tensor.shape[:-1],self.config.n_heads,self.config.head_dim)
                        tensor=torch.einsum('bthd,ohd->btho',h,mod.weight.reshape(self.config.d_model,self.config.n_heads,self.config.head_dim))
                    self.archive.write(s,tensor)
                if site.when=='pre':
                    def pre(mod,args,kwargs,emit=emit): emit(mod,args[0] if args else kwargs['hidden_states'])
                    self.handles.append(module.register_forward_pre_hook(pre,with_kwargs=True))
                else:
                    def post(mod,args,out,s=site,emit=emit):
                        if s.selector=='attention':
                            if not isinstance(out,tuple) or len(out)<2 or out[1] is None:
                                raise ValueError('Eager attention did not expose patterns')
                            emit(mod,out[1])
                        else: emit(mod,out[0] if isinstance(out,tuple) else out)
                    self.handles.append(module.register_forward_hook(post))
            return self
        except BaseException:
            self.__exit__(None,None,None); raise
    def __exit__(self,*args):
        for h in self.handles: h.remove()
        self.handles=[]


class ComponentSession(ResidualSession):
    def __init__(self,root,output,model,config,run,identity,metadata,per_prompt,*,extra_output_bytes=0):
        self.metadata=metadata; self.per_prompt=per_prompt; self.model=model; self.config=config
        self.boundaries=sites(config,run.recording.components)
        settings=run.recording
        shapes={k:{s.name:shape(s,len(r['input_ids']),model,config) for s in self.boundaries} for k,r in metadata.items()}
        size=4 if settings.storage_dtype=='float32' else 2
        total=sum(math.prod(v)*size for m in shapes.values() for v in m.values())
        overhead=4*len(canonical(metadata))+sum(math.ceil(math.prod(v)*size/settings.shard_bytes)*4096 for m in shapes.values() for v in m.values())+settings.metadata_bytes+extra_output_bytes
        if settings.temporary_bytes<settings.shard_bytes: raise ValueError('Temporary budget must cover at least one shard')
        estimate={'sequence_lengths':[len(r['input_ids']) for r in metadata.values()],
            'boundaries':[s.name for s in self.boundaries],'width':config.d_model,'dtype':settings.storage_dtype,
            'shard_bytes':settings.shard_bytes,'component_bytes':total,'metadata_bytes':overhead,
            'temporary_bytes':settings.temporary_bytes,'required_bytes':total+overhead+settings.temporary_bytes,
            'estimated_write_seconds':(total+overhead)/settings.io_bytes_per_second}
        report=authorize(output,estimate)
        archive_identity={'run_identity':digest(identity),'model_revision':config.revision,
            'tokenizer_revision':config.tokenizer_revision,'collection_phase':run.phase,'sequestered':True,
            'compute_dtype':run.precision,'trajectories':[{'id':k,'length':len(r['input_ids']),
                'candidate_id':r['candidate_id'],'intervention_id':None} for k,r in metadata.items()],
            'requested_components':settings.components,'captured_components':settings.components,
            'sites':[asdict(s) for s in self.boundaries],'shapes':shapes,'archive_schema':2}
        self.archive=ComponentArchive(output,archive_identity,report,study_root=root)

    @contextmanager
    def capture(self,prompt_id,candidate_id=None):
        identifier=self.per_prompt[prompt_id][candidate_id]; expected=self.metadata[identifier]
        old=self.archive.store.get(identifier)
        if old is not None:
            verify_record(self.archive.root,old)
            if old['metadata']!=expected: raise ValueError('Resume component metadata mismatch')
            yield; return
        self.archive.begin(expected)
        # HF forwards read output_attentions from config when not passed explicitly.
        original=self.model.config.output_attentions
        try:
            if 'attention' in self.archive.identity['requested_components']:
                self.model.config.output_attentions=True
            with attention_inputs(self.model,self.boundaries,self.archive),ComponentCapture(self.model,self.boundaries,self.archive,self.config): yield
            self.archive.finish({'prompt_id':prompt_id,'candidate_id':candidate_id})
        finally: self.model.config.output_attentions=original

    def replay_labels(self,prompt_id,encoding,precision,device):
        import torch
        from y1.readout.choice import summarize
        record=self.archive.store.get(self.per_prompt[prompt_id][None])
        name='readout.normalized' if 'residual' in self.archive.identity['captured_components'] else 'normalization.final'
        hidden=read_component(self.archive.root,record,name)[0,encoding['answer_position']].to(device=device,dtype=getattr(torch,precision))
        with torch.inference_mode():
            logits=self.model.lm_head(hidden)
            cap=getattr(self.model.config,'final_logit_softcapping',None)
            if cap is not None: logits=torch.tanh(logits/cap)*cap
        return summarize(logits,encoding['label_ids'])


@contextmanager
def attention_inputs(model,sites,archive):
    """Observe real eager-interface inputs without changing mask dispatch or math.

    Scoped wrappers act only on this model's modules and always call the exact
    original architecture implementation. Concurrent recording sessions refuse
    shared instrumentation; hooks and functions restore even after interruption.
    """
    selected=[s for s in sites if s.when=='interface']
    if not selected:
        yield; return
    if not _ATTENTION_CAPTURE_LOCK.acquire(blocking=False):
        raise ValueError('Concurrent eager-interface recording is unsupported')
    originals=[]
    try:
        by_module={}
        for site in selected:
            module=model.get_submodule(site.module)
            if module.config._attn_implementation!='eager':
                raise ValueError('Attention-input recording requires eager attention')
            by_module.setdefault(id(module),{})[site.selector[-1]]=site
        namespaces={importlib.import_module(type(model.get_submodule(s.module)).__module__) for s in selected}
        for namespace in namespaces:
            original=namespace.eager_attention_forward
            def wrapped(module,query,key,value,*args,_original=original,**kwargs):
                specs=by_module.get(id(module))
                if specs:
                    for name,tensor in [('q',query),('k',key),('v',value)]: archive.write(specs[name],tensor)
                return _original(module,query,key,value,*args,**kwargs)
            originals.append((namespace,original))
            namespace.eager_attention_forward=wrapped
        yield
    finally:
        for namespace,original in originals: namespace.eager_attention_forward=original
        _ATTENTION_CAPTURE_LOCK.release()

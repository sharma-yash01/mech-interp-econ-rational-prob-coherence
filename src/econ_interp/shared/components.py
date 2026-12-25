# Wiring: Hooks adapter-defined residual/head/attention/MLP sites into archives; supplies exact
# chunks, head recipes and replay readers to collection. Called by econ_interp.shared.capture_budget,
# econ_interp.shared.collection, among other consumers.
"""Bounded dense-decoder component recording; no internal analysis.

Q/K/V includes raw projections and the actual post-RoPE attention inputs.
Attention patterns are post-softmax.
Head contributions are the per-head terms of the output projection (bias is not
allocated to heads). Unsupported architectures/components fail before inference.
"""
from econ_interp.shared.intact import entries as archive_entries
from dataclasses import dataclass, asdict
from contextlib import contextmanager
from pathlib import Path
import math
import os
import importlib
import threading

_ATTENTION_CAPTURE_LOCK = threading.Lock()
from econ_interp.shared.models.registry import ARCHITECTURES, boundaries
from econ_interp.shared.cache.cache import Archive, verify_record
from econ_interp.shared.cache.estimate import authorize
from econ_interp.shared.io import canonical, digest, file_hash
from econ_interp.shared.recording import ResidualSession


@dataclass(frozen=True)
class Site:
    name: str
    module: str
    when: str
    normalization: str
    aliases: tuple = ()
    component: str = "residual"
    selector: str = "tensor"


def sites(config, requested, consolidated=False):
    if config.architecture not in ARCHITECTURES:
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
            if consolidated:
                result.append(Site(f'layer.{i}.heads.native',f'{base}.{config.o_proj_path}','pre','before_output_projection',component='heads',selector='native_heads'))
            result.append(Site(f'layer.{i}.heads.contributions',f'{base}.{config.o_proj_path}','pre','output_projection_per_head_without_bias',component='heads',selector='heads'))
        if 'mlp' in requested:
            for name in ('gate_proj','up_proj','down_proj'):
                result.append(Site(f'layer.{i}.mlp.{name}',f'{base}.mlp.{name}','post','projection_output',component='mlp'))
            result.append(Site(f'layer.{i}.mlp.gated',f'{base}.mlp.down_proj','pre','activated_gate_times_up',component='mlp'))
        if 'normalization' in requested:
            names=['input_layernorm','post_attention_layernorm']
            if config.architecture=='gemma2': names+=['pre_feedforward_layernorm','post_feedforward_layernorm']
            if config.architecture == 'olmo3':
                names = ['post_attention_layernorm', 'post_feedforward_layernorm']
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
    if site.selector=='native_heads': return [1,length,config.n_heads,config.head_dim]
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
        if self.objects:
            return self.write_exact(boundary,tensor)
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


    def write_exact(self, boundary, tensor, *, native=None, weight=None):
        """Stable token windows; only equal serialized bytes share objects."""
        import torch
        dtype = self.estimate['dtype']; size = 4 if dtype == 'float32' else 2
        expected = self.identity['shapes'][self.record['id']][boundary.name]
        if boundary.name in self.seen or list(tensor.shape) != expected:
            raise ValueError('Duplicate or mismatched logical component')
        self.seen.add(boundary.name)
        from econ_interp.shared.intact import enabled, write
        if enabled(self.objects.policy):
            write(self, boundary, tensor, 'activation')
            return
        # Canonical token-major layout also makes V's transpose an exact view.
        axis = 2 if boundary.selector.startswith('interface_') or boundary.selector == 'attention' else 1
        logical = tensor.detach().movedim(axis, 1)
        row = math.prod(logical.shape[2:])
        limit = min(self.estimate['shard_bytes'], self.objects.policy.max_object_bytes-4096)//size
        rows = max(1, min(self.objects.policy.chunk_tokens, limit//row))
        w = None; weight_refs = None
        if native is not None and weight.numel()*weight.element_size() <= self.objects.policy.reader_cache_bytes:
            w=weight.detach().to(device='cpu').reshape(weight.shape[0],native.shape[2],native.shape[3])
        for lo in range(0, logical.shape[1], rows):
            hi = min(lo+rows, logical.shape[1])
            value = logical[:,lo:hi].to(device='cpu',dtype=getattr(torch,dtype)).contiguous()
            recipe = None
            if w is not None and value.numel() <= limit and weight.shape[0]*native.shape[-1]*weight.element_size()+4096<=self.objects.policy.max_object_bytes:
                n = native[:,lo:hi].detach().to(device='cpu',dtype=getattr(torch,dtype)).contiguous()
                # Exact stored-byte acceptance, independently for every emitted window.
                computed = torch.einsum('bthd,ohd->btho',n.to(w.dtype),w).to(value.dtype)
                if torch.equal(computed.view(torch.uint8),value.view(torch.uint8)):
                    inputs = [self.objects.tensor(n.reshape(-1).clone())]
                    if weight_refs is None:
                        weight_refs=[self.objects.tensor(w[:,head,:].contiguous()) for head in range(n.shape[2])]
                    inputs.extend(weight_refs)
                    recipe = {'kind':'projected_heads_v1','acceptance':'exact_stored_bytes',
                              'native_shape':list(n.shape),'inputs':inputs,
                              'compute_dtype':str(w.dtype).removeprefix('torch.'),
                              'storage_dtype':dtype,'bias':'excluded_shared_projection_bias',
                              'output_sha256':__import__('hashlib').sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()}
            flat = value.reshape(-1)
            for start in range(0,flat.numel(),limit):
                stop = min(start+limit,flat.numel())
                ref = {'recipe':recipe} if recipe else self.objects.tensor(flat[start:stop].clone())
                self.entries.append({**ref,'boundary':asdict(boundary),'token_axis':axis,
                    'token_start':lo,'token_stop':hi,'window_shape':list(value.shape),
                    'flat_start':start,'flat_stop':stop,'tensor_shape':expected,
                    'shape':[stop-start],'dtype':dtype,
                    'compute_dtype':str(tensor.dtype).removeprefix('torch.'),
                    'representation':'recipe' if recipe else 'exact_chunk'})


def load_component_chunk(root, chunk):
    import torch
    from safetensors.torch import load_file
    from econ_interp.shared.storage import materialized_object
    if 'recipe' not in chunk:
        with materialized_object(root, chunk) as path:
            return load_file(str(path))['activation']
    recipe = chunk['recipe']
    if recipe['kind'] != 'projected_heads_v1' or recipe['acceptance'] != 'exact_stored_bytes':
        raise ValueError('Unsupported/unaccepted head reconstruction')
    def get(ref):
        with materialized_object(root,ref) as path:
            return load_file(str(path))['activation']
    native = get(recipe['inputs'][0]).reshape(recipe['native_shape'])
    weights = torch.stack([get(r) for r in recipe['inputs'][1:]],dim=1)
    result = torch.einsum('bthd,ohd->btho',native.to(getattr(torch,recipe['compute_dtype'])),weights).to(getattr(torch,recipe['storage_dtype'])).contiguous()
    sha = __import__('hashlib').sha256(result.view(torch.uint8).numpy().tobytes()).hexdigest()
    if sha != recipe['output_sha256']:
        raise ValueError('Reconstruction is not byte-identical on this platform; use accepted runtime')
    return result.reshape(-1)


def iter_component_chunks(root, record, name):
    """Bounded consumer API: logical window/slice metadata and exact stored values.

    Consumers keep trajectory multiplicity even when physical objects are shared.
    """
    chunks = [c for c in archive_entries(record) if c['boundary']['name']==name or name in c['boundary'].get('aliases',[])]
    if not chunks: raise ValueError('Missing component')
    for chunk in chunks:
        yield chunk, load_component_chunk(root,chunk)


def read_component(root,record,name):
    """Explicit full-tensor reader; use iter_component_chunks for bounded reads."""
    import torch
    chunks = [c for c in archive_entries(record) if c['boundary']['name']==name or name in c['boundary'].get('aliases',[])]
    if not chunks: raise ValueError('Missing component')
    if chunks[0].get('representation') == 'intact_tensor_v1':
        if len(chunks) != 1: raise ValueError('Intact component must have exactly one file')
        return load_component_chunk(root, chunks[0])
    if 'token_axis' not in chunks[0]:
        end=0; parts=[]
        for c,part in iter_component_chunks(root,record,name):
            if c['flat_start']!=end or len(part)!=c['flat_stop']-end:
                raise ValueError('Missing/overlapping component slice')
            parts.append(part); end=c['flat_stop']
        return torch.cat(parts).reshape(chunks[0]['tensor_shape'])
    axis=chunks[0]['token_axis']; windows=[]; token=0; index=0
    while index<len(chunks):
        first=chunks[index]
        if first['token_start']!=token: raise ValueError('Missing/overlapping token window')
        parts=[]; end=0
        while index<len(chunks) and chunks[index]['token_start']==token:
            c=chunks[index]; part=load_component_chunk(root,c)
            if c['flat_start']!=end or part.numel()!=c['flat_stop']-end:
                raise ValueError('Missing/overlapping flat window')
            parts.append(part); end=c['flat_stop']; index+=1
        windows.append(torch.cat(parts).reshape(first['window_shape']))
        token=first['token_stop']
    result=torch.cat(windows,dim=1).movedim(1,axis)
    if list(result.shape)!=chunks[0]['tensor_shape']: raise ValueError('Incomplete logical tensor')
    return result


class ComponentCapture:
    def __init__(self,model,sites,archive,config):
        self.model=model; self.sites=sites; self.archive=archive; self.config=config; self.handles=[]
    def __enter__(self):
        try:
            for site in self.sites:
                module=self.model.get_submodule(site.module)
                if site.when=='interface': continue
                def emit(mod,tensor,s=site):
                    if s.selector=='native_heads':
                        tensor=tensor.reshape(*tensor.shape[:-1],self.config.n_heads,self.config.head_dim)
                    if s.selector=='heads':
                        import torch
                        h=tensor.reshape(*tensor.shape[:-1],self.config.n_heads,self.config.head_dim)
                        tensor=torch.einsum('bthd,ohd->btho',h,mod.weight.reshape(self.config.d_model,self.config.n_heads,self.config.head_dim))
                        if self.archive.objects:
                            self.archive.write_exact(s,tensor,native=h,weight=mod.weight)
                            return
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
        self.run=run; self.metadata=metadata; self.per_prompt=per_prompt; self.model=model; self.config=config
        self.boundaries=sites(config,run.recording.components,consolidated=run.storage is not None)
        settings=run.recording
        shapes={k:{s.name:shape(s,len(r['input_ids']),model,config) for s in self.boundaries} for k,r in metadata.items()}
        size=4 if settings.storage_dtype=='float32' else 2
        total=sum(math.prod(v)*size for m in shapes.values() for v in m.values())
        if run.storage and run.storage.representation != 'intact_tensor_v1' and 'heads' in settings.components:
            total += config.n_layers*config.d_model*config.n_heads*config.head_dim*(4 if run.precision=='float32' else 2)
            total += sum(len(r['input_ids']) for r in metadata.values())*config.n_layers*config.n_heads*config.head_dim*size
        from econ_interp.shared.storage import chunk_count
        axis={s.name:2 if s.selector.startswith('interface_') or s.selector=='attention' else 1 for s in self.boundaries}
        overhead=4*len(canonical(metadata))+sum(chunk_count(v,axis[k],settings.shard_bytes,size,run.storage)*(16384 if run.storage else 4096) for m in shapes.values() for k,v in m.items())+settings.metadata_bytes+extra_output_bytes
        if settings.temporary_bytes<settings.shard_bytes: raise ValueError('Temporary budget must cover at least one shard')
        temporary_bytes=settings.temporary_bytes
        if run.storage and run.storage.representation == 'intact_tensor_v1':
            temporary_bytes=max(temporary_bytes,max(math.prod(v)*size for m in shapes.values() for v in m.values())+4096)
        estimate={'sequence_lengths':[len(r['input_ids']) for r in metadata.values()],
            'boundaries':[s.name for s in self.boundaries],'width':config.d_model,'dtype':settings.storage_dtype,
            'shard_bytes':settings.shard_bytes,'component_bytes':total,'metadata_bytes':overhead,
            'temporary_bytes':temporary_bytes,'required_bytes':total+overhead+temporary_bytes,
            'estimated_write_seconds':(total+overhead)/settings.io_bytes_per_second}
        from econ_interp.shared.storage import storage_budget, contained
        estimate=storage_budget(estimate, run.storage, metadata_bytes=overhead, temporary_bytes=temporary_bytes)
        report=authorize(output,estimate)
        archive_identity={'run_identity':digest(identity),'model_revision':config.revision,
            'tokenizer_revision':config.tokenizer_revision,'collection_phase':run.phase,'sequestered':True,
            'compute_dtype':run.precision,'trajectories':[{'id':k,'length':len(r['input_ids']),
                'candidate_id':r['candidate_id'],'intervention_id':None} for k,r in metadata.items()],
            'requested_components':settings.components,'captured_components':settings.components,
            'sites':[asdict(s) for s in self.boundaries],'shapes':shapes,'archive_schema':3 if run.storage else 2}
        if run.parallel:
            from econ_interp.shared.config import PARALLEL_ARCHIVE_SCHEMA
            archive_identity['archive_schema']=PARALLEL_ARCHIVE_SCHEMA
        self.archive=ComponentArchive(output,archive_identity,report,study_root=root,storage=run.storage,object_pool=contained(root,run.output_path)/'objects',asynchronous=bool(run.parallel and run.parallel['asynchronous_storage']),pooled_transport=bool(run.parallel))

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
        finally:
            self.model.config.output_attentions=original
            if self.archive.objects and not self.archive.asynchronous: self.archive.objects.drain()

    def replay_labels(self,prompt_id,encoding,precision,device):
        import torch
        from econ_interp.shared.readout.choice import summarize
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

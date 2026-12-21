# Wiring: Provides live sender/receiver interventions and no-op controls on matching frozen
# models; later circuit orchestration still requires its gates. Bundled here so deployment does
# not require the sibling analysis checkout.
"""Live sender-to-receiver path patching through a frozen surrounding circuit.

Four forwards: recipient reference, donor sender, recipient sender injection with
all off-path attention/MLP outputs frozen, then receiver injection into the clean
recipient. Receiver may be a Q/K/V projection or attention/MLP output. This
measures the sender effect mediated through that receiver under this freezing
policy, not every possible definition of a path intervention.
"""
from dataclasses import dataclass,asdict
from contextlib import contextmanager
from pathlib import Path
import torch
from econ_interp.shared.guards import Blocked,decision,frozen
from econ_interp.shared.io import read_json,file_hash,digest


@dataclass(frozen=True)
class Endpoint:
    module: str
    positions: tuple[int,...]


@dataclass(frozen=True)
class PathPolicy:
    sender: Endpoint
    receiver: Endpoint
    donor_positions: tuple[int,...]
    frozen_modules: tuple[str,...]
    strength: float
    max_cache_bytes: int


def _tensor(out):
    value=out[0] if isinstance(out,tuple) else out
    if not isinstance(value,torch.Tensor) or value.ndim!=3 or value.shape[0]!=1:
        raise ValueError('Path endpoints must be single-trajectory [batch,token,width] tensors')
    return value


def _replace(out,value):
    return (value,*out[1:]) if isinstance(out,tuple) else value


@contextmanager
def _hooks(model,items):
    handles=[]
    try:
        for name,hook in items: handles.append(model.get_submodule(name).register_forward_hook(hook))
        yield
    finally:
        for h in handles: h.remove()


def authorize(root,recipient,donor,model_revision,fit_report):
    if not frozen(root): raise Blocked('Path study execution requires a verified frozen study')
    frozen_record=read_json(Path(root)/'prereg/frozen.json')
    model=frozen_record.get('selections',{}).get('eligibility',{}).get('primary')
    human=decision(root,'HUMAN-5',model)
    if human.get('schema_version') == 2:
        candidates=[name for name in human['gate_reports'] if read_json(Path(root)/name).get('gate_id')=='C6']
        if len(candidates)!=1: raise Blocked('Exactly one bound primary C6 report required')
        report_path=Path(root)/candidates[0]
    else:
        report_path=Path(root)/'reports/gates/C6.json'
    report=read_json(report_path)
    if report.get('decision')!='PASS' or report.get('analysis')!='primary': raise Blocked('Primary C6 PASS required')
    if human.get('schema_version') != 2 and human.get('c6_sha256')!=file_hash(report_path): raise Blocked('HUMAN-5 must bind C6 evidence')
    fit=read_json(fit_report)
    if fit.get('model_revision')!=model_revision or fit.get('status')!='COMPLETE': raise Blocked('Completed same-model behavioral fit required')
    for record in (recipient,donor):
        if record.get('split') not in {'train','validation'} or record.get('model_revision')!=model_revision:
            raise Blocked('Path apparatus refuses protected/cross-model inputs')


def path_patch(model,recipient,donor,policy,*,fixture=False,study_root=None,model_revision=None,fit_report=None):
    if fixture:
        if recipient.get('split')!='fixture' or donor.get('split')!='fixture': raise Blocked('Fixture intervention admits fixture inputs only')
    else:
        if study_root is None or fit_report is None: raise Blocked('Study path execution requires explicit gated provenance')
        authorize(study_root,recipient,donor,model_revision,fit_report)
    if model.training: raise ValueError('Path evaluation requires eval mode')
    if not 0<=policy.strength<=1 or policy.max_cache_bytes<=0: raise ValueError('Invalid patch strength or cache bound')
    if len(policy.sender.positions)!=len(policy.donor_positions) or not policy.sender.positions or not policy.receiver.positions:
        raise ValueError('Explicit aligned sender/donor/receiver positions required')
    for positions in (policy.sender.positions,policy.donor_positions,policy.receiver.positions):
        if len(positions)!=len(set(positions)) or min(positions)<0: raise ValueError('Invalid endpoint positions')
    if len(set(policy.frozen_modules))!=len(policy.frozen_modules): raise ValueError('Duplicate frozen modules')
    if policy.sender.module==policy.receiver.module: raise ValueError('Sender and receiver must be distinct operations')
    if policy.sender.module in policy.frozen_modules or policy.receiver.module in policy.frozen_modules:
        raise ValueError('Endpoints must be excluded from frozen off-path modules')
    # Require the complete dense decoder branch-freezing policy, rather than accepting
    # an arbitrary omitted branch and silently turning it into residual patching.
    branch_names=tuple(name for name,_ in model.named_modules() if name.endswith(('.self_attn','.mlp')))
    if not branch_names: raise ValueError('No dense decoder attention/MLP branch registry')
    if policy.sender.module not in branch_names: raise ValueError('Sender must be an attention or MLP branch output')
    supported_receivers=set(branch_names)|{name+'.'+proj for name in branch_names if name.endswith('.self_attn') for proj in ('q_proj','k_proj','v_proj')}
    if policy.receiver.module not in supported_receivers: raise ValueError('Unsupported receiver operation')
    required=set(branch_names)-{policy.sender.module,policy.receiver.module}
    if set(policy.frozen_modules)!=required: raise ValueError('Declare every off-path attention/MLP output exactly once')
    for endpoint in (policy.sender,policy.receiver): model.get_submodule(endpoint.module)
    device=next(model.parameters()).device
    def inputs(record):
        ids=record['input_ids']
        if not ids: raise ValueError('Empty path input')
        return {'input_ids':torch.tensor([ids],device=device),'attention_mask':torch.ones((1,len(ids)),dtype=torch.long,device=device),'use_cache':False}
    base_inputs=inputs(recipient); donor_inputs=inputs(donor)
    if max(policy.sender.positions+policy.receiver.positions)>=len(recipient['input_ids']) or max(policy.donor_positions)>=len(donor['input_ids']):
        raise ValueError('Aligned position outside input')
    # Conservative residual-width bound for registered output endpoints plus off-path branches.
    width=model.config.hidden_size; element_size=next(model.parameters()).element_size()
    sender_width=getattr(model.get_submodule(policy.sender.module),'out_features',width)
    receiver_width=getattr(model.get_submodule(policy.receiver.module),'out_features',width)
    estimate=((len(policy.frozen_modules)*width+sender_width+2*receiver_width)*len(recipient['input_ids'])+len(donor['input_ids'])*sender_width)*element_size
    print('Path cache estimate:',{'required_bytes':estimate,'limit':policy.max_cache_bytes},flush=True)
    if estimate>policy.max_cache_bytes: raise Blocked('Path cache estimate exceeds configured bound')
    base={}; donor_value={}; intermediate={}; order=[]; used=0
    def save(target,name,track=False):
        def hook(mod,args,out):
            nonlocal used
            if name in target: raise ValueError('Endpoint/module executed more than once')
            tensor=_tensor(out); used+=tensor.numel()*tensor.element_size()
            if used>policy.max_cache_bytes: raise Blocked('Observed path cache exceeds bound')
            target[name]=tensor.detach().cpu().clone()
            if track: order.append(name)
        return hook
    base_names=list(dict.fromkeys([*policy.frozen_modules,policy.sender.module,policy.receiver.module]))
    with torch.inference_mode():
        with _hooks(model,[(name,save(base,name,True)) for name in base_names]): reference=model(**base_inputs).logits.detach()
        if set(base)!=set(base_names): raise ValueError('Missing path hook')
        if order.index(policy.sender.module)>=order.index(policy.receiver.module): raise ValueError('Receiver must execute after sender')
        with _hooks(model,[(policy.sender.module,save(donor_value,policy.sender.module))]): model(**donor_inputs)
        if policy.sender.module not in donor_value: raise ValueError('Donor sender did not fire')
        source=donor_value[policy.sender.module]
        def inject_sender(mod,args,out):
            tensor=_tensor(out); value=tensor.clone()
            value[:,policy.sender.positions,:]=tensor[:,policy.sender.positions,:]+policy.strength*(source[:,policy.donor_positions,:].to(tensor)-tensor[:,policy.sender.positions,:])
            return _replace(out,value)
        def freeze(name):
            def hook(mod,args,out): return _replace(out,base[name].to(_tensor(out)))
            return hook
        hybrid_hooks=[(policy.sender.module,inject_sender)]+[(name,freeze(name)) for name in policy.frozen_modules]+[(policy.receiver.module,save(intermediate,policy.receiver.module))]
        with _hooks(model,hybrid_hooks): model(**base_inputs)
        if policy.receiver.module not in intermediate: raise ValueError('Receiver did not fire')
        def inject_receiver(mod,args,out):
            tensor=_tensor(out); value=tensor.clone()
            value[:,policy.receiver.positions,:]=intermediate[policy.receiver.module][:,policy.receiver.positions,:].to(tensor)
            return _replace(out,value)
        with _hooks(model,[(policy.receiver.module,inject_receiver)]): patched=model(**base_inputs).logits.detach()
    return {'baseline_logits':reference,'patched_logits':patched,'policy':asdict(policy),
        'cache_estimate_bytes':estimate,'actual_cache_bytes':used,'model_revision':model_revision,
        'recipient_sha256':digest(recipient),'donor_sha256':digest(donor),
        'interpretation':'sender effect mediated by receiver under frozen off-path branch outputs',
        'scientific_gate_result':None}

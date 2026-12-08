# Wiring: Plans eligible independent sizes and joint context bounds from pinned config/tokenizer
# metadata; run_sweep writes reports without model inference. Called by scripts/run_sweep.py.
"""Weight-free, eligible-input storage planning using pinned HF metadata only."""
from pathlib import Path
from types import SimpleNamespace

from econ_interp.shared.io import digest, source_hash, write_json


class ShapeModel:
    """Metadata-only widths matching the registered dense decoder operations."""
    def __init__(self, config, hf):
        self.config=hf; self.registered=config
    def get_submodule(self,name):
        c=self.registered; hf=self.config; leaf=name.split('.')[-1]
        output={'q_proj':c.n_heads*c.head_dim,'k_proj':hf.num_key_value_heads*c.head_dim,
                'v_proj':hf.num_key_value_heads*c.head_dim,'gate_proj':hf.intermediate_size,
                'up_proj':hf.intermediate_size,'down_proj':c.d_model}.get(leaf,c.d_model)
        input_width=hf.intermediate_size if leaf=='down_proj' else c.d_model
        return SimpleNamespace(out_features=output,in_features=input_width)


def estimate_sweep(root,sweep,phase):
    from transformers import AutoConfig,AutoTokenizer
    from econ_interp.shared.collection import inputs
    from econ_interp.shared.sweep import jobs,inside,JointPolicy
    from econ_interp.shared.config import load,require_step
    from econ_interp.shared.models.adapters import tokenize
    from econ_interp.shared.readout.teacher_forced import encode_candidates
    from econ_interp.shared.capture_budget import check_capacity
    require_step('collect.'+phase)
    root=Path(root).resolve(); reports=[]
    for job in jobs(root,sweep,phase):
        if job['condition']!='independent': continue
        run=job['run']; config,records,identity=inputs(root,run)
        if run.capture=='off': raise ValueError('Storage estimate requires capture')
        hf=AutoConfig.from_pretrained(config.hf_id,revision=config.revision,local_files_only=True,trust_remote_code=False)
        tok=AutoTokenizer.from_pretrained(config.hf_id,revision=config.tokenizer_revision,local_files_only=True,use_fast=True,trust_remote_code=False)
        if hf.model_type!=config.architecture: raise ValueError('Pinned metadata architecture mismatch')
        if (hf.hidden_size,hf.num_attention_heads,hf.num_hidden_layers)!=(config.d_model,config.n_heads,config.n_layers):
            raise ValueError('Registered dimensions differ from pinned model metadata')
        model=ShapeModel(config,hf); lengths=[]; trajectory_count=0
        for record in records:
            from econ_interp.shared.response_protocol import PROTOCOL
            encoding=tokenize(tok,record,config,assistant_prefill=None if record.get('response_protocol')==PROTOCOL else 'Answer:')
            lengths.append(len(encoding['input_ids']))
            menu=record['candidates'] or record['labels']
            if run.recording.trajectories=='all_candidates':
                lengths.extend(len(c['input_ids']) for c in encode_candidates(tok,encoding['text'],menu,config.leading_space))
            trajectory_count+=1+(len(menu) if run.recording.trajectories=='all_candidates' else 0)
        directory=root/'reports/readiness/storage'; directory.mkdir(parents=True,exist_ok=True)
        independent=check_capacity(inside(root,run.output_path),directory/f'{job["model"]}-{phase}-independent.json',lengths,model,config,run,planning=True)
        policy=load(inside(root,job['joint_policy']),JointPolicy)
        joint_lengths=[policy.maximum_context_tokens]*(trajectory_count*len(policy.sequence_orders))
        joint=check_capacity(inside(root,str(Path(run.output_path).parent/'joint')),directory/f'{job["model"]}-{phase}-joint-bound.json',joint_lengths,model,config,run,planning=True)
        reports.append({'model':job['model'],'model_revision':config.revision,'tokenizer_revision':config.tokenizer_revision,
                        'independent':independent,'joint_context_upper_bound':joint,
                        'joint_expected_bytes':None,'joint_assumption':'Every trajectory at declared maximum context; no expected-history claim',
                        'model_config_sha256':digest(hf.to_dict()),'input_identity':digest(identity)})
    result={'schema_version':1,'status':'PLANNING_ONLY','phase':phase,'source_sha256':source_hash(),
            'policy':sweep.storage.resolved() if sweep.storage else None,'models':reports,
            'weights_loaded':False,'study_model_inference':False,'cloud_acceptance':False,
            'assumptions':{'deduplication_savings':0,'recipe_savings':0,'compression_ratio':1,
                           'asset_download_cache_bytes':'not measured; assets used from local pinned cache',
                           'sae_training_resources':'unresolved; no training authorized',
                           'remote_allowance':'operator supplied; AWS quota/billing not verified'},
            'later_phases':'not forecast; each phase requires its own eligible inputs/policy'}
    write_json(root/'reports/readiness/storage'/f'{phase}-summary.json',result)
    return result

# Wiring: Expands one eligible phase across models/conditions; invokes collection preflight,
# resumable jobs and S3 handoff barriers before model advancement. Called by
# scripts/run_sweep.py, econ_interp.shared.release, among other consumers.
"""Complete-roster, phase-scoped production collection; never a small-run fallback."""
from pathlib import Path
from typing import Literal
import gc
import yaml
from pydantic import Field, model_validator

from econ_interp.shared.config import Strict, RunConfig, ModelConfig, StimuliConfig, load, resolve_run
from econ_interp.shared.guards import Blocked, no_go, frozen, verify_sources
from econ_interp.shared.io import read_json, write_json, file_hash, source_hash, digest, RecordStore
from econ_interp.shared.capture_config import CaptureMode, DEFAULT_CAPTURE_MODE, capture_recording
from econ_interp.shared.storage import StoragePolicy


class Member(Strict):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    model_config_path: str
    roles: list[Literal['screen', 'scale', 'primary_candidate', 'replication_candidate']]


class Phase(Strict):
    name: Literal['pilot-inference', 'profile-inference', 'train-validation-inference']
    split_manifest: str | None
    joint_policy: str


class JointPolicy(Strict):
    """Study-supplied history design, shared across models, not an implicit default."""
    schema_version: Literal[1]
    group_by: Literal['problem_id', 'matched_set_id', 'profile_dataset']
    sort_by: list[Literal['template', 'frame', 'order', 'item_index', 'wording_id', 'id']] = Field(min_length=1)
    maximum_turns: int = Field(gt=0)
    maximum_context_tokens: int = Field(gt=0)
    analysis_grouping: str = Field(min_length=1)
    sequence_orders: list[Literal['forward','reverse']] = Field(default_factory=lambda:['forward'],min_length=1)

    @model_validator(mode='after')
    def distinct_orders(self):
        if len(set(self.sequence_orders)) != len(self.sequence_orders):
            raise ValueError('Duplicate joint sequence order')
        return self


class Sweep(Strict):
    schema_version: Literal[1]
    scope: Literal['proposal_behavioral_sweep']
    study_design: str
    run_template: str
    runtime_profile: str
    output_path: str
    capture: CaptureMode = DEFAULT_CAPTURE_MODE
    storage: StoragePolicy | None = None
    models: list[Member] = Field(min_length=1)
    phases: list[Phase] = Field(min_length=1)
    conditions: list[Literal['independent', 'joint']]
    required_families: list[str] = Field(min_length=1)

    @model_validator(mode='after')
    def complete(self):
        if len({m.id for m in self.models}) != len(self.models) or len({m.model_config_path for m in self.models}) != len(self.models):
            raise ValueError('Duplicate sweep member or model config')
        if len({p.name for p in self.phases}) != len(self.phases):
            raise ValueError('Duplicate sweep phase')
        if {p.name for p in self.phases} != {'pilot-inference', 'profile-inference', 'train-validation-inference'}:
            raise ValueError('Sweep must declare pilot, profile and train/validation phases')
        if self.conditions != ['independent', 'joint']:
            raise ValueError('Production sweep requires independent followed by joint collection')
        if not 4 <= sum('screen' in m.roles for m in self.models) <= 6:
            raise ValueError('Proposal requires 4–6 behavioral screen models')
        if sum('scale' in m.roles for m in self.models) != 4:
            raise ValueError('Proposal requires all four scale-sweep checkpoints')
        for phase in self.phases:
            if (phase.name == 'train-validation-inference') != bool(phase.split_manifest):
                raise ValueError('Only train/validation uses a model-specific split-manifest pattern')
        return self


def inside(root, name):
    path = (Path(root)/name).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError(f'Sweep paths must stay within the package: {name}')
    return path


def output_root(sweep):
    """Keep capture runs separate from existing behavioral-only observations."""
    name = sweep.output_path if sweep.capture == 'off' else sweep.output_path + '-capture-' + sweep.capture
    if sweep.storage is not None:
        name += '-exact-' + digest(sweep.storage.model_dump())[:12]
    return Path(name)


def jobs(root, sweep, phase=None):
    """Expand every member, with no --model/subset escape hatch."""
    root = Path(root).resolve()
    selected = [p for p in sweep.phases if phase is None or p.name == phase]
    if not selected:
        raise ValueError(f'Phase not declared in sweep: {phase}')
    result = []
    for p in selected:
        for member in sweep.models:
            output = output_root(sweep)/member.id/p.name
            for condition in sweep.conditions:
                split = p.split_manifest.format(model=member.id) if p.split_manifest else None
                overrides = dict(phase=p.name, model_config_path=member.model_config_path,
                                 capture=sweep.capture, recording=capture_recording(sweep.capture),
                                 storage=sweep.storage.model_dump() if sweep.storage else None,
                                 output_path=str(output/condition), context_mode=condition,
                                 split_manifest=split,
                                 sequence_manifest=str(output/'sequence_manifest.json') if condition == 'joint' else None)
                run, _ = resolve_run(inside(root, sweep.run_template), overrides=overrides,
                                     runtime_profile=inside(root, sweep.runtime_profile))
                if run.purpose != 'study' or run.subset_count is not None or run.precision != 'bfloat16':
                    raise ValueError('Production sweep refuses exploratory/subset/non-bf16 runs')
                for name in (run.output_path, run.stimuli_path, run.model_config_path,
                             run.dependency_lock_path, run.split_manifest, run.sequence_manifest):
                    if name: inside(root, name)
                result.append({'model': member.id, 'phase': p.name, 'condition': condition,
                               'joint_policy': p.joint_policy, 'run': run})
    paths = [inside(root, j['run'].output_path) for j in result]
    if len(set(paths)) != len(paths):
        raise ValueError('Sweep outputs collide')
    return result


def inspect(root, sweep, phase=None, *, target=False, apparatus_only=False):
    """All failures are collected before any model is loaded. No fabricated GPU acceptance."""
    root = Path(root).resolve()
    gaps, checks = [], []
    def check(label, action):
        try:
            value = action()
            checks.append(label)
            return value
        except (ValueError, RuntimeError, OSError, KeyError, TypeError) as exc:
            gaps.append({'check': label, 'reason': str(exc)})

    check('source_contracts', lambda: verify_sources(root))
    check('stop_records', lambda: no_go(root))
    check('frozen_files', lambda: frozen(root))
    design = check('study_design', lambda: load(inside(root, sweep.study_design), StimuliConfig))
    if design is not None:
        if design.purpose != 'study':
            gaps.append({'check': 'study_design', 'reason': 'Full sweep requires purpose: study'})
        missing = set(sweep.required_families)-{f.name for f in design.families}
        if missing:
            gaps.append({'check': 'family_coverage', 'reason': 'Missing families: '+', '.join(sorted(missing))})
    model_values = []
    for member in sweep.models:
        model = check('model:'+member.id, lambda m=member: load(inside(root, m.model_config_path), ModelConfig))
        if model: model_values.append(model)
    if len({m.hf_id for m in model_values}) != len(model_values):
        gaps.append({'check': 'model_roster', 'reason': 'Distinct members resolve to the same checkpoint'})
    expanded = check('job_matrix', lambda: jobs(root, sweep, phase)) or []
    from econ_interp.shared.collection import implementation_blockers
    from econ_interp.shared.config import stage0_requirements
    check('stage0_configuration', lambda: stage0_requirements(root))
    for p in sweep.phases:
        if phase is None or p.name == phase:
            check('joint_policy:'+p.name, lambda p=p: load(inside(root, p.joint_policy), JointPolicy))
    from econ_interp.shared.response_protocol import GRID_PROTOCOL, authorize_grid

    # Adoption is independent of the host lock and can be checked on the authoring checkout.
    grid_directories = {j['run'].stimuli_path for j in expanded if j['run'].response_protocol == GRID_PROTOCOL}
    for directory in sorted(grid_directories):
        check('grid_adoption:'+directory,
              lambda directory=directory: authorize_grid(root, file_hash(inside(root, directory)/'design_manifest.json')))
    if grid_directories and not apparatus_only:
        from econ_mechanistic.shared.policy import validate_transition

        check('HUMAN-1', lambda: validate_transition(
            root, read_json(root/'decisions/HUMAN-1.json'), gate='HUMAN-1', model=None))
    # Construction artifacts are common across models; check integrity without weights.
    for directory in sorted({j['run'].stimuli_path for j in expanded}):
        def construction(directory=directory):
            path = inside(root, directory)
            manifest = read_json(path/'design_manifest.json')
            if manifest['purpose'] != 'study' or design is None or manifest['config_sha256'] != digest(design.model_dump()):
                raise ValueError('Constructed design is not the current full-study configuration')
            for name, sha in manifest['files'].items():
                if file_hash(inside(path, name)) != sha: raise ValueError('Stimulus checksum mismatch: '+name)
            if 'construction_acceptance.json' not in manifest['files'] or read_json(path/'construction_acceptance.json')['status'] != 'PASS':
                raise ValueError('Construction acceptance missing or failed')
        check('construction:'+directory, construction)
    for j in expanded:
        run = j['run']
        for reason in implementation_blockers(run):
            gaps.append({'check': j['model']+':'+j['phase'], 'reason': reason})
        if run.split_manifest:
            check('splits:'+j['model'], lambda r=run: read_json(inside(root, r.split_manifest)))
    evidence = check('local_software_evidence', lambda: read_json(root/'reports/readiness/local-software.json'))
    if evidence and (evidence.get('status') != 'OFFLINE_VERIFIED' or evidence.get('source_sha256') != source_hash()):
        gaps.append({'check': 'local_software_evidence', 'reason': 'Rerun scripts/validate_local.py for the current source'})
    if target:
        for name in sorted({j['run'].dependency_lock_path for j in expanded}):
            check('target_lock:'+name, lambda name=name: file_hash(inside(root, name)))
        if not gaps:
            from econ_interp.shared.collection import inputs
            for j in expanded:
                if j['condition'] == 'independent':
                    check('eligible_inputs:'+j['model']+':'+j['phase'], lambda j=j: inputs(root, j['run']))
    verified_status = 'APPARATUS_INPUTS_VERIFIED' if apparatus_only else 'COLLECTION_INPUTS_VERIFIED'
    return {'schema_version': 1, 'status': 'BLOCKED' if gaps else verified_status,
            'capture': sweep.capture, 'recording': capture_recording(sweep.capture),
            'storage': sweep.storage.resolved() if sweep.storage else None,
            'output_root': str(output_root(sweep)),
            'scope': sweep.scope, 'phase': phase, 'models': [m.id for m in sweep.models],
            'job_count': len(expanded), 'checks_passed': checks, 'gaps': gaps,
            'source_sha256': source_hash(), 'full_experiment_ready': False,
            'gpu_acceptance': False,
            'note': 'Collection inputs only. Fit/scorer integration and gated mechanistic stages are separately required. Target lock/runtime checks do not constitute a rehearsal.'}


def prepare_joint(root, job):
    """Bind the history to verified independent results; never fabricate a baseline."""
    from econ_interp.shared.joint import schedule_from_baseline
    run = job['run']
    policy = load(inside(root, job['joint_policy']), JointPolicy)
    baseline = str(Path(run.output_path).parent/'independent')
    schedule = schedule_from_baseline(inside(root, baseline), baseline,
                                     **policy.model_dump(exclude={'schema_version'}))
    path = inside(root, run.sequence_manifest)
    if path.exists() and read_json(path) != schedule:
        raise Blocked('Joint schedule changed; use a new sweep output root')
    write_json(path, schedule)


def preflight(root, sweep, phase):
    """Check exact production inputs without collecting a behavioral dataset.

    Fresh joint histories depend on completed independent collection. Report them
    as deferred; execute() must still preflight each job immediately before use.
    """
    from econ_interp.shared.config import require_step
    from econ_interp.shared.collection import execute as collect
    require_step('collect.'+phase)
    root = Path(root).resolve()
    if sweep.storage is not None and sweep.storage.remote:
        from econ_interp.shared.storage import destination
        destination(sweep.storage).check_private()
    report = inspect(root, sweep, phase, target=True, apparatus_only=True)
    write_json(root/'reports/readiness'/('sweep-'+phase+'-apparatus-inputs.json'), report)
    if report['gaps']:
        raise Blocked('Sweep has unresolved apparatus inputs; see reports/readiness/sweep-'+phase+'-apparatus-inputs.json')
    checked, deferred = [], []
    for job in jobs(root, sweep, phase):
        run = job['run']
        label = job['model']+'/'+job['condition']
        if job['condition'] == 'joint':
            baseline = inside(root, str(Path(run.output_path).parent/'independent'))
            if not (baseline/'complete.json').is_file():
                deferred.append({'job': label, 'reason': 'Completed independent baseline required'})
                continue
            prepare_joint(root, job)
        print(f"Production preflight: {label} / {phase}", flush=True)
        result = collect(root, run, preflight=True)
        if result.get('status') != 'PASS':
            raise Blocked('Preflight failed: '+label)
        checked.append(label)
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    return {'status': 'INDEPENDENT_PREFLIGHT_PASSED_JOINT_DEFERRED' if deferred else 'PHASE_PREFLIGHT_PASSED',
            'phase': phase, 'checked': checked, 'deferred': deferred,
            'scientific_gate_evidence': False, 'full_experiment_ready': False,
            'note': 'Apparatus checks only. Execution repeats exact per-job preflight; no dataset was collected.'}


def _execute(root, sweep, phase):
    """One authorized phase, complete roster, production preflight then resumable collection."""
    from econ_interp.shared.config import require_step
    require_step('collect.'+phase)
    root = Path(root).resolve()
    report = inspect(root, sweep, phase, target=True)
    write_json(root/'reports/readiness'/('sweep-'+phase+'.json'), report)
    if report['gaps']:
        raise Blocked('Sweep has unresolved prerequisites; see reports/readiness/sweep-'+phase+'.json')
    expanded = jobs(root, sweep, phase)
    identity = {'sweep': sweep.model_dump(), 'source_sha256': source_hash(), 'phase': phase,
                'configs': [j['run'].model_dump(exclude={'resume'}) for j in expanded],
                'models': {m.id: file_hash(inside(root, m.model_config_path)) for m in sweep.models},
                'policies': {j['joint_policy']: file_hash(inside(root, j['joint_policy'])) for j in expanded},
                'locks': {j['run'].dependency_lock_path: file_hash(inside(root, j['run'].dependency_lock_path)) for j in expanded},
                'gates': file_hash(root/'config/gates.yaml'),
                'splits': {j['run'].split_manifest: file_hash(inside(root, j['run'].split_manifest)) for j in expanded if j['run'].split_manifest},
                'designs': {j['run'].stimuli_path: file_hash(inside(root, j['run'].stimuli_path)/'design_manifest.json') for j in expanded}}
    from econ_interp.shared.checkpoint import continuation_source
    identity['source_sha256']=continuation_source(root,identity['source_sha256'])
    store = RecordStore(inside(root, str(output_root(sweep)))/'_sweep'/phase, identity)
    from econ_interp.shared.collection import execute as collect
    remote = sweep.storage is not None and sweep.storage.remote
    from econ_interp.shared.storage_handoff import job_closure, sync_model
    for index,j in enumerate(expanded):
        run = j['run']
        if j['condition'] == 'joint':
            prepare_joint(root, j)
        print(f"Production sweep: {j['model']} / {phase} / {j['condition']} / capture={run.capture}", flush=True)
        completed_path = inside(root,run.output_path)/'complete.json'
        # A sync-only resume verifies complete configured coverage without
        # loading models or repeating preflight/inference.
        if remote and completed_path.exists():
            job_closure(root,run,object_sink=lambda ref: None)
        else:
            if collect(root, run, preflight=True).get('status') != 'PASS':
                raise Blocked('Production preflight did not pass')
            result = collect(root, run)
            if result.get('status') != 'PASS':
                raise Blocked('Collection did not complete: '+str(result.get('status')))
        complete = read_json(completed_path)
        store.put(j['model']+'/'+j['condition'],
                  {'identity': complete['identity'], 'results_sha256': complete['results_sha256']})
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        if remote and j['condition'] == 'joint':
            handoff = sync_model(root,sweep.storage,store.identity,phase,j['model'],expanded[index-1:index+1],store.root)
            store.put(j['model']+'/remote_handoff',handoff)
            print(f"Model handoff verified: {handoff['uri']}; continuing within {phase}",flush=True)
    return {'status': 'PHASE_REMOTE_HANDOFF_COMPLETE' if remote else 'PHASE_COLLECTION_COMPLETE',
            'phase': phase, 'jobs': len(expanded), 'remote_handoff_verified':remote,
            'scientific_gate_evidence': False, 'full_experiment_complete': False}


from econ_interp.shared.storage_lifetime import collection_reader


@collection_reader
def execute(root,sweep,phase):
    from econ_interp.shared.storage import single_writer,destination
    if sweep.storage is None:
        return _execute(root,sweep,phase)
    with single_writer(inside(root,str(output_root(sweep)))/'_supervisor.lock'):
        if sweep.storage.remote:
            access=destination(sweep.storage).check_private()
            write_json(inside(root,str(output_root(sweep)))/'storage-access.json',access)
        return _execute(root,sweep,phase)


def resolve_models(root, sweep, *, leading_space, offline=False):
    """Local preparation only: verify exact metadata/tokenizers, never load weights."""
    from econ_interp.shared.config import require_step
    from econ_interp.shared.io import atomic_bytes
    from econ_interp.shared.models.adapters import label_ids, validate_labels, wrap
    from huggingface_hub import HfApi, constants
    from transformers import AutoConfig, AutoTokenizer
    require_step('model.resolve')
    root = Path(root).resolve()
    no_go(root); verify_sources(root)
    if frozen(root): raise Blocked('Model configs cannot change after the freeze')
    results = []
    for member in sweep.models:
        path = inside(root, member.model_config_path)
        value = yaml.safe_load(path.read_text())
        try:
            pin = value.get('revision')
            if not pin:
                if offline:
                    ref = Path(constants.HF_HUB_CACHE)/('models--'+value['hf_id'].replace('/', '--'))/'refs/main'
                    pin = ref.read_text().strip()
                else:
                    pin = HfApi().model_info(value['hf_id']).sha
            config_source = tokenizer_source = value['hf_id']
            if offline:
                cache = Path(constants.HF_HUB_CACHE)/('models--'+value['hf_id'].replace('/', '--'))/'snapshots'
                config_source = cache/pin
                tokenizer_source = cache/(value.get('tokenizer_revision') or pin)
                if not (config_source/'config.json').is_file() or not (tokenizer_source/'tokenizer.json').is_file():
                    raise ValueError('Pinned config/tokenizer assets are not complete in the local cache')
            cfg = AutoConfig.from_pretrained(config_source, revision=pin, local_files_only=offline, trust_remote_code=False)
            tok = AutoTokenizer.from_pretrained(tokenizer_source, revision=value.get('tokenizer_revision') or pin,
                                               local_files_only=offline, use_fast=True, trust_remote_code=False)
            if not tok.is_fast or cfg.model_type != value['architecture'] or getattr(cfg, 'quantization_config', None):
                raise ValueError('Unsupported tokenizer/architecture/quantization')
            if value.get('leading_space') is not None and value['leading_space'] != leading_space:
                raise ValueError('Requested spacing differs from existing pinned configuration')
            value.update(revision=pin, tokenizer_revision=value.get('tokenizer_revision') or pin,
                         leading_space=leading_space, n_layers=cfg.num_hidden_layers, d_model=cfg.hidden_size,
                         n_heads=cfg.num_attention_heads,
                         head_dim=getattr(cfg, 'head_dim', cfg.hidden_size//cfg.num_attention_heads),
                         cache_layers=list(range(cfg.num_hidden_layers)),
                         verified_label_ids={name: label_ids(tok, labels, leading_space) for name, labels in value['label_sets'].items()})
            model = ModelConfig.model_validate(value)
            text, _ = wrap(tok, {'body': 'Validate answer labels.\nAnswer:'}, model.chat_template, assistant_prefill=None)
            validate_labels(tok, model, text)
            # CE codes use the same actual next-token continuation convention.
            label_ids(tok, list('ABCDEFGHIJKLMNOPQRSTU'), leading_space, text)
            atomic_bytes(path, yaml.safe_dump(model.model_dump(), sort_keys=False).encode())
            result = {'model': member.id, 'status': 'METADATA_AND_TOKENIZER_VERIFIED',
                      'revision': pin, 'config_sha256': file_hash(path), 'weights_loaded': False}
            write_json(root/'reports/model_resolution'/(member.id+'.json'), result)
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            result = {'model': member.id, 'status': 'BLOCKED', 'reason': str(exc)}
        results.append(result)
    return {'status': 'BLOCKED' if any(r['status'] == 'BLOCKED' for r in results) else 'METADATA_VERIFIED',
            'models': results, 'weights_loaded': False, 'gpu_acceptance': False}

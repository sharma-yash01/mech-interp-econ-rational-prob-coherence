# Wiring: Builds self-contained package bundles and verifies joint handoffs; shared with
# deployment tools and model storage finalization. Called by scripts/release.py, econ_interp.shared.joint, among
# other consumers.
"""Portable source bundles and semantic joint handoffs; no readiness by assertion."""
from pathlib import Path
import io
import tarfile
from econ_interp.shared.io import read_json,write_json,file_hash,digest,read_parquet,source_hash
from econ_interp.shared.guards import Blocked,verify_sources


def write_joint_handoff(root,identity,rows,report):
    root=Path(root)
    value={'schema_version':3 if identity['run'].get('storage') else 2,'kind':'y1.joint_handoff','identity':digest(identity),
        'condition':'joint','status':'complete','scientific_analysis_authorized':False,
        'sequence_manifest_sha256':file_hash(root/'sequence_manifest.json'),
        'turn_ids':[r['id'] for r in rows],'scores':report['results_sha256'],
        'artifacts':{str(p.relative_to(root)):file_hash(p) for p in sorted(root.rglob('*'))
            if p.is_file() and p.name not in {'handoff.json','progress.json','complete.json','cache_estimate.json'} and not p.name.endswith('.partial') and not {'journal','reader-cache','shards','objects'} & set(p.relative_to(root).parts) and p.name!='storage-progress.json'},
        'requested_components':identity['run']['recording']['components']}
    if (root/'handoff.json').exists() and read_json(root/'handoff.json')!=value:
        raise ValueError('Joint handoff changed on resume')
    write_json(root/'handoff.json',value)
    return verify_joint_handoff(root)


def verify_joint_handoff(root):
    root=Path(root).resolve(); manifest=read_json(root/'handoff.json')
    if manifest.get('kind')!='y1.joint_handoff' or manifest.get('schema_version') not in {2,3}: raise ValueError('Unsupported joint handoff schema')
    for name,sha in manifest['artifacts'].items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_hash(path)!=sha: raise ValueError('Joint artifact integrity failure: '+name)
    schedule=read_json(root/'sequence_manifest.json'); expected=[]; previous={}; histories={}
    from econ_interp.shared.joint import turn_key
    for sequence in schedule['sequences']:
        expected.extend(turn_key(sequence['id'],i,p) for i,p in enumerate(sequence['prompt_ids']))
    rows=[row for name in manifest['scores'] for row in read_parquet(root/name)]
    if [r['id'] for r in rows]!=expected or expected!=manifest['turn_ids']: raise ValueError('Joint handoff incomplete/duplicate/out of order')
    for r in rows:
        j=r['joint']; seq=j['sequence_id']
        if j['parent_transcript_hash']!=previous.get(seq): raise ValueError('Broken transcript parent join')
        if j['encoding_sha256']!=digest(r['encoding']) or j['candidate_encodings_sha256']!=digest(r['candidate_encodings']): raise ValueError('Joint encoding join mismatch')
        history=histories.get(seq,[])+[{'role':'user','content':r['prompt']['body'][:-len('\nAnswer:')]},{'role':'assistant','content':r['history_answer']}]
        if r['next_history']!=history or r['transcript_hash']!=digest(history): raise ValueError('Joint transcript state mismatch')
        previous[seq]=r['transcript_hash']; histories[seq]=history
        from econ_interp.shared.collection import selected_response
        if r['selected_response'] != selected_response(r['readout'],r['prompt']): raise ValueError('Selected history answer disagrees with scores')
        from econ_interp.shared.cache.cache import verify_record
        for ref in r['archive_records']:
            from econ_interp.shared.handoff import archive_location
            archive=archive_location(root,r['id'],'joint')
            record_path=archive/'records'/(( 'exploratory-' if ref['id'].startswith('exploratory-') else '')+digest(ref['id'])+'.json')
            obj=read_json(record_path)
            if obj['sha256']!=digest(obj['record']) or digest(obj['record'])!=ref['sha256']: raise ValueError('Joint recording join mismatch')
            verify_record(archive,obj['record'])
    return {'status':'SEMANTICALLY_VERIFIED','turns':len(rows),'analysis_authorized':False}


def bundle(root,destination,*,include_stimuli=True):
    """One self-contained package; no credentials, weights or observations.

    Production bundles include the checksummed construction inputs. Source-only
    bundles remain independently buildable from config/stimuli.yaml.
    """
    root=Path(root).resolve(); destination=Path(destination).resolve(); verify_sources(root)
    files={}
    def add(path):
        resolved=path.resolve()
        if not resolved.is_relative_to(root) or not resolved.is_file():
            raise ValueError(f'Bundle input must be a file inside the package: {path}')
        files[str(path.relative_to(root))]=path
    for directory in ('src','scripts','tests','config','requirements','decisions','prereg'):
        for p in sorted((root/directory).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in {'.py','.json','.yaml','.yml','.in','.lock','.sh','.slurm','.md'}:
                add(p)
    for name in ('pyproject.toml','requirements.in','requirements.lock','README.md','AGENTS.md','PLAN.md','STAGE0_IMPLEMENTATION.md'):
        p=root/name
        if p.is_file(): add(p)
    for p in sorted((root/'reports/readiness').glob('*')):
        if p.is_file() and p.suffix in {'.json','.md'}:
            add(p)
    if include_stimuli:
        from econ_interp.shared.config import load, StimuliConfig
        stimuli=root/'artifacts/stimuli'
        if not (stimuli/'design_manifest.json').is_file():
            raise ValueError('Build artifacts/stimuli before bundling, or use --source-only')
        design=read_json(stimuli/'design_manifest.json')
        if (design.get('purpose')!='study' or
                design.get('config_sha256')!=digest(load(root/'config/stimuli.yaml',StimuliConfig).model_dump())):
            raise ValueError('Stimulus construction does not match the current study configuration')
        if ('construction_acceptance.json' not in design['files'] or
                read_json(stimuli/'construction_acceptance.json').get('status')!='PASS'):
            raise ValueError('Stimulus construction acceptance is missing or failed')
        if not set(design['prompt_files'])<=design['files'].keys():
            raise ValueError('Unhashed stimulus prompt files')
        add(stimuli/'design_manifest.json')
        for name,sha in design['files'].items():
            p=stimuli/name
            if not p.resolve().is_relative_to(stimuli.resolve()) or not p.is_file() or file_hash(p)!=sha:
                raise ValueError(f'Stimulus checksum/path mismatch: {name}')
            add(p)
    manifest={'schema_version':2,'source_sha256':source_hash(),'files':{name:file_hash(p) for name,p in files.items()},
              'includes_stimuli':include_stimuli,'acceptance':'UNTESTED_ON_TARGET',
              'excluded':['weights','credentials','venvs','observations','activations']}
    destination.parent.mkdir(parents=True,exist_ok=True)
    with tarfile.open(destination,'w:gz') as tar:
        for name,p in files.items():
            payload=p.read_bytes(); info=tarfile.TarInfo(root.name+'/'+name); info.size=len(payload); info.mode=0o755 if p.suffix in {'.sh','.slurm'} else 0o644
            tar.addfile(info,io.BytesIO(payload))
        payload=__import__('json').dumps(manifest,sort_keys=True,indent=2).encode()
        info=tarfile.TarInfo(root.name+'/release-manifest.json'); info.size=len(payload); tar.addfile(info,io.BytesIO(payload))
    return {'status':'BUNDLED_NOT_TARGET_ACCEPTED','path':str(destination),'sha256':file_hash(destination),'files':len(files),'includes_stimuli':include_stimuli}


def verify_bundle(directory):
    directory=Path(directory).resolve(); manifest=read_json(directory/'release-manifest.json')
    for name,sha in manifest['files'].items():
        path=(directory/name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or file_hash(path)!=sha: raise ValueError('Release integrity failure: '+name)
    return {'status':'INTEGRITY_VERIFIED','files':len(manifest['files'])}


def readiness(root):
    from econ_interp.shared.config import load,StimuliConfig,stage0_requirements
    from econ_interp.stage0.profile.vendor import verify
    root=Path(root); gaps=[]
    for label,check in [('study_design',lambda:load(root/'config/stimuli.yaml',StimuliConfig)),('stage0_configuration',lambda:stage0_requirements(root)),('source_contracts',lambda:verify_sources(root))]:
        try: check()
        except Exception as exc: gaps.append({'capability':label,'reason':str(exc)})
    for label,reason in [('linux_nvidia_acceptance','Requires a clean target install, full interfaces, capture fidelity and resumed joint completion'),
        ('full_study_fit_specs','Resolved model comparisons, DEF-17 unseen-item prediction and actual pilot fit evidence required'),
        ('adaptive_scientific_config','Grid, anchors, budgets, presentation and uncertainty settings must be supplied'),
        ('path_patching_acceptance','Separate path apparatus is implemented; actual-checkpoint validation, paired controller controls and C6/HUMAN-5 execution remain outstanding'),
        ('expanded_models','MoE and expanded families through 120B, multi-GPU placement and sharded equivalence acceptance remain unimplemented'),
        ('later_analysis_pipeline','Production DAS, probes, SAE fitting/interventions and full causal controls/reporting are not implemented'),
        ('joint_profile_analysis','Joint dataset-level economic profiles and resolved history-model identification require further work')]: gaps.append({'capability':label,'reason':reason})
    from econ_interp.shared.sweep import Sweep,inspect
    try:
        sweep=inspect(root,load(root/'config/experiment/full-sweep.yaml',Sweep))
    except Exception as exc:
        sweep={'status':'BLOCKED','reason':str(exc)}
    return {'schema_version':1,'source_sha256':source_hash(),'status':'NOT_FULL_SUITE_READY',
        'production_sweep':sweep,
        'scorers':verify(root),'implemented':['independent_collection','joint_collection','dense_component_capture','study_owned_scorers','adaptive_controller','secondary_joint_fit_interface','separate_path_apparatus','paired_search','portable_bundle'],
        'gaps':gaps,'scientific_gate_evidence':False}

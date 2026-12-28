"""Resolve the core Stage 0 recipes for the four approved expansion candidates."""
from pathlib import Path

import yaml

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes
from econ_interp.stage0.expansion_freeze import ROSTER
from econ_mechanistic.shared.policy import REQUIRED


BASE = 'qwen2.5-7b-instruct'
# D28 and D39: screened models that join the core cohort. The cohort freeze covers them, not an expansion freeze.
CORE_ADDED = ('qwen2.5-72b-instruct', 'qwen3-32b')
CORE_ADDED_AUTHORITY = 'decisions/USER-2026-12-27-job2-scope-and-rules.yaml'


def _add_freeze(generated, model, model_config, job, profile, original, swapped):
    gates = sorted(REQUIRED['HUMAN-2'] | {'C3.confounds'})
    generated['freeze.yaml'] = {
        'model': model, 'model_config': model_config,
        'gate_reports': [f'reports/gates/{model}.{gate}.json' for gate in gates],
        'inputs': [*[f'reports/{model}./{gate}.evidence.json' for gate in gates],
                   'decisions/HUMAN-1.json', 'decisions/USER-2026-12-25-job2-measurement.yaml', 'artifacts/stimuli/design_manifest.json',
                   'artifacts/stimuli/prompts.json', 'artifacts/stimuli-label-swap/design_manifest.json',
                   'artifacts/stimuli-label-swap/prompts.json',
                   generated['pair-inputs.yaml']['split_manifest'], job+'/pairs/pairs.parquet',
                   job+'/pairs/clusters.json', job+'/pilot-fit/selected.fit.json',
                   job+'/train-fit/selected.fit.json', job+'/train-fit/fits.parquet',
                   job+'/fit-recovery.json', profile+'/evaluation/profile.parquet',
                   job+'/power/power.json', f'artifacts/job1-train-validation/{model}/independent/complete.json',
                   f'artifacts/label-swap/{model}/train-validation-independent/complete.json',
                   original['scores'][0]+'/complete.json', swapped['scores'][0]+'/complete.json',
                   profile+'/independent/complete.json',
                   'artifacts/job1-profile/shared-acceptance/synthetic.json'],
        'output': f'prereg/expansion/{model}.json'}
    generated['screening-freeze.yaml'] = {'model': model, 'model_config': model_config,
        'gate_reports': [f'reports/gates/{model}.C2.valid_mass.json'],
        'inputs': [f'reports/{model}./C2.valid_mass.evidence.json', original['scores'][0]+'/complete.json'],
        'output': f'prereg/expansion/{model}.json'}


def prepare_core_added(root):
    """Fill job1-config/exploratory-<model> with the core recipe set; existing files must already match."""
    root = Path(root).resolve()
    if 'D39_core_cohort' not in parse_data((root/CORE_ADDED_AUTHORITY).read_bytes())['instructions']:
        raise Blocked('Record the core cohort decision before writing its recipes')
    return prepare(root, root/'job1-config', names=CORE_ADDED, expansion=False)


def prepare(root, output, *, names=None, expansion=True):
    root, output = Path(root).resolve(), Path(output).resolve()
    roster = parse_data((root/ROSTER).read_bytes())['instructions']
    base = root/'job1-config'/BASE
    configs = {path.name: parse_data(path.read_bytes()) for path in base.glob('*.yaml')}
    core_pilot = configs['pilot-valid-mass.yaml']['scores'][0]
    written = {}
    for name in names or roster['expansion_causal_if_gates_pass']:
        model = 'exploratory-'+name
        prior = root/'job1-config'/model
        original = parse_data((prior/'pilot-valid-mass.yaml').read_bytes())
        swapped = parse_data((prior/'pilot-label-swap-valid-mass.yaml').read_bytes())
        if original['model'] != model or swapped['model'] != model:
            raise Blocked('Expansion model differs from its crossed pilot configuration')

        def resolve(value):
            if isinstance(value, str):
                return original['scores'][0] if value == core_pilot else value.replace(BASE, model)
            if isinstance(value, list):
                return [resolve(v) for v in value]
            if isinstance(value, dict):
                return {k: resolve(v) for k, v in value.items()}
            return value

        generated = {name: resolve(payload) for name, payload in configs.items()}
        generated.update({'pilot-valid-mass.yaml': original, 'pilot-label-swap-valid-mass.yaml': swapped})
        job = f'artifacts/job1/{model}'
        profile = f'artifacts/job1-profile/{model}'
        model_config = f'config/models/{model}.yaml'
        generated['fit-recovery.yaml'] = {'pilot_config': f'{output.relative_to(root)}/{model}/pilot-fit.yaml',
                                         'fit_directories': [job+'/pilot-fit', job+'/train-fit'],
                                         'output': job+'/fit-recovery.json'}
        if expansion:
            _add_freeze(generated, model, model_config, job, profile, original, swapped)
        else:
            coverage = parse_data((root/'config/scientific-spec.yaml').read_bytes())['coverage']
            if model == coverage['main_primary_candidate']:
                generated['fit-recovery.yaml']['boundary_review'] = f'decisions/fit-boundary-{model}.yaml'
            generated['confounds.yaml'].update(
                ev_rows=job+'/pair-inputs/dissociation-ev.json', inputs_manifest=job+'/pair-inputs/inputs.json',
                utility_report=f'reports/gates/{model}.C2.utility_gate.json',
                utility_evidence=f'reports/{model}./C2.utility_gate.evidence.json')
            repair = job+'/close-call-repair'
            train = generated['train-fit.yaml']
            generated['close-call-repair.yaml'] = {
                **{key: train[key] for key in ('stimuli', 'swapped_stimuli', 'split_manifest', 'model', 'pilot_output')},
                'scores': train['scores'][-1:], 'swapped_scores': train['swapped_scores'][-1:],
                'cluster_manifest': job+'/close-call-clusters/clusters.json',
                'stimuli_config': generated['pair-inputs.yaml']['stimuli_config'],
                'certainty_report': f'reports/gates/{model}.C2.certainty.json',
                'certainty_evidence': f'reports/{model}./C2.certainty.evidence.json', 'output': repair}
            generated['close-call-clusters.yaml'] = {
                'stimuli': train['stimuli'], 'split_manifest': train['split_manifest'],
                'dependency_links': 'job1-config/shared/no-links.json', 'output': job+'/close-call-clusters/clusters.json'}
            generated['re-emit-roster-gates.yaml'] = {'model': model}
            generated['pair-inputs.yaml'].update(stimuli=repair+'/stimuli', swapped_stimuli=repair+'/stimuli-label-swap',
                                                 close_call_repair=repair+'/repair.json')
            generated['pairs.yaml']['pair_input_manifest'] = job+'/pair-inputs/inputs.json'
            generated['power-inputs.yaml']['study_clusters'] = job+'/pairs/clusters.json'
            certainty = {
                'certainty_report': f'reports/gates/{model}.C2.certainty.json',
                'certainty_evidence': f'reports/{model}./C2.certainty.evidence.json',
            }
            generated['train-fit.yaml'].update(certainty, bootstrap_workers=40)
            generated['evaluate.yaml'].update(certainty, study_pairs=job+'/pairs/pairs.parquet')
        for filename, config in sorted(generated.items()):
            target = output/model/filename
            if target.exists():
                if parse_data(target.read_bytes()) != config:
                    raise Blocked(f'Expansion recipe already exists with different settings: {target}')
            else:
                atomic_bytes(target, yaml.safe_dump(config, sort_keys=False).encode())
        written[model] = sorted(generated)
    return written

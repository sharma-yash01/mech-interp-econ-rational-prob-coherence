"""Run the contracted Job 2 workflow on a sealed synthetic Job 1 bundle."""
from types import SimpleNamespace

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.shared.models.registry import boundaries
from econ_mechanistic.shared.branches import stage
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.stage1 import archive_probe, screen
from econ_mechanistic.stage1.probe_profiles import grid_profile, rsa_alpha_difference


class FixtureTokenizer:
    """Small deterministic ASCII tokenizer for the empty-assistant rendering path."""

    def encode(self, text, **kwargs):
        return list(text.encode('ascii'))

    def decode(self, ids, **kwargs):
        return bytes(ids).decode('ascii')

    def __call__(self, text, **kwargs):
        return {'input_ids': self.encode(text), 'offset_mapping': [(i, i+1) for i in range(len(text))]}

    def convert_ids_to_tokens(self, token):
        return chr(token)

    def apply_chat_template(self, messages, *, add_generation_prompt, **kwargs):
        text = ''.join(f"<{m['role']}>{m['content']}</{m['role']}>" for m in messages)
        return text+'<assistant>' if add_generation_prompt else text


def validate_bundle(config):
    bundle = config['job2']
    inputs, freeze = bundle['inputs'], bundle['freeze']
    if (freeze.get('purpose') != 'fixture' or freeze.get('eligibility') != 'ELIGIBLE'
            or freeze.get('inputs_sha256') != digest(inputs)
            or freeze.get('model_sha256') != digest(config['model'])):
        raise Blocked('Missing or changed eligible synthetic Job 1 freeze')
    if set(inputs['assignments'].values()) != {'fixture'}:
        raise Blocked('Synthetic freeze cannot contain protected or study splits')
    rows = [*inputs['prompts'], *inputs['train'], *inputs['validation']]
    if any(row['split'] != 'fixture' for row in rows):
        raise Blocked('Synthetic Job 2 rejects study and protected rows before loading a model')
    return inputs


def run(context, step):
    inputs = validate_bundle(context.config)
    seed = context.config['seed']
    repetitions = context.repetitions
    kernel = context.kernel
    layers = [f'model.layers.{i}' for i in range(kernel.model.config.num_hidden_layers)]
    gates = context.gates
    npe_min = gates['localization']['npe_min']
    encoded_pairs = None
    if step in {4, 5}:
        prompts = {row['id']: row for row in inputs['prompts']}
        templates = {k: SimpleNamespace(**v) for k, v in inputs['templates'].items()}
        tokenizer = FixtureTokenizer()
        spec = SimpleNamespace(chat_template='instruct', leading_space=False)
        encoded_pairs = [encode_pair(pair, prompts, templates, tokenizer, spec, revision=kernel.revision,
                                     assignments=inputs['assignments'], clusters=inputs['clusters'],
                                     allowed_splits={'fixture'}) for pair in inputs['pairs']]
        for pair in encoded_pairs:
            recipient = pair['recipient']
            actual = {k: recipient[k] for k in ('input_ids', 'answer_position', 'label_ids', 'sites')}
            if actual != inputs['collected_encoding'][recipient['id']]:
                raise Blocked('Fixture recipient does not reproduce the Job 1 tokenizer record')
    if step == 4:
        return screen.localize(kernel, encoded_pairs, layers=layers, primary=gates['primary_analysis'],
                               seed=seed, repetitions=repetitions, npe_min=npe_min)

    previous = context.output/f'fixture-step{step-1:02d}.json'
    prior = read_json(previous)
    if (prior.get('analysis') != 'fixture' or prior.get('scientific_pass') is not False
            or prior.get('input_sha256') != digest(context.config) or prior.get('model_revision') != kernel.revision
            or prior.get('result_sha256') != digest(prior['result'])):
        raise Blocked('Stale Job 2 fixture predecessor')
    value = prior['result']
    if step == 5:
        if value['decision'] == 'PASS':
            result = screen.route(kernel, encoded_pairs, value, layers=layers, attention_path='self_attn',
                                  repetitions=repetitions, seed=seed, cost_max=gates['routing']['knockout_cost_max'],
                                  npe_min=npe_min, count=gates['das']['n_sites'])
        else:
            result = {'decision': 'UNRESOLVED', 'sites': [], 'knockouts': []}
        reports = [_gate(context, 4, 'C2.localization', value), _gate(context, 5, 'C2.routing', result)]
        try:
            transition = stage('HUMAN-3', kernel.revision, reports)
        except Blocked:
            transition = {'decision': 'UNRESOLVED', 'branch': 'routing_or_localization_unresolved'}
        return {**result, 'fixture_HUMAN_3': {**transition, 'fixture': True}, 'gate_shapes': reports,
                'predecessor_sha256': file_hash(previous)}

    if value['fixture_HUMAN_3'] != {'decision': 'CONTINUE', 'branch': 'sites_frozen', 'fixture': True}:
        raise Blocked('Probe fixture requires a continuing fixture HUMAN-3 with frozen sites')
    localization = context.output/'fixture-step04.json'
    if value['predecessor_sha256'] != file_hash(localization):
        raise Blocked('Fixture HUMAN-3 no longer binds the localization result')
    train, validation = ([context.row(row) for row in inputs[key]] for key in ('train', 'validation'))
    if set(r['cluster_id'] for r in train) & set(r['cluster_id'] for r in validation):
        raise Blocked('Probe development clusters overlap')
    output = context.output/'archive'
    rows = train+validation
    archived, estimate, index = archive_probe.archive(kernel, context.root, output, rows,
                                                     boundaries(context.architecture, len(layers)), context.config['job2']['archive'])
    context.artifact('fixture-archive-index.json', {'records': index, 'fixture': True})
    results = []
    for site in value['sites']:
        def read(boundary):
            return tuple(archive_probe.features(output, archived, bucket, boundary, site['role'])
                         for bucket in (train, validation))
        report = archive_probe.analyze(train, validation, read(f"layer.{site['layer']}.output"),
                                       read('layer.0.output'), context.config['probe'], seed=seed)
        results.append({'site': site, **report})
    diagnostics = {}
    for key, definition in inputs.get('profiles', {}).items():
        if key not in {'curvature', 'weighting'}:
            raise ValueError('Unexpected fixture profile')
        threshold = {'curvature': 'curvature_peak_minus_ev_r2_min',
                     'weighting': 'weighting_peak_minus_gamma1_r2_min'}[key]
        diagnostics[key] = grid_profile(rows=validation, min_gain=gates['probes'][threshold],
                                        repetitions=repetitions, seed=seed, **definition)
    if 'number_geometry' in inputs:
        diagnostics['number_geometry'] = rsa_alpha_difference(rows=validation, seed=seed, **inputs['number_geometry'])
    return {'interpretation': 'correlational', 'record_count': len(archived), 'profile_fixtures': diagnostics,
            'residual_bytes': estimate['residual_bytes'], 'predecessor_sha256': file_hash(previous), 'sites': results}


def _gate(context, step, name, value):
    return {'gate_id': name, 'step': step, 'model': context.kernel.revision, 'analysis': 'primary',
            'inputs_sha256': digest(value), 'statistic': None, 'ci95': None, 'threshold': {},
            'permuted_p95': None, 'decision': value['decision'],
            'branch_taken': value.get('branch_taken', 'routing'), 'timestamp': 'fixture', 'git_commit': 'fixture'}

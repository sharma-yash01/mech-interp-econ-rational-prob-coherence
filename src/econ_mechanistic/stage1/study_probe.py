"""Archive-backed Step 6 runner for a frozen development probe design."""
import numpy as np

from econ_interp.shared.guards import Blocked, decision
from econ_interp.shared.io import file_hash, read_json, read_parquet, write_json
from econ_interp.shared.models.adapters import load_model
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.storage import policy_from_env
from econ_interp.shared.storage_async import queue_file
from econ_interp.shared.storage_runtime import require_upload_service
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.stage1 import archive_probe
from econ_mechanistic.stage1.probe_profiles import grid_profile, rsa_alpha_difference
from econ_mechanistic.stage1.probes import fit_probe


def authorizer(assignments, clusters, spec):
    def authorized(row):
        p = row['problem_id']
        if (row['split'] not in {'train', 'validation'} or assignments.get(p) != row['split']
                or clusters.get(p) != row['cluster_id'] or row['family'] != 'gain'
                or row['model_revision'] != spec.revision or row['tokenizer_revision'] != spec.tokenizer_revision):
            raise Blocked('Probe design contains an ineligible encoded trajectory')
    return authorized


def load_design(root, config, spec, gates, *, freeze=None):
    """Verify the frozen Step 6 bundle before any model is loaded."""
    probe = config['probe']
    if freeze is None:
        freeze = read_json(safe_path(root, config['expansion_freeze'] or 'prereg/frozen.json'))['files']
    design_path = safe_path(root, probe['design'])
    if freeze.get(probe['design']) != file_hash(design_path):
        raise Blocked('Probe analysis design is outside the model freeze')
    design = read_json(design_path)
    if design.get('model') != spec.name or design.get('schema_version') != 1:
        raise Blocked('Incorrect model or schema for probe design')
    paths = [design[k] for k in ('rows', 'analysis_clusters', 'fitted', 'geometry_draws')]
    if any(freeze.get(path) != file_hash(safe_path(root, path)) for path in paths):
        raise Blocked('Probe bundle inputs are outside the model freeze')
    if any(freeze.get(path) != expected for path, expected in design['inputs'].items()):
        raise Blocked('Probe bundle source hashes differ from the model freeze')
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    clusters = read_json(safe_path(root, design['analysis_clusters']))
    fit = read_json(safe_path(root, design['fitted']))
    rows = list(read_parquet(safe_path(root, design['rows'])))
    authorized = authorizer(assignments, clusters, spec)
    for row in rows:
        authorized(row)
    train, validation = ([row for row in rows if row['split'] == split] for split in ('train', 'validation'))
    if not train or not validation or set(r['cluster_id'] for r in train) & set(r['cluster_id'] for r in validation):
        raise Blocked('Probe design needs disjoint train and validation dependency clusters')
    required_targets = {'utility', 'ev', 'max_payoff', 'min_payoff', 'max_probability', 'probability_of_minimum'}
    if any(set(row['targets']) != required_targets for row in rows):
        raise Blocked('Probe design omitted a required target or cue')
    expected_profiles = {'curvature', 'weighting'} if fit['spec']['family'] == 'rdu' else {'curvature'}
    if set(design['behavioral_intervals']) != expected_profiles:
        raise Blocked('Probe design is missing fitted behavioral intervals')
    geometry_draws = read_json(safe_path(root, design['geometry_draws']))
    if len(geometry_draws) != gates['bootstrap']['descriptive_B']:
        raise Blocked('Number geometry draw count differs from the frozen bootstrap setting')
    return {'design': design, 'rows': rows, 'train': train, 'validation': validation, 'fit': fit,
            'geometry_draws': geometry_draws, 'profiles': expected_profiles, 'authorized': authorized}


def run(root, output, config, spec, methods, gates, settings, *, pre_freeze=False):
    probe = config.get('probe')
    if ('probe_profiles_and_number_geometry' in methods['pending_study_rules']
            or methods.get('probe_design') != 'frozen_development_targets_v1'
            or not isinstance(probe, dict) or set(probe) != {'design', 'archive'}):
        raise Blocked('Step 6 requires the resolved frozen probe design and archive settings')
    if pre_freeze:
        from econ_mechanistic.shared import pre_freeze as early
        if (root/early.CONTINUATION_AUTHORITY).is_file():
            bound_path, record = early.verify_continuation(root, output, spec.name)
            sites = record['sites']
        else:
            bound_path, sites = early.sites(root, output, spec.name)
        bundle = load_design(root, config, spec, gates, freeze=early.seal_probe(root, spec.name, step=6)['files'])
    else:
        transition = decision(root, 'HUMAN-3', spec.name)
        sites_path = (output/'frozen-sites.json').relative_to(root).as_posix()
        bound_path = safe_path(root, sites_path)
        if transition['outputs'].get(sites_path) != file_hash(bound_path):
            raise Blocked('Probe run is outside the model-specific frozen site inventory')
        sites = read_json(bound_path)['sites']
        if not sites or transition['evaluation']['branch'] != 'sites_frozen':
            raise Blocked('Step 6 needs at least one routed site')
        bundle = load_design(root, config, spec, gates)
    design, rows, train, validation = (bundle[k] for k in ('design', 'rows', 'train', 'validation'))
    geometry_draws, expected_profiles, authorized = (bundle[k] for k in ('geometry_draws', 'profiles', 'authorized'))
    policy = policy_from_env()
    if policy.backend != 's3':
        raise Blocked('The full study archive requires the registered S3 destination')
    ledger = require_upload_service(root)
    prefix = f'{policy.prefix}/job2/{spec.name}/{output.name}'
    policy = policy.model_copy(update={'prefix': prefix+'/residual', 'representation': 'exact_chunks_v1',
                                       'transfer_interval_seconds': None})
    model, _ = load_model(spec, config['device'])
    kernel = LiveInterventions(model, spec.revision, authorize=authorized)
    storage = output/'archive'
    estimate_config = probe['archive']
    if estimate_config.get('dtype') != 'bfloat16':
        raise Blocked('Job 2 archive storage precision must match the frozen bf16 policy')
    records, estimate, archive_index = archive_probe.archive(
        kernel, root, storage, rows, boundaries(spec.architecture, spec.n_layers, spec.layer_module_path),
        estimate_config, storage_policy=policy)
    index_file = output/'archive-index.json'
    index = {'records': archive_index, 'fixture': False, 'model': spec.name, 'revision': spec.revision,
             'archive_directory': 'archive', 'archive_identity_sha256': file_hash(storage/'records/identity.json'),
             'storage_sha256': file_hash(storage/'storage.json'), 'archive_prefix': policy.prefix}
    if index_file.exists() and index != read_json(index_file):
        raise Blocked('Archive index differs from the sealed run')
    if not index_file.exists():
        write_json(index_file, index)
    index_ref = queue_file(ledger, policy, index_file, f'{policy.prefix}/archive-index.json')
    ledger.wait(scope=output)
    results = []
    downloads = {'objects': 0, 'bytes': 0}
    layer1_by_role = {}
    for site in sites:
        boundary = f"layer.{site['layer']}.output"

        def read(name):
            return tuple(archive_probe.features(storage, records, group, name, site['role'], transfers=downloads)
                         for group in (train, validation))

        features = read(boundary)
        role = site['role']
        if role not in layer1_by_role:
            layer1_by_role[role] = features if site['layer'] == 0 else read('layer.0.output')
        report = archive_probe.analyze(train, validation, features, layer1_by_role[role], settings, seed=config['seed'])
        span_archive = None
        if role == 'a_span':
            name = f"layer-{site['layer']}"
            span_policy = policy.model_copy(update={'prefix': f'{prefix}/span-sites/{name}'})
            span_archive = archive_probe.archive_span_features(root, output/'span-sites'/name, (train, validation),
                                                               features, span_policy)
        profiles = {}
        train_groups, validation_groups = ([r['cluster_id'] for r in group] for group in (train, validation))
        for key in sorted(expected_profiles):
            grid = settings[key+'_grid']
            y = np.array([r['profile_values'][key] for r in train], float).T
            vy = np.array([r['profile_values'][key] for r in validation], float).T
            if y.shape != (len(grid), len(train)) or vy.shape != (len(grid), len(validation)):
                raise Blocked('Probe profile values differ from the frozen parameter grid')
            estimated = [fit_probe(features[0], left, train_groups, features[1], right, validation_groups, settings)[1]
                         ['validation_predictions'] for left, right in zip(y, vy)]
            threshold = ('curvature_peak_minus_ev_r2_min' if key == 'curvature' else 'weighting_peak_minus_gamma1_r2_min')
            mask = [r['dissociation' if key == 'curvature' else 'longshot'] for r in validation]
            profiles[key] = grid_profile(grid, vy, estimated, validation, mask,
                                         behavioral_ci=design['behavioral_intervals'][key], min_gain=gates['probes'][threshold],
                                         repetitions=gates['bootstrap']['descriptive_B'], seed=config['seed'])
        diagnostic_rows = []
        for row in validation:
            for payoff in row.get('geometry_payoffs', []):
                tokens = payoff['positions']
                if not tokens or not set(tokens) <= set(row['sites']['a']['numbers']):
                    raise Blocked('Number geometry requires declared option-A payoff tokens')
                diagnostic_rows.append({**row, 'answer_position': tokens[-1], 'amount': payoff['amount'],
                                        'sites': {**row['sites'], 'a': {**row['sites']['a'], 'span': tokens}}})
        if len({r['cluster_id'] for r in diagnostic_rows}) < 2:
            raise Blocked('Number geometry has insufficient validation clusters')
        geometry = archive_probe.features(storage, records, diagnostic_rows, boundary, 'a_span', transfers=downloads)
        number_geometry = rsa_alpha_difference(geometry, [r['amount'] for r in diagnostic_rows], diagnostic_rows,
                                               settings['curvature_grid'], geometry_draws, seed=config['seed'])
        results.append({'site': site, **report, 'profiles': profiles, 'number_geometry': number_geometry,
                        'target_aliases': {'chance_of_winning': {'target': 'probability_of_minimum',
                                                               'offset_from_signed_target': 1}},
                        'span_archive': span_archive})
    return {'decision': 'WRITTEN', 'analysis': 'exploratory' if pre_freeze or config['expansion_freeze'] else 'primary',
            'interpretation': 'correlational', 'frozen_sites_sha256': file_hash(bound_path),
            'archive_index': str(index_file.relative_to(root)), 'archive_index_sha256': file_hash(index_file),
            'archive_index_object': index_ref, 'probe_downloads': downloads, 'records': len(records),
            'residual_bytes': estimate['residual_bytes'], 'sites': results}

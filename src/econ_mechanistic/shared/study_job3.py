"""Admit, seal, and execute one model's serial development-only Step 7."""

from contextlib import contextmanager, nullcontext
import fcntl
from pathlib import Path

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, decision, execution_scope, no_go
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, read_parquet, source_hash
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.gate_scope import bound_gate
from econ_interp.stage0.stimuli.development_pairs import load_view, verify_view
from econ_mechanistic.shared import pre_freeze as early
from econ_mechanistic.shared import study_job2 as job2
from econ_mechanistic.shared.interventions import LiveInterventions, Site, positions
from econ_mechanistic.stage2a.fit_queue import ElasticReplicas, FitQueue, gpu_lease, replicas
from econ_mechanistic.stage2a.step7 import SerialFits, aligned, immutable_json, run_grid, site_pool, stable_seed
from econ_mechanistic.stage2a.targets import attach, rivals


FOUR_JOB_AUTHORITY = 'decisions/USER-2026-12-31-four-job-run.yaml'
FREEZE_RULES = 'decisions/USER-2027-01-01-job3-freeze-rules.yaml'


def user_rule(root, name, instruction):
    if not isinstance(name, str):
        raise Blocked(f'Recorded operator authority is required for {instruction}')
    path = safe_path(root, name)
    if path.parent != root/'decisions' or path.suffix != '.yaml':
        raise Blocked('Use a package decision YAML for Step 7 operator authority')
    record = parse_data(path.read_bytes())
    rule = record.get('instructions', {}).get(instruction, {})
    if (record.get('record_type'), record.get('checkpoint_approval'), rule.get('decision')) != (
            'user_instruction_amendment', False, 'approved'):
        raise Blocked(f'Missing recorded approval for {instruction}')
    return path, rule


def freeze_rule(root, files, instruction, *, allow_pending=False):
    """Read one frozen Chat A rule. A pending rule is returned only where its result stays unresolved."""
    path = safe_path(root, FREEZE_RULES)
    if files.get(FREEZE_RULES) != file_hash(path):
        raise Blocked('The Chat A rules must be part of the freeze')
    rule = parse_data(path.read_bytes())['instructions'].get(instruction, {})
    if allow_pending and rule.get('decision') == 'pending':
        return rule, False
    return user_rule(root, FREEZE_RULES, instruction)[1], True


def transfer_pools(root, config, spec, files, fits, gates, sites, rule):
    """Encode the frozen train and validation transfer pairs. The test file is never opened here."""
    from econ_interp.stage0.stimuli.transfer_pairs import check
    from econ_mechanistic.stage2a.transfer import VALIDATION, pool_name

    path = safe_path(root, config['transfer_pairs'])
    record = read_json(path)
    if files.get(config['transfer_pairs']) != file_hash(path) or record.get('model') != spec.name:
        raise Blocked('Transfer pairs differ from the freeze')
    if record['construction'] != {key: rule[key] for key in ('matching', 'counts')}:
        raise Blocked('Transfer pairs were built with a different recorded rule')
    formal, paths = {}, [path]
    for split in ('train', 'validation'):
        source = safe_path(root, record['files'][split]['path'])
        if not file_hash(source) == record['files'][split]['sha256'] == files.get(record['files'][split]['path']):
            raise Blocked('Transfer pair file differs from the freeze')
        formal[split] = check(read_json(source), split)
        paths.append(source)
    rows = [row for split in formal.values() for pool in split.values() for row in pool]
    encoded, _ = job2.encode_collected(root, config, spec, rows, allowed_splits={'train', 'validation'},
                                       exploratory=lambda _: False)
    ready = {row['id']: {**attach(item, row, fits, gates), 'primary': True}
             for item, row in zip(encoded, rows, strict=True)}
    if any(not aligned(row, site) for row in ready.values() for site in sites if site.role == 'a_span'):
        raise Blocked('Transfer pairs need equal option A spans')
    pools = {pool_name(pool): [ready[row['id']] for row in items] for pool, items in formal['train'].items()}
    pools[VALIDATION] = [ready[row['id']] for items in formal['validation'].values() for row in items]
    return pools, paths


def _scope(root, config, model, pre_freeze, ranks, depth):
    if pre_freeze:
        if (root/'prereg/frozen.json').exists():
            raise Blocked('Start Step 7 in the frozen route after HUMAN-2')
        authority, rule = user_rule(root, config.get('exploratory_authority'), 'K7_job3_step7_pre_freeze')
        scope = rule.get('models', {}).get(model)
        if (rule.get('steps'), rule.get('splits'), rule.get('analysis')) != (
                [7], ['train', 'validation'], 'exploratory') or not scope:
            raise Blocked('Exploratory Step 7 authority must name this model and the development splits')
        if (scope.get('K6') != 'approved' or not scope.get('ranks') or not set(scope['ranks']) <= set(ranks)
                or len(set(scope['ranks'])) != len(scope['ranks'])
                or scope.get('procedure') not in {'grid_only', 'full_c1_validation'}):
            raise Blocked('K6 needs a recorded fixed-rank exploratory grid')
        folder = root/'artifacts/job2'/model/early.NAME
        continuation_path, evidence = early.verify_continuation(root, folder, model)
        if scope.get('continuation_sha256') != file_hash(continuation_path):
            raise Blocked('Operator record does not bind the verified Job 2 continuation')
        sites = scope.get('sites', [])
        if not sites or any(s.get('role') not in {'a_span', 'a_final', 'b_final'} for s in sites):
            raise Blocked('Exploratory Step 7 needs approved study sites')
        if any(s['role'] == 'b_final' for s in sites) and scope.get('K10') != 'approved':
            raise Blocked('K10 requires a record for the exploratory B-final site')
        observed_sites = {
            (row['layer'], row['role']) for row in read_json(folder/'step04.json')['result']['candidates']
            if 'layer' in row and 'role' in row}
        # The explicit decision binds the continuation and may name a site in its separate O28 scan.
        detail_path = safe_path(folder, 'step04-exploratory-sites.json')
        if file_hash(detail_path) != evidence['files'].get(detail_path.name):
            raise Blocked('Missing bound exploratory localization scan')
        if any(s['role'] == 'a_final' and (s['layer'], s['role']) not in observed_sites for s in sites):
            raise Blocked('Exploratory last-token site has no localization evidence')
        files = read_json(safe_path(root, early.snapshot_path(model)))['files']
        return sites, scope['ranks'], files, scope, [authority, continuation_path], {
            'job2_verdicts': evidence['verdicts'], 'limitations': evidence['limitations'],
            'fit_recovery': evidence['fit_recovery'], 'causal_headline': evidence['causal_headline']}
    if config.get('exploratory_authority') or config.get('historical_policy'):
        raise Blocked('Frozen Step 7 requires frozen inputs')
    transition = decision(root, 'HUMAN-3', model)
    if transition.get('kind') != 'evidence_bound_policy_transition' or transition.get('evaluation', {}).get('branch') != 'sites_frozen':
        raise Blocked('Step 7 needs the model-specific evidence-bound site inventory (K2)')
    files = read_json(safe_path(root, 'prereg/frozen.json'))['files']
    bound = [name for name in transition['outputs'] if Path(name).name == 'frozen-sites.json']
    if len(bound) != 1:
        raise Blocked('HUMAN-3 must bind one frozen site inventory')
    site_path = safe_path(root, bound[0])
    site_record = read_json(site_path)
    if (site_record.get('model'), site_record.get('analysis')) != (model, 'primary'):
        raise Blocked('Frozen Step 7 refuses exploratory or other-model sites')
    sites = site_record['sites']
    if len(sites) != depth:
        raise Blocked('K2: the complete frozen Step 7 grid needs the prescribed number of sites')
    if any(s['role'] == 'answer_position' for s in sites) and site_record.get('answer_position_label_swap') != 'option':
        raise Blocked('Answer-position DAS requires bound option-versus-letter evidence')
    return sites, ranks, files, {}, [site_path, safe_path(root, f'decisions/HUMAN-3.{model}.json')], {
        'job2_verdicts': {name: read_json(safe_path(root, name))['decision'] for name in transition['gate_reports']},
        'limitations': site_record.get('limitations', {}),
        'fit_recovery': early.fit_recovery(root, model),
    }


def _fits(root, model, branch, *, risky_only, certainty_hash):
    directory = root/'artifacts/job1'/model/'train-fit'
    report, evidence = bound_gate(root, model, 'C2.utility_gate')
    scope_path = safe_path(root, directory.relative_to(root)/'fit-scope.json')
    if file_hash(scope_path) != evidence.get('fit_scope_sha256'):
        raise Blocked('Step 7 needs the fit scope bound by C2.utility_gate')
    scope = read_json(scope_path)
    if (scope['model'], scope['risky_only'], scope['certainty_sha256']) != (model, risky_only, certainty_hash):
        raise Blocked('C2 certainty and the deciding train fit scope differ')
    files = {'fits.parquet', 'descriptive-fits.parquet', 'selection.json', 'selected.fit.json'}
    verified = [safe_path(root, directory.relative_to(root)/name) for name in files]
    if any(file_hash(p) != scope['files'].get(p.name) for p in verified):
        raise Blocked('Step 7 target fit files changed after behavioral fitting')
    selected = read_json(directory/'selected.fit.json')
    selection = read_json(directory/'selection.json')
    deciding = {f['id']: f for f in read_parquet(directory/'fits.parquet')}
    chance = {f['id']: f for f in read_parquet(directory/'descriptive-fits.parquet')}
    if selected != deciding.get(selection['selected_id']) or file_hash(directory/'selected.fit.json') != evidence.get('selected_fit_sha256'):
        raise Blocked('Step 7 target fits disagree with the selected behavioral fit')
    mapped = {name: deciding[selection['best_by_family'][name]]
              for name in ('ev', 'max_payoff', 'min_payoff', 'probability_of_minimum')}
    mapped['chance_of_winning'] = chance['chance_of_winning-contextual']
    if branch == 'utility':
        if report.decision != 'PASS' or selected['spec']['family'] not in ('crra', 'rdu', 'cpt'):
            raise Blocked('Utility DAS requires the accepted utility family')
        mapped['utility'] = selected
    for target, fitted in mapped.items():
        if (set(fitted['fit_splits']) != {'pilot', 'train'}
                or (target != 'utility' and fitted['spec']['family'] != target)):
            raise Blocked(f'Invalid frozen choice mapping for {target}')
    return mapped, [scope_path, *verified]


def _span_pool(root, config, ordinary, assignments, file_bindings, model, pre_freeze):
    from econ_interp.stage0.stimuli.pairs import DIGIT_RULE, digit_pattern

    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    if not pre_freeze and 'whole_line_sites' in policy['analysis']['step7']:
        path, rule = user_rule(root, policy['analysis']['step7']['whole_line_sites']['authority'],
                               'K1_job3_whole_line_design')
        directory = f'artifacts/job1/{model}/pairs/whole-line'
        manifest = safe_path(root, f'{directory}/manifest.json')
        record = read_json(manifest)
        if ((record['model'], record['status']) != (model, 'CONSTRUCTED') or
                file_bindings.get(str(manifest.relative_to(root))) != file_hash(manifest) or
                record['inputs'].get(str(path.relative_to(root))) != file_hash(path)):
            raise Blocked('K1 requires the frozen whole-line pool manifest and authority')
        if record.get('digit_rule') != DIGIT_RULE:
            raise Blocked('Rebuild the whole-line pool: its digit match also fixed the chances')
        scope = {**rule, 'file': f'{directory}/pairs.parquet', 'sha256': record['sha256']}
        bindings = [path, manifest]
    else:
        path, rule = user_rule(root, config.get('span_authority'), 'K1_job3_whole_line')
        scope = rule.get('models', {}).get(model, {})
        bindings = [path]
    if scope.get('policy') == 'equal_length_subset':
        return ordinary, [path]
    if scope.get('policy') != 'dedicated_equal_length_pool':
        raise Blocked('K1 must name the whole-line training pool policy')
    pool = safe_path(root, scope['file'])
    name = str(pool.relative_to(root))
    sha = file_hash(pool)
    if sha != scope.get('sha256') or (not pre_freeze and file_bindings.get(name) != sha):
        raise Blocked('Whole-line pair pool differs from the recorded or frozen inventory')
    from econ_interp.stage0.stimuli.development_pairs import eligible
    rows = list(read_parquet(pool))
    if not rows or any(not eligible(p) or p['cell'] != 'das' or any(assignments.get(problem) != 'train' for problem in
                   (p['recipient']['problem_id'], p['donor_problem_id'])) for p in rows):
        raise Blocked('Whole-line pair inventory must contain train DAS pairs only')
    if len({r['id'] for r in rows}) != len(rows):
        raise Blocked('Duplicate whole-line DAS pair ID')
    if any(p['recipient']['option_a_token_length'] != p['donor_token_length'] for p in rows):
        raise Blocked('The dedicated K1 inventory must have equal rendered span lengths')
    if scope.get('match_digit_pattern') is True:
        if any(digit_pattern(p['recipient']['a']) != digit_pattern(p['donor_a']) for p in rows):
            raise Blocked('K1 requires the same option-A payoff digit pattern')
    return rows, [*bindings, pool]


def _runtime(config, receipt):
    from importlib.metadata import version
    import torch

    device = config['device']
    if (not device.startswith('cuda:') or not torch.cuda.is_available()
            or torch.cuda.get_device_capability(device) != (10, 3)
            or torch.__version__ != receipt['target']['torch'] or torch.version.cuda != receipt['target']['cuda']
            or version('transformers') != receipt['target']['transformers']
            or version('pyvene') != receipt['backend']['version']):
        raise Blocked('Step 7 runtime differs from the same-commit B300 acceptance')


def _development_data(root, config, spec, entry, gates, methods, sites, files, scope, pre_freeze, *, exclusions=None):
    model = spec.name
    original = safe_path(root, config['pairs'])
    path, view, inventory = verify_view(original, model, source_hash=files[config['pairs']])
    view_path = str(path.relative_to(root))
    if pre_freeze:
        if file_hash(path) != scope.get('development_view_sha256'):
            raise Blocked('Exploratory authority must pin the development pair view')
    elif file_hash(path) != files.get(view_path) or inventory['sha256'] != files.get(str(view.relative_to(root))):
        raise Blocked('Frozen Step 7 needs the development view included at HUMAN-2')
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    formal = load_view(view, inventory, assignments)
    cap = gates['stimuli']['das_train_pairs']
    train = [p for p in formal if p['cell'] == 'das']
    if len(train) != cap:
        raise Blocked('Single-token sites need the full declared train DAS pool')
    certainty, cert_evidence = bound_gate(root, model, 'C2.certainty')
    if certainty.decision != 'PASS' or type(cert_evidence.get('risky_only')) is not bool:
        raise Blocked('Unresolved validation certainty scope')
    selected = [p for p in formal if p['recipient']['split'] == 'validation' and
                (not cert_evidence['risky_only'] or p['recipient']['b_type'] == 'risky')]
    condition = gates['primary_analysis']
    sign = 1 if condition['position'] == 'first_listed' else -1
    def primary(p):
        r = p['recipient']
        return (r['template'], r['frame'], r['a_first_sign']) == (condition['template'], condition['frame'], sign)
    if set(p['cell'] for p in selected if primary(p)) != set(methods['validation_cells']):
        raise Blocked('K5 requires all declared cells in the primary validation condition')
    span, extras = train, []
    if any(site.role == 'a_span' for site in sites):
        try:
            span, extras = _span_pool(root, config, train, assignments, files, model, pre_freeze)
            if span is not train and len(span) != cap:
                raise Blocked('The dedicated whole-line pool needs the prescribed train pair count')
        except Blocked as exc:
            if exclusions is None:
                raise
            span, extras = train, []
            exclusions.update({site: str(exc) for site in sites if site.role == 'a_span'})
    fits, fit_paths = _fits(root, model, entry['target_branch'], risky_only=cert_evidence['risky_only'],
                            certainty_hash=certainty.inputs_sha256)
    if config.get('secondary_fits'):
        if pre_freeze or set(config['secondary_fits']) != {'utility_curve', 'ev_plus_chance'}:
            raise Blocked('Declare both frozen supplemental behavioral fits')
        for target, name in config['secondary_fits'].items():
            path = safe_path(root, name)
            value = read_json(path)
            if files.get(name) != file_hash(path) or set(value['fit_splits']) != {'pilot', 'train'}:
                raise Blocked(f'Secondary fit differs from the freeze: {target}')
            if target == 'utility_curve' and value.get('spec', {}).get('family') not in {'crra', 'rdu', 'cpt'}:
                raise Blocked('Utility-curve comparison needs a fitted utility family')
            if target == 'ev_plus_chance' and (value.get('family'), value.get('status')) != ('ev_plus_chance', 'FIT'):
                raise Blocked('EV + chance comparison needs the identified supplementary fit')
            fits[target] = value
            fit_paths.append(path)
    encoded, tokenizer = job2.encode_collected(root, config, spec, [*train, *selected, *(span if span is not train else [])],
                                                allowed_splits={'train', 'validation'}, exploratory=lambda _: True)
    train_count, validation_count = len(train), len(selected)
    train_encoded = [attach(e, p, fits, gates) for e, p in zip(encoded[:train_count], train, strict=True)]
    validation = [{**attach(e, p, fits, gates), 'primary': primary(p)} for e, p in
                  zip(encoded[train_count:train_count+validation_count], selected, strict=True)]
    span_encoded = train_encoded if span is train else [attach(e, p, fits, gates) for e, p in
                  zip(encoded[train_count+validation_count:], span, strict=True)]
    pools, counts = {}, {}
    for site in sites:
        if exclusions is not None and site in exclusions:
            continue
        try:
            pool, count = site_pool(span_encoded if site.role == 'a_span' else train_encoded, site)
            if site.role == 'a_span' and (1 - count['kept_share'] > methods['max_span_drop_fraction']
                                         or (span is not train and count['kept'] != cap)):
                raise Blocked(f'D40 requires a whole-line rebuild: {count}')
            if any(not aligned(pair, site) for pair in validation):
                raise Blocked(f'Unequal validation span at {site}')
        except Blocked as exc:
            if exclusions is None:
                raise
            exclusions[site] = str(exc)
            continue
        pools[site], counts[site] = pool, count
        if site.role == 'b_final':
            for pair in (*pools[site], *validation):
                if len({pair[k]['input_ids'][positions(pair[k], 'b_final')[0]] for k in ('recipient', 'donor')}) != 1:
                    raise Blocked('The b_final token must match across recipient and donor')
    return pools, counts, validation, fits, tokenizer, [path, view, *extras, *fit_paths]


@contextmanager
def _serial_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.step7.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise Blocked('A Step 7 coordinator already owns this output') from exc
        yield


def _runner(device, spec, assignments, output, identity, settings, batch_seed, fits, gates, execution, cache_identity):
    from econ_interp.shared.models.adapters import load_model
    model, _ = load_model(spec, device)

    def authorize(row):
        if row.get('split') not in {'train', 'validation'} or assignments.get(row.get('problem_id')) != row['split']:
            raise Blocked('Step 7 refuses non-development rows')

    kernel = LiveInterventions(model, spec.revision, authorize=authorize)
    return SerialFits(kernel, spec.d_model, output, identity, settings, batch_seed, fits, gates,
                      execution=execution, provenance=cache_identity, tokenizer_revision=spec.tokenizer_revision)


def _boundless_plan(root, spec, config, scope, bindings, originals, branch, pre_freeze):
    from econ_mechanistic.stage2a.step7_boundless import expanded_inventory
    folder = root/'artifacts/job2'/spec.name/early.NAME
    continuation, evidence = early.verify_continuation(root, folder, spec.name)
    detail = safe_path(folder, 'step04-exploratory-sites.json')
    if file_hash(detail) != evidence['files'].get(detail.name):
        raise Blocked('Boundless requires the bound O28 localization bands')
    authority = safe_path(root, early.CONTINUATION_AUTHORITY)
    bindings.extend([authority, continuation, detail])
    bands = read_json(detail)['handoff']['bands']
    grid, midpoint = expanded_inventory(bands, spec, originals, rivals(branch))
    option_layers = {s['layer'] for s in originals if s['role'] == 'answer_position'}
    if pre_freeze:
        approval = scope.get('boundless', {})
        if approval.get('decision') != 'approved':
            raise Blocked('K7 must explicitly authorize the pre-freeze Boundless scope')
        if approval.get('answer_option_layers'):
            answer = safe_path(root, approval['answer_evidence'])
            if file_hash(answer) != approval.get('answer_evidence_sha256'):
                raise Blocked('Changed exploratory answer-position interpretation evidence')
            bindings.append(answer)
            option_layers.update(approval['answer_option_layers'])
    eligible, excluded = {}, {}
    for item in grid:
        site = Site(**item['site'])
        if site.role == 'answer_position' and item['layer'] not in option_layers:
            excluded[site] = 'missing bound option-versus-letter evidence'
        elif site.role == 'a_span' and not config.get('span_authority'):
            excluded[site] = 'K1 whole-line pool approval missing'
        elif site.role == 'b_final' and scope.get('K10') != 'approved':
            excluded[site] = 'K10 B-final scope missing'
        else:
            eligible[site] = 'eligible'
    return grid, midpoint, eligible, excluded


def run(root, config, output, *, pre_freeze=False, boundless=False, devices=None, time_first_fit=False,
        gpu_pool=None, borrow_devices=()):
    root, output = Path(root).resolve(), Path(output).resolve()
    required = {'purpose', 'job2'}
    optional = {'exploratory_authority', 'span_authority', 'historical_policy', 'confirmation_manifest',
                'execution', 'boundless_window_seconds', 'followup_control_authority', 'secondary_fits',
                'transfer_pairs'}
    if config.get('purpose') != 'study' or not required <= set(config) <= required | optional:
        raise Blocked('Use the declared Step 7 study config')
    inherited = parse_data(safe_path(root, config['job2']).read_bytes())
    sub = {k: v for k, v in inherited.items() if k != 'probe'}
    model = sub['model']
    if not isinstance(model, str) or Path(model).name != model or model in {'.', '..'}:
        raise Blocked('Invalid Step 7 model identity')
    expected = root/'artifacts/job3'/model
    fixed_output = expected/early.NAME if pre_freeze else expected
    if output != (fixed_output/'exploratory-boundless' if boundless else fixed_output):
        raise Blocked('Use the model-specific frozen or exploratory Step 7 output root')
    from econ_mechanistic.shared.study_job3_reports import publish

    policy_path = safe_path(root, 'config/scientific-spec.yaml')
    gates_path = safe_path(root, 'config/gates.yaml')
    policy, gates = (parse_data(p.read_bytes()) for p in (policy_path, gates_path))
    if model not in policy['coverage']['models'] or sub.get('expansion_freeze'):
        raise Blocked('Step 7 admission covers the recorded Job 2 cohort')
    if (pre_freeze or boundless) and config.get('confirmation_manifest'):
        raise Blocked('Exploratory Step 7 cannot bind a confirmation manifest')
    with execution_scope('job3.step07', model):
        no_go(root)
        entry, spec, methods, receipt = job2.admission(root, sub, pre_freeze=pre_freeze, step=7,
                                                       historical_policy=config.get('historical_policy'))
        rivals(entry['target_branch'])
        depth = policy['analysis']['step7'].get('whole_line_sites', {}).get('count', gates['das']['n_sites'])
        sites_raw, ranks, files, scope, bindings, context = _scope(
            root, config, model, pre_freeze, gates['das']['ranks'], depth)
        if time_first_fit and (not pre_freeze or boundless or scope.get('procedure') != 'grid_only'
                               or len(sites_raw) != 1 or sites_raw[0]['role'] != 'b_final'
                               or len(devices or []) > 1):
            raise Blocked('Time the first registered fit of a single-site exploratory B-final grid')
        if not pre_freeze and 'whole_line_sites' in policy['analysis']['step7']:
            layers = sorted(s['layer'] for s in sites_raw)
            if any(s['role'] != 'a_span' for s in sites_raw) or layers != list(range(layers[0], layers[0]+depth)):
                raise Blocked('K2 requires seven consecutive frozen whole-line layers')
        followup_controls = ()
        if config.get('followup_control_authority'):
            if pre_freeze or boundless:
                raise Blocked('Follow-up controls belong to frozen fixed-rank Step 7')
            authority, rule = user_rule(root, config['followup_control_authority'], 'job3_followup_controls')
            followup_controls = tuple(rule.get('models', {}).get(model, ()))
            if (not followup_controls or len(set(followup_controls)) != len(followup_controls)
                    or not set(followup_controls) <= {'max_payoff', 'chance_of_winning'}
                    or files.get(str(authority.relative_to(root))) != file_hash(authority)):
                raise Blocked('Declare and freeze the approved model-specific supplemental fit scope')
            bindings.append(authority)
        sites = [Site(f'{spec.layer_module_path}.{s["layer"]}', s['role']) for s in sites_raw]
        if (len(set(sites)) != len(sites) or any(type(s['layer']) is not int or not 0 <= s['layer'] < spec.n_layers
               or s['role'] not in {'a_span', 'a_final', 'b_final', 'answer_position'} for s in sites_raw)
                or (not pre_freeze and any(s.role == 'b_final' for s in sites))):
            raise Blocked('Invalid Step 7 site inventory')
        devices = devices or [sub['device']]
        slots = [*devices, *borrow_devices]
        if len(set(slots)) != len(slots) or (borrow_devices and not gpu_pool):
            raise Blocked('Select distinct GPU devices for Step 7 workers')
        for device in slots:
            _runtime({**sub, 'device': device}, receipt)
        if boundless:
            if not policy['analysis']['step7'].get('boundless'):
                raise Blocked('K3 requires recorded Boundless settings')
            inventory, midpoint, eligible, excluded = _boundless_plan(
                root, spec, config, scope, bindings, sites_raw, entry['target_branch'], pre_freeze)
            sites = list(eligible)
        methods = {**methods, **policy['analysis']['step7']}
        if config.get('secondary_fits') and (pre_freeze or boundless
                or FOUR_JOB_AUTHORITY not in files):
            raise Blocked('Supplemental values require the registered frozen fixed-rank route')
        if bool(config.get('secondary_fits')) != bool(config.get('transfer_pairs')):
            raise Blocked('The Step 7 secondary suite runs the three fitted values and the transfer test together')
        pools, counts, validation, fits, tokenizer, inputs = _development_data(
            root, sub | {key: config.get(key) for key in ('span_authority', 'secondary_fits')},
            spec, entry, gates, methods, sites,
            files, scope, pre_freeze, exclusions=excluded if boundless else None)
        if boundless:
            eligible = {site: reason for site, reason in eligible.items() if site not in excluded}
            sites = list(eligible)
            if not sites:
                with _serial_lock(output):
                    immutable_json(output/'exploratory-boundless-blocked.json', {
                        'analysis': 'exploratory', 'model': model, 'decision': 'BLOCKED_NO_ELIGIBLE_BOUNDLESS_SITE',
                        'sites': [{'site': vars(site), 'reason': why} for site, why in excluded.items()],
                        'inventory': inventory,
                    })
                return {'decision': 'BLOCKED_NO_ELIGIBLE_BOUNDLESS_SITE'}
        multiplicity = transfer_rule = None
        named = {}
        if config.get('secondary_fits'):
            multiplicity, _ = freeze_rule(root, files, 'job3_secondary_multiplicity')
            bindings.append(safe_path(root, FREEZE_RULES))
            transfer_rule, transfer_approved = freeze_rule(root, files, 'job3_transfer_pass', allow_pending=True)
            named, paths = transfer_pools(root, {**sub, 'transfer_pairs': config['transfer_pairs']}, spec, files,
                                          fits, gates, sites, transfer_rule)
            inputs.extend(paths)
        by_site = {f'{site.module}/{site.role}': counts[site] for site in sites}
        print(f'{model} Step 7 site pool audit: {by_site}', flush=True)
        freeze = safe_path(root, early.snapshot_path(model) if pre_freeze else 'prereg/frozen.json')
        receipt_path = safe_path(root, sub['target_receipt'])
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        from econ_mechanistic.shared.job3_acceptance import resolve
        requested = config.get('execution', {'method': 'serial', 'microbatch': 4})
        family = 'boundless' if boundless else 'fixed'
        own_choice = not pre_freeze and not boundless and FOUR_JOB_AUTHORITY in files
        if own_choice:
            authority, rule = user_rule(root, FOUR_JOB_AUTHORITY, 'R1_batched_training')
            _, ceiling = user_rule(root, FOUR_JOB_AUTHORITY, 'R7_own_choice')
            if (files[FOUR_JOB_AUTHORITY] != file_hash(authority)
                    or (rule['optimizer_batch_size'], rule['scoring_batch_size']) != (32, 1)
                    or policy['analysis']['das']['batch_size'] != 32 or ceiling['device'] != 'B300'
                    or (ceiling['rank'], ceiling['site_grid'], ceiling['extra_seeds'], ceiling['shuffled_fits'])
                    != (1, depth, 2, gates['das']['permuted_fits'])):
                raise Blocked('Frozen Step 7 batching or own-choice authority differs from the scheduler')
            bindings.append(authority)
            requested = config.get('execution', {'method': 'cached_batched', 'microbatch': 32})
        execution, execution_path, accepted = resolve(root, spec, {site.role for site in sites},
                                                       requested, policy['analysis'], pad, receipt_path, family=family,
                                                       approved_batching=own_choice)
        split_path = safe_path(root, sub['split_manifest'])
        bindings += [freeze, receipt_path, execution_path, split_path, policy_path, gates_path,
                     safe_path(root, config['job2']), *inputs]
        if config.get('historical_policy'):
            bindings.append(safe_path(root, config['historical_policy']))
        identity = {'schema_version': 1, 'step': 7, 'analysis': 'exploratory' if pre_freeze or boundless else 'primary',
                    'model': model, 'model_revision': spec.revision, 'source_sha256': source_hash(),
                    'git_commit': git_revision(root), 'config': {k: v for k, v in config.items() if k != 'confirmation_manifest'},
                    'inputs': {str(p.relative_to(root)): file_hash(p) for p in bindings},
                    'target_branch': entry['target_branch'], 'causal_headline': entry.get('causal_headline'),
                    'execution': execution, 'method_family': family, 'site_pool_audit': by_site, **context}
        full_sites = [s for s in sites if s.role != 'b_final']
        diagnostic = [s for s in sites if s.role == 'b_final']
        name = 'exploratory-step07.json' if pre_freeze else 'step07.json'
        with _serial_lock(output), (gpu_lease(gpu_pool, devices[0]) or nullcontext(False)
                                    if gpu_pool else nullcontext(True)) as acquired:
            if acquired is False:
                raise Blocked(f'{devices[0]} already belongs to another run in this GPU pool')
            payload = {'run_id': digest(identity), 'configuration': {'common': {'gates': gates}, 'step7': identity}}
            snapshot = {'payload': payload, 'snapshot_sha256': digest(payload)}
            immutable_json(output/'run-config.json', snapshot)
            if boundless or not (output/name).exists():
                assignments = read_json(split_path)['assignments']
                settings = policy['analysis']['das']
                if boundless:
                    settings = {**settings, 'boundless': policy['analysis']['step7']['boundless']}
                seed = sub['seed']
                seeds = policy['seeds']['das']
                cache_identity = {key: identity[key] for key in ('model', 'model_revision', 'source_sha256', 'git_commit')}
                cache_identity['development_view_sha256'] = file_hash(inputs[0])
                arguments = (spec, assignments, output, digest(identity), settings, seed, fits, gates, execution, cache_identity)
                runner = _runner(devices[0], *arguments)
                secondary = config.get('secondary_fits')
                if own_choice:
                    from econ_mechanistic.stage2a import own_choice as ceiling

                    control_seeds = [stable_seed(seed, 'permuted', i) for i in range(gates['das']['permuted_fits'])]
                    ceiling.run(runner, full_sites, pools, validation, seeds, control_seeds, plan_only=True)
                    pools, validation = ceiling.attach_targets(runner, {**pools, **named}, validation)
                if secondary:
                    from econ_mechanistic.stage2a import secondary_values

                    random_rank1 = [stable_seed(seed, 'secondary-random', i)
                                    for i in range(gates['das']['random_subspaces_per_rank'])]
                    secondary_values.run(runner, full_sites, pools, validation, seeds, control_seeds,
                                         random_rank1, result=None, plan_only=True)
                workers = (ElasticReplicas(gpu_pool, devices[1:], borrow_devices, _runner, arguments, pools, validation)
                           if gpu_pool else replicas(devices[1:], _runner, arguments, pools, validation))
                with workers as executor:
                    runner.queue = FitQueue(output/('exploratory-fit-queue' if identity['analysis'] == 'exploratory'
                                                   else 'fit-queue'), executor if not gpu_pool else None,
                                            executor_slots=0 if gpu_pool else len(devices)-1,
                                            elastic=executor if gpu_pool else None)
                    if boundless:
                        from econ_mechanistic.stage2a.step7_boundless import run as compare
                        import math

                        timings = {}
                        for site, pairs in pools.items():
                            measured = accepted['roles'][site.role][execution['method']]
                            train_batches = math.ceil(len(pairs)/settings['batch_size'])*settings['epochs']
                            nfit = gates['das']['permuted_fits']+1
                            scoring_multiplier = len(validation)/measured['scoring_pairs']
                            control_scoring = measured['scoring']['seconds']*nfit*scoring_multiplier
                            random_scoring = (measured['random_scoring']['seconds']
                                              * gates['das']['random_subspaces_per_rank'] * scoring_multiplier)
                            fit_seconds = measured['timing']['seconds']*train_batches/measured['optimizer_updates']
                            timing = {'fit_seconds': fit_seconds,
                                      'control_seconds': fit_seconds*(nfit-1)
                                      + control_scoring + random_scoring,
                                      'cold_capture_seconds': measured['cold_capture_seconds']
                                      * (len(pairs)+len(validation))/measured['scoring_pairs']}
                            timings[site.role] = timing
                        result = compare(runner, inventory, pools, validation, seed=seeds[0], timing=timings,
                                         window=config.get('boundless_window_seconds', 0), fixed_output=fixed_output,
                                         eligible=eligible, excluded=excluded, midpoint=midpoint)
                    else:
                        control_seeds = [stable_seed(seed, 'permuted', i) for i in range(gates['das']['permuted_fits'])]
                        random_seeds = {r: [stable_seed(seed, 'random', r, i)
                                           for i in range(gates['das']['random_subspaces_per_rank'])] for r in ranks}
                        result = run_grid(runner, entry['target_branch'], full_sites, diagnostic,
                                          {site: pools[site] for site in sites}, validation,
                                          seeds, ranks, control_seeds=control_seeds, random_seeds=random_seeds,
                                          exploratory=pre_freeze, grid_only=scope.get('procedure') == 'grid_only',
                                          followup_controls=followup_controls, time_first_fit=time_first_fit,
                                          report_exploratory_chance=not secondary)
                        if secondary:
                            evidence = secondary_values.run(
                                runner, full_sites, pools, validation, seeds, control_seeds, random_rank1,
                                result=result)
                        if own_choice:
                            primary_site = (result['selection']['site'] if result['decision'] == 'PASS' else None)
                            ceiling_report = ceiling.run(runner, full_sites, pools, validation, seeds, control_seeds,
                                                         primary_site=primary_site)
                        if secondary:
                            if transfer_rule:
                                from econ_mechanistic.stage2a import transfer

                                evidence['transfer'] = transfer.run(
                                    runner, Site(**(primary_site or ceiling_report['fit']['job']['site'])), pools,
                                    seeds[0], control_seeds, random_rank1, transfer_rule, approved=transfer_approved)
                            immutable_json(output/'step07-secondary-validation.json', {
                                **secondary_values.adjust(evidence, multiplicity), 'run_sha256': runner.identity})
                if any(file_hash(safe_path(root, name)) != sha for name, sha in identity['inputs'].items()):
                    raise Blocked('Step 7 inputs changed during execution')
                if boundless:
                    return result
                if time_first_fit:
                    return result
                immutable_json(output/name, result)
            if time_first_fit:
                raise Blocked('The full exploratory Step 7 report is already written')
            return publish(root, output, output/name, identity, gates, split_path=split_path,
                           primary_model=policy['coverage']['main_primary_candidate'],
                           confirmation_manifest=config.get('confirmation_manifest'),
                           snapshot_sha256=snapshot['snapshot_sha256'])

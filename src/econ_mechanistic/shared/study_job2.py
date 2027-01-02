"""Admission and Stage 1 execution for sealed, model-specific Job 1 handoffs."""
from pathlib import Path

from econ_interp.shared.config import ModelConfig, StimuliConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, decision, execution_scope, frozen, no_go
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, read_parquet, source_hash, write_json
from econ_interp.shared.models.adapters import load_model, load_tokenizer
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.label_swap import verify_supplement
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.stage1 import screen


def expansion_handoff(root, name, model):
    if name != f'prereg/expansion/{model}.json' or not model.startswith('exploratory-'):
        raise Blocked('Use the model-specific expansion freeze')
    value = read_json(safe_path(root, name))
    if (value.get('status'), value.get('analysis'), value.get('model')) != ('EXPANSION_FROZEN', 'exploratory', model):
        raise Blocked('Wrong expansion freeze scope')
    required = {'config/gates.yaml', 'config/scientific-spec.yaml', 'decisions/USER-2026-12-24-model-roster.yaml'}
    if not required <= set(value['files']):
        raise Blocked('Incomplete expansion policy bindings')
    for path, expect in value['files'].items():
        if file_hash(safe_path(root, path)) != expect:
            raise Blocked(f'Changed expansion freeze input: {path}')
    return value


def admission(root, config, *, pre_freeze=False, step=None, historical_policy=None):
    required = {'purpose', 'model_config', 'model', 'device', 'target_receipt', 'pairs', 'clusters', 'split_manifest',
                'stimuli', 'swapped_stimuli', 'score_directories', 'seed', 'expansion_freeze'}
    if not required <= set(config) <= required | {'probe', 'step4_reuse'} or config['purpose'] != 'study':
        raise ValueError('Declare the exact study run inputs, runtime, and freeze scope')
    root, model = Path(root).resolve(), config['model']
    if pre_freeze:
        from econ_mechanistic.shared.pre_freeze import handoff
        closure = handoff(root, config, create=step == 4, historical_policy=historical_policy)
        entry = closure['eligibility']
    else:
        decision(root, 'HUMAN-2')
        if not frozen(root):
            raise Blocked('Job 2 needs the frozen core cohort')
        core = read_json(root/'prereg/frozen.json')
        eligibility = core['selections']['eligibility']
        if eligibility['decision'] != 'CONTINUE':
            raise Blocked('The frozen cohort has no eligible continuation')
        if config['expansion_freeze']:
            closure = expansion_handoff(root, config['expansion_freeze'], model)
            entry = closure['eligibility']
        else:
            closure = core
            entry = eligibility['models'].get(model, {})
    if entry.get('status') != 'ELIGIBLE':
        raise Blocked(f'Model is ineligible for Job 2: {model}')
    files = closure['files']
    expected = [config[k] for k in ('model_config', 'pairs', 'clusters', 'split_manifest')]
    if len(config['score_directories']) != 2:
        raise Blocked('Provide both label-assignment collection receipts')
    expected.extend(f'{d}/complete.json' for d in config['score_directories'])
    expected.extend(f'{config[k]}/design_manifest.json' for k in ('stimuli', 'swapped_stimuli'))
    if not set(expected) <= files.keys():
        raise Blocked('Job 2 inputs lack matching freeze hashes')
    policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
    methods = policy['analysis']['job2']
    pending = set(methods['pending_study_rules'])-{'probe_profiles_and_number_geometry'}
    if pending:
        raise Blocked('Job 2 screen rules still open: '+', '.join(sorted(pending)))
    if (methods.get('threshold_comparison') not in {'point_estimate_with_cluster_ci', 'cluster_ci'}
            or methods.get('label_swap_site_check') not in {'paired_check_preserved_for_das', 'paired_descriptive_report'}
            or type(methods.get('max_span_drop_fraction')) not in {float, int}
            or not 0 <= methods['max_span_drop_fraction'] <= 1):
        raise Blocked('Job 2 requires implemented, frozen screen rules')
    spec = load(safe_path(root, config['model_config']), ModelConfig)
    if spec.name != model:
        raise Blocked('Model configuration mismatch')
    receipt = read_json(safe_path(root, config['target_receipt']))
    check_receipt(root, receipt, spec)
    return entry, spec, methods, receipt


def check_receipt(root, receipt, spec):
    """A passing B300 receipt for this architecture, commit, source and recorded tolerances."""
    from econ_mechanistic.shared.target_acceptance import parity_tiers, tolerances

    target = receipt.get('target', {})
    if receipt.get('tolerances') != tolerances(root) or receipt.get('informative') is not True:
        raise Blocked('B300 acceptance used other tolerances or an uninformative reference check')
    if (receipt.get('decision') != 'PASS' or receipt.get('fixture_prompts') is not True or not receipt.get('git_commit')
            or receipt.get('architecture') != spec.architecture or receipt.get('source_sha256') != source_hash()
            or receipt.get('git_commit') != git_revision(root) or target.get('capability') != [10, 3]
            or target.get('dtype') != 'bfloat16' or target.get('attention') != 'eager'):
        raise Blocked('Missing or stale B300 architecture and backend acceptance')
    tiers = parity_tiers(root, receipt)
    if receipt.get('reporting_tiers') != tiers or not all(q['passes'][0] for q in tiers['quantities'].values()):
        raise Blocked('B300 acceptance requires each parity quantity to pass tier 1')
    return receipt


def _selected_collected(root, directories, ids, spec):
    result = {}
    for directory in directories:
        completion = read_json(safe_path(root, f'{directory}/complete.json'))
        if (completion.get('status') != 'PASS' or completion.get('model', {}).get('name') != spec.name
                or completion['model'].get('revision') != spec.revision
                or completion['model'].get('tokenizer_revision') != spec.tokenizer_revision):
            raise Blocked('Collection receipt is incomplete or uses a different model/tokenizer')
        for name, expected in completion['results_sha256'].items():
            path = safe_path(root, f'{directory}/{name}')
            if file_hash(path) != expected:
                raise Blocked('Collection score hash differs from its completion receipt')
            for row in read_parquet(path):
                if row['split'] not in {'train', 'validation'}:
                    raise Blocked('Job 2 collection input contains a disallowed split')
                if ids is None or row['id'] in ids:
                    if row['id'] in result:
                        raise Blocked('Duplicate Job 1 encoding across label assignments')
                    result[row['id']] = row
    if ids is not None and set(result) != ids:
        raise Blocked('Job 1 collection is missing encoded recipients')
    return result


def _pairs(root, config, spec, entry, methods, *, include_fixed_chance=False, bound_files=None):
    if entry['target_branch'] == 'ev' and methods.get('ev_branch') != 'cell_1_orient_by_ev_change':
        raise Blocked('EV branch needs its own frozen pair and sign rule')
    certainty = read_json(safe_path(root, f"reports/{spec.name}./C2.certainty.evidence.json"))
    certainty_gate = read_json(safe_path(root, f'reports/gates/{spec.name}.C2.certainty.json'))
    if certainty_gate['inputs_sha256'] != digest(certainty) or certainty_gate['decision'] != 'PASS':
        raise Blocked('Unbound certainty branch')
    cells = set(methods['screen_cells'])
    pairs = [p for p in read_parquet(safe_path(root, config['pairs'])) if p['recipient']['split'] == 'train'
             and p['cell'] in cells]
    if not pairs:
        raise Blocked('No eligible optimization-free train pairs')
    if include_fixed_chance and not config['expansion_freeze'] and 'exploratory_fixed_chance' in methods:
        from econ_interp.stage0.stimuli.fixed_chance import manifest_path, read_pairs

        name = manifest_path(f'artifacts/job1/{spec.name}/pair-inputs/inputs.json')
        pairs.extend(read_pairs(root, spec.name, name, step=4, split='train', bound_files=bound_files))
    if certainty['risky_only'] and any(p['recipient']['b_type'] != 'risky' for p in pairs):
        raise Blocked('The constructed train cells must already follow the frozen certainty scope')
    ranking_cells = methods['site_selection_cells'][entry['target_branch']]
    result, tokenizer = encode_collected(root, config, spec, pairs, allowed_splits={'train'},
                                         exploratory=lambda p: p['cell'] in ranking_cells)
    for pair, row in zip(pairs, result, strict=True):
        if entry['target_branch'] == 'ev' and pair['cell'] in ranking_cells:
            from econ_interp.shared.lotteries import Lottery
            from econ_interp.stage0.behavior.choice_models import value
            row['predicted_change'] = value(Lottery.from_dict(pair['donor_a']), 'ev', {})-value(
                Lottery.from_dict(pair['recipient']['a']), 'ev', {})
    return result, tokenizer


def encode_collected(root, config, spec, pairs, *, allowed_splits, exploratory):
    """Replay the recipient encoding and verify it against the collected readout."""
    verify_supplement(root/config['stimuli'], root/config['swapped_stimuli'])
    prompts = {}
    for directory in (config['stimuli'], config['swapped_stimuli']):
        manifest = read_json(safe_path(root, f'{directory}/design_manifest.json'))
        for name in manifest['prompt_files']:
            prompts.update({p['id']: p for p in read_json(safe_path(root, f'{directory}/{name}'))})
    templates = {t.id: t for t in load(root/'config/stimuli.yaml', StimuliConfig).templates}
    assignments = read_json(safe_path(root, config['split_manifest']))['assignments']
    clusters = read_json(safe_path(root, config['clusters']))
    # D72: repaired validation menus exist for pairs only and never had a Job 1 answer to compare with.
    unscored = {p['recipient']['id'] for p in pairs if p['recipient']['split'] == 'validation'
                and prompts[p['recipient']['formal_prompt_id']].get('pair_only') is True}
    saved = _selected_collected(root, config['score_directories'], {p['recipient']['id'] for p in pairs}-unscored, spec)
    tokenizer = load_tokenizer(spec)
    result = []
    for pair in pairs:
        row = encode_pair(pair, prompts, templates, tokenizer, spec, revision=spec.revision,
                          assignments=assignments, clusters=clusters, allowed_splits=allowed_splits,
                          exploratory_sites=exploratory(pair))
        if row['recipient']['id'] in unscored:
            result.append(row)
            continue
        original = saved[row['recipient']['id']]
        roles = original['prompt']['label_roles']
        previous = original['encoding']
        if (original['split'] != row['recipient']['split'] or previous['input_ids'] != row['recipient']['input_ids']
                or previous['answer_position'] != row['recipient']['answer_position']
                or previous['sites'] != row['recipient']['sites']
                or [previous['label_ids'][roles.index(role)] for role in ('a', 'b')] != row['recipient']['label_ids']):
            raise Blocked('Job 2 readout differs from the collected encoding')
        result.append(row)
    return result, tokenizer


def _publish(path, value):
    if path.exists() and read_json(path) != value:
        raise Blocked(f'Sealed Job 2 output changed: {path.name}')
    if not path.exists():
        write_json(path, value)


def run(root, config, output, *, step, pre_freeze=False):
    from importlib.metadata import version
    import torch

    from econ_mechanistic.shared import pre_freeze as early
    from econ_mechanistic.shared.study_job2_reports import publish

    root, output = Path(root).resolve(), Path(output).resolve()
    if not output.is_relative_to(root/'artifacts/job2'/config['model']):
        raise Blocked('Study outputs require an isolated model directory under artifacts/job2')
    if (output == root/'artifacts/job2'/config['model']/early.NAME) != pre_freeze:
        raise Blocked(f'Pre-freeze runs, and only those, write to artifacts/job2/<model>/{early.NAME}')
    with execution_scope(f'job2.step{step:02d}', config['model']):
        no_go(root)
        entry, spec, methods, receipt = admission(root, config, pre_freeze=pre_freeze, step=step)
        if (not config['device'].startswith('cuda:') or not torch.cuda.is_available()
                or torch.cuda.get_device_capability(config['device']) != (10, 3)
                or torch.__version__ != receipt['target']['torch'] or torch.version.cuda != receipt['target']['cuda']
                or version('transformers') != receipt['target']['transformers']
                or version('pyvene') != receipt['backend']['version']):
            raise Blocked('Job 2 runtime does not match its B300 acceptance')
        identity = {'config': config, 'source_sha256': source_hash(), 'target_sha256': digest(receipt),
                    'core_freeze_sha256': None if pre_freeze else file_hash(root/'prereg/frozen.json'),
                    'expansion_freeze_sha256': file_hash(root/config['expansion_freeze']) if config['expansion_freeze'] else None}
        scope, bound_files = {}, None
        if pre_freeze:
            snapshot = root/early.snapshot_path(spec.name)
            identity['pre_freeze_sha256'] = file_hash(snapshot)
            recorded = read_json(snapshot)
            bound_files = recorded['files']
            scope = {'analysis': 'exploratory', 'before_freeze': True, 'fit_recovery': recorded['fit_recovery']['decision']}
            if recorded.get('continuation'):
                scope['continuation_authority'] = recorded['continuation']
        _publish(output/'run-config.json', identity)
        if pre_freeze and step == 4 and not scope.get('continuation_authority'):
            early.seal_probe(root, spec.name, step=4)
        gates = parse_data(safe_path(root, 'config/gates.yaml').read_bytes())
        span_rule = None
        if not pre_freeze and not config['expansion_freeze']:
            policy = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())
            span_rule = policy['analysis'].get('step7', {}).get('whole_line_sites')
            if span_rule:
                from econ_mechanistic.shared.study_job3 import user_rule

                authority, rule = user_rule(root, span_rule['authority'], 'K2_job3_whole_line_sites')
                freeze = read_json(root/'prereg/frozen.json')['files']
                if (freeze.get(span_rule['authority']) != file_hash(authority)
                        or (rule['count'], rule['role'], rule['selection']) != (
                            span_rule['count'], 'a_span', 'deepest_consecutive_eligible_layers')
                        or span_rule['minimum_ref'] != 'bottleneck.full_site_floor.pass_min'):
                    raise Blocked('K2 seven-site rule must match the frozen user amendment')
        if step == 6:
            from econ_mechanistic.stage1.study_probe import run as probe
            settings = parse_data(safe_path(root, 'config/scientific-spec.yaml').read_bytes())['analysis']['probes']
            result = {**probe(root, output, config, spec, methods, gates, settings, pre_freeze=pre_freeze), **scope}
            if scope.get('continuation_authority'):
                path, binding = early.verify_continuation(root, output, spec.name)
                result.update(continuation_sha256=file_hash(path), verdicts=binding['verdicts'],
                              limitations=binding['limitations'])
            _publish(output/'step06.json', result)
            return result
        existing = output/f'step{step:02d}.json'
        if existing.is_file() and (scope.get('continuation_authority') or not pre_freeze):
            value = read_json(existing)
            if (value.get('identity_sha256'), value.get('model'), value.get('step')) != (digest(identity), spec.name, step):
                raise Blocked('Existing Job 2 checkpoint belongs to a different run')
            if step == 5 and value.get('localization_sha256') != file_hash(safe_path(output, 'step04.json')):
                raise Blocked('Routing checkpoint binds a different Step 4')
            if not pre_freeze:
                return publish(root, output, config, value, gates)
            return publish(root, output, config, value, gates, pre_freeze=True)
        if step == 4 and span_rule and config.get('step4_reuse'):
            from econ_mechanistic.stage1.localization_reuse import reuse

            result = reuse(root, config, entry, span_rule, gates, methods)
            if result is not None:
                value = {'step': 4, 'model': spec.name, 'identity_sha256': digest(identity), 'result': result}
                if 'causal_headline' in entry:
                    value['causal_headline'] = entry['causal_headline']
                _publish(existing, value)
                return publish(root, output, config, value, gates)
            print('R3 evidence did not match the frozen inputs. Running Step 4.', flush=True)
        localized = read_json(safe_path(root, str((output/'step04.json').relative_to(root)))) if step == 5 else None
        if localized and (localized.get('model') != spec.name or localized.get('identity_sha256') != digest(identity)):
            raise Blocked('Localization run identity changed')
        context = {'layers': [f'{spec.layer_module_path}.{i}' for i in range(spec.n_layers)],
                   'repetitions': gates['bootstrap']['gate_B'], 'seed': config['seed'],
                   'npe_min': gates['localization']['npe_min'], 'basis': methods['threshold_comparison']}
        continuation = scope.get('continuation_authority')
        if step == 5 and localized['result']['decision'] != 'PASS' and not continuation:
            result = {'decision': 'UNRESOLVED', 'sites': [], 'knockouts': []}
        else:
            fixed_chance_supply = recorded.get('fixed_chance') if continuation else None
            counts = fixed_chance_supply['train'] if fixed_chance_supply else None
            use_fixed_chance = step == 4 and (counts is None or counts['count'] == counts['required'])
            pairs, tokenizer = _pairs(root, config, spec, entry, methods, include_fixed_chance=use_fixed_chance,
                                      bound_files=bound_files)
            model, _ = load_model(spec, config['device'], tokenizer=tokenizer)

            def train_only(row):
                if row['split'] != 'train':
                    raise Blocked('Job 2 site selection is train-only')

            kernel = LiveInterventions(model, spec.revision, authorize=train_only)
            if step == 4:
                if continuation:
                    print('O28 exploratory bands', continuation['thresholds'], screen.BAND_RULE, flush=True)
                last = len(context['layers'])-1
                layer_ids = {'first': 0, 'middle': last//2, 'last': last}
                result = screen.localize(
                    kernel, pairs, primary=gates['primary_analysis'], ranking_cells=methods['site_selection_cells'][entry['target_branch']],
                    screen_cells=methods['screen_cells'], exploratory_roles=methods['exploratory_sites'],
                    zero_layers={layer_ids[key] for key in methods['zero_control_layers']},
                    zero_atol=receipt['tolerances']['gap_atol'],
                    handoff_thresholds=continuation['thresholds'] if continuation else (), **context)
                exploratory = result.pop('exploratory_sites')
                _publish(output/'step04-exploratory-sites.json', {'analysis': 'exploratory', 'model': spec.name,
                                                                 **exploratory})
                result['exploratory_sites_sha256'] = file_hash(output/'step04-exploratory-sites.json')
                from econ_interp.stage0.stimuli.fixed_chance import NAME

                fixed_chance = [pair for pair in pairs if pair['cell'] == NAME]
                if fixed_chance:
                    contrast = screen.fixed_chance_effects(
                        kernel, fixed_chance, result, layers=context['layers'],
                        repetitions=gates['bootstrap']['descriptive_B'], seed=config['seed'])
                    path = output/'step04-exploratory-fixed-chance.json'
                    _publish(path, {'model': spec.name, **contrast})
                    result['fixed_chance_sha256'] = file_hash(path)
                span_checks = {}
                for cell, dropped in result['span_drops_by_cell'].items():
                    assigned = sum(p['cell'] == int(cell) and p['frame'] == gates['primary_analysis']['frame']
                                   and p['template'] == gates['primary_analysis']['template'] for p in pairs)
                    fraction = dropped/assigned if assigned else None
                    limit = methods['max_span_drop_fraction']
                    span_checks[cell] = {'dropped': dropped, 'assigned': assigned, 'fraction': fraction,
                                         'limit': limit, 'decision': 'UNRESOLVED' if fraction is None else
                                         'PASS' if fraction <= limit else 'FAIL'}
                    if span_checks[cell]['decision'] == 'FAIL':
                        result.update(decision='UNRESOLVED', branch_taken='span_drop_limit_exceeded', candidates=[])
                if span_rule and result['branch_taken'] not in {'span_drop_limit_exceeded', 'pre_option_zero_control_failed'}:
                    minimum = gates['bottleneck']['full_site_floor']['pass_min']
                    sites = screen.deepest_span_block(result['sites'], order=result['order'],
                                                      count=span_rule['count'], minimum=minimum)
                    result.update(candidates=sites, decision='PASS' if sites else 'UNRESOLVED',
                                  branch_taken='K2_whole_line_sites' if sites else 'K2_insufficient_whole_line_sites',
                                  site_selection={'count': span_rule['count'], 'lower_ci95_min': minimum})
                if continuation:
                    controls = exploratory['zero_effect_controls']
                    result['scientific_checks'] = {'D40': span_checks, 'D69_fixed_chance': {
                        'decision': 'MEASURED' if fixed_chance else 'UNRESOLVED', 'supply': fixed_chance_supply},
                        'pre_option_zero_control': {
                        'decision': 'PASS' if controls and all(row['pass'] for row in controls) else 'UNRESOLVED',
                        'errors': controls}}
            else:
                routing = {'attention_path': spec.attn_module_path, 'cost_max': gates['routing']['knockout_cost_max'],
                           'count': span_rule['count'] if span_rule else gates['das']['n_sites'], **context}
                result = (screen.route(kernel, pairs, localized['result'], report_cells=methods['screen_cells'],
                                       exact_span_block=bool(span_rule), **routing)
                          if localized['result']['decision'] == 'PASS'
                          else {'decision': 'UNRESOLVED', 'sites': [], 'knockouts': [],
                                'branch_taken': 'localization_prerequisite_unresolved'})
                if span_rule:
                    result['branch_taken'] = ('K2_whole_line_routing_resolved' if result['sites']
                                              else 'K2_incomplete_whole_line_routing')
                if continuation:
                    extra = safe_path(output, 'step04-exploratory-sites.json')
                    if file_hash(extra) != localized['result']['exploratory_sites_sha256']:
                        raise Blocked('Changed O28 localization evidence')
                    result['exploratory_routing'] = screen.route_handoff(
                        kernel, pairs, read_json(extra), localized['result'], **routing)
                    exploratory_sites = result['exploratory_routing']['sites']
                    seen = {(site['layer'], site['role']) for site in exploratory_sites}
                    exploratory_sites.extend({**site, 'analysis': 'exploratory', 'bands': []}
                                             for site in result['sites'] if (site['layer'], site['role']) not in seen)
                if methods['label_swap_site_check'] == 'paired_descriptive_report':
                    result['cross_label_diagnostic'] = screen.cross_label_diagnostic(
                        kernel, pairs, localized['result'], result['sites'], repetitions=context['repetitions'], seed=config['seed'])
        value = {'step': step, 'model': spec.name, 'identity_sha256': digest(identity), 'result': result, **scope}
        if 'causal_headline' in entry:
            value['causal_headline'] = entry['causal_headline']
        if step == 5:
            value['localization_sha256'] = file_hash(output/'step04.json')
        _publish(output/f'step{step:02d}.json', value)
        return publish(root, output, config, value, gates, pre_freeze=pre_freeze)

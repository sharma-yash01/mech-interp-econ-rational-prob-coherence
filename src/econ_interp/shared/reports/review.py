"""Run-local HUMAN-X analytical packets. These explain evidence, never grant access.

Thresholds are read from the run's gate configuration. Missing measurements are
explicitly unavailable, not numerical failures. Individual checks do not replace
the scientific evaluator's gate decision or authorize an alternate branch.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import math
import os
import re
import tempfile

from econ_interp.shared.io import digest, file_hash, read_json
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.reports.gate_report import GateReport


_RUN = ContextVar('human_review_run', default=None)


def current_run():
    return _RUN.get()


def checkpoint(gate):
    if re.fullmatch(r'HUMAN-[1-6]', gate):
        return gate
    if gate in {'budget', 'technical_benchmark', 'target_acceptance'}:
        return 'HUMAN-1'
    if gate.startswith(('profile.', 'C3', 'C7')) or gate in {
            'C2.valid_mass', 'C2.family', 'C2.utility_gate', 'C2.mixture', 'C2.certainty', 'C2.coherence'}:
        return 'HUMAN-2'
    if gate.startswith(('C2.', 'probes.')):
        return 'HUMAN-3'
    if gate.startswith('C1.'):
        return 'HUMAN-4'
    if gate.startswith(('C6', 'circuit.', 'sae.')):
        return 'HUMAN-5'
    # Post-confirmation findings are reviewed for C8 at HUMAN-6, never a
    # retroactive change of HUMAN-4 winner or permission to repeat confirmation.
    return 'HUMAN-6'


@contextmanager
def review_run(directory, *, run_id, snapshot_sha256=None, fixture=False):
    if not run_id:
        raise ValueError('Explicit run identity required for analytical review')
    token = _RUN.set(dict(directory=Path(directory).resolve(), run_id=run_id,
                          snapshot_sha256=snapshot_sha256, fixture=fixture))
    try:
        yield
    finally:
        _RUN.reset(token)


def _values(value, path):
    if not path:
        return [value]
    first, *rest = path.split('.')
    if first == '*':
        children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else []
        return [v for child in children for v in _values(child, '.'.join(rest))]
    try:
        child = value[int(first)] if isinstance(value, (list, tuple)) else value[first]
    except (KeyError, IndexError, TypeError, ValueError):
        return []
    return _values(child, '.'.join(rest))


def _finite(value):
    if isinstance(value, (list, tuple)):
        return bool(value) and all(_finite(v) for v in value)
    return type(value) in (int, float) and math.isfinite(value)


def criterion(name, observed, operator, threshold, source):
    if observed is None or threshold is None or not _finite(observed) or not _finite(threshold):
        status = 'NOT_MEASURED'
    else:
        try:
            result = {
                'ge': lambda: observed >= threshold, 'gt': lambda: observed > threshold,
                'le': lambda: observed <= threshold, 'lt': lambda: observed < threshold,
                'eq': lambda: observed == threshold,
                'approx_eq': lambda: abs(observed-threshold[0]) <= threshold[1],
                'abs_le': lambda: abs(observed) <= threshold,
                'inside': lambda: len(observed) == 2 and -threshold < observed[0] <= observed[1] < threshold,
                'contains': lambda: len(observed) == 2 and observed[0] <= threshold <= observed[1],
                'excludes': lambda: len(observed) == 2 and (observed[1] < threshold or observed[0] > threshold),
            }[operator]()
            status = 'SATISFIED' if result else 'BREACHED'
        except (KeyError, TypeError, ValueError):
            raise ValueError('Invalid review criterion: ' + name)
    return dict(metric=name, observed=observed, operator=operator, threshold=threshold,
                threshold_source=source, status=status)


def measurements(gate, evidence, report, gates):
    """Extract actual measured criteria; preserve absent fields as not measured."""
    checks = []
    def add(name, path, op, ref=None, *, threshold=None):
        source = 'config/gates.yaml:' + ref if ref else 'mathematical null/reference'
        limit = _values(gates, ref)[0] if ref else threshold
        vals = _values({'e': evidence, 'r': report}, path)
        for i, value in enumerate(vals or [None]):
            checks.append(criterion(name + (f' [{i}]' if len(vals) > 1 else ''), value, op, limit, source))
    if gate == 'C2.valid_mass':
        add('Valid-label mass by template', 'e.per_template.*', 'ge', 'behavior.valid_label_mass_min')
    elif gate in {'technical_benchmark', 'target_acceptance'} or evidence.get('resources'):
        for name, value in evidence.get('resources', {}).items():
            checks.append(criterion(name+' ('+str(value.get('unit', 'unspecified units'))+')', value.get('measured'),
                                    'le', value.get('capacity'), 'run technical capacity: '+name))
    elif gate == 'C2.utility_gate':
        add('Utility log-loss advantage CI lower bound', 'e.comparisons.*.ci.0', 'gt', threshold=0.)
        add('Hit-rate deficit (percentage points)', 'e.hit_rate_deficit_pts', 'le', 'behavior.utility_gate.hit_rate_max_deficit_vs_best_heuristic_pts')
        add('Utility/EV disagreement share', 'e.disagreement', 'ge', 'behavior.utility_gate.min_utility_ev_disagreement_dissociation')
        # An EV-compatible parameter interval is an alternate-branch condition.
        includes = evidence.get('parameter_cis_include_ev')
        checks.append(criterion('Parameter intervals exclude EV specification', None if includes is None else int(not includes), 'eq', 1, 'recorded DEF-2/EV branch'))
    elif gate == 'C2.coherence':
        add('CCEI', 'e.modal', 'ge', 'profile.coherence_precondition.ccei_min')
        checks.append(criterion('CCEI exceeds random-chooser percentile', evidence.get('modal'), 'gt', evidence.get('random_p95'), 'collected random_p95'))
    elif gate == 'C3':
        add('Aggregate absolute predicted shift p95 (logits)', 'e.p95_absolute_aggregate_shift', 'le', 'cell2_filter.p95_abs_pred_shift_max')
        add('Pair absolute predicted shift p95 (logits)', 'e.pair_p95_absolute_shift.*', 'le', 'cell2_filter.pair_tail_limit')
    elif gate == 'C3.confounds':
        for name, value in evidence.get('auroc', {}).items():
            key = 'joint_nuisance_auroc_max' if name == 'joint' else 'single_cue_auroc_max'
            checks.append(criterion(name + ' AUROC', value, 'le', gates['stimuli']['confounds'][key], 'config/gates.yaml:stimuli.confounds.' + key))
        add('Utility/EV correlation', 'e.correlations.ev', 'abs_le', 'stimuli.confounds.corr_utility_ev_max')
        add('Target/max-payoff correlation', 'e.correlations.max_payoff', 'abs_le', 'stimuli.confounds.corr_utility_maxpayoff_max')
        add('Target/rival disagreement share', 'e.disagreement_share', 'ge',
            'behavior.utility_gate.min_utility_ev_disagreement_dissociation')
    elif gate == 'C7':
        add('Power at the prespecified zero-shift acceptance scenario', 'e.results.0.power', 'ge', 'power.target')
        # All scenario metrics remain in evidence; nonzero-shift rows are
        # sensitivity reports, not newly invented acceptance gates.
    elif gate == 'profile.power.seu':
        criteria = gates['profile']['option_a']
        for name, row in evidence['checks'].get('rates', {}).items():
            kind = row['kind']
            if row['accepted'] is None:
                continue
            threshold = {'eu': 'eu_accept_min', 'state_varying': 'state_varying_reject_min',
                         'random': 'random_reject_min'}[kind]
            rate = 'accept' if kind == 'eu' else 'reject'
            checks.append(criterion(f'{name} {rate} share', row['rates'][rate], 'ge',
                                    criteria[threshold], 'profile.option_a.'+threshold))
            checks.append(criterion(f'{name} unresolved share', row['rates']['unresolved'], 'le',
                                    criteria['unresolved_max'], 'profile.option_a.unresolved_max'))
        for name, row in evidence['checks'].get('dominance', {}).items():
            checks.append(criterion(f'{name} random dominance CI lower', row['ci95'][0], 'gt',
                                    criteria['dominance_random_ci_lower_gt'], 'profile.option_a.dominance_random_ci_lower_gt'))
            checks.append(criterion(f'{name} no EU dominance flags', int(row['eu']), 'eq', 1, None))
    elif gate.startswith('profile.power.'):
        for name, values in evidence['checks'].items():
            for key, observed in values.items():
                if type(observed) is bool:
                    checks.append(criterion(f'{name} {key}', int(observed), 'eq', 1, None))
                elif key == 'random_fail_share':
                    checks.append(criterion(f'{name} random GARP failure share', observed, 'ge',
                                            gates['profile']['garp_power_random_fail_min'], 'profile.garp_power_random_fail_min'))
    elif gate == 'profile.power':
        checks.extend(_profile_checks(evidence.get('synthetic_evidence', evidence), gates, evidence.get('equality_tolerance')))
    elif gate == 'C1.winner':
        selection = evidence.get('result', {}).get('selection', evidence)
        for target, comparisons in selection.get('comparisons', {}).items():
            if selection.get('winner') and target != selection['winner']:
                continue
            for rival, comparison in comparisons.items():
                checks.append(criterion(target+' advantage over '+rival+' CI lower', comparison.get('ci', [None])[0], 'gt', 0., 'paired confidence interval excludes zero'))
            checks.append(criterion(target+' story-consistent share', selection.get('story_shares', {}).get(target), 'ge',
                                    gates['das']['story_consistent_min_share'], 'config/gates.yaml:das.story_consistent_min_share'))
    else:
        rules = {
            'C2.localization': [('Normalized patching effect', 'r.statistic', 'ge', 'localization.npe_min')],
            'C2.routing': [('Answer-to-number knockout cost', 'r.statistic', 'le', 'routing.knockout_cost_max')],
            'C1.winner': [('Finalist paired advantage CI lower bound', 'e.comparisons.*.*.ci.0', 'gt', None)],
            'C4.full_site_floor': [('Whole-site/input-swap fraction', 'r.statistic', 'ge', 'bottleneck.full_site_floor.pass_min')],
            'C4.rank1': [('Rank-1/full-site IA', 'e.rank1_to_full_site', 'ge', 'bottleneck.rank1.ratio_to_full_site_min'), ('Rank-8 minus rank-1 IA', 'e.rank8_minus_rank1', 'le', 'bottleneck.rank1.rank8_minus_rank1_max')],
            'C4.reverse_interchange': [('Mean layer-span recovery', 'r.statistic', 'ge', 'bottleneck.reverse_interchange.pass_mean_min'), ('Recovery CI lower bound', 'r.ci95.0', 'gt', 'bottleneck.reverse_interchange.pass_ci_lower_gt')],
            'C4.content_audit': [('Cue partial R squared', 'e.cues.*.partial_r2', 'le', 'bottleneck.content_audit.pass_partial_r2_max'), ('Cue upper confidence bound', 'e.cues.*.ci.1', 'le', 'bottleneck.content_audit.pass_upper_ci_max')],
            'C4.rank1_identity': [('Utility advantage over each rival CI lower', 'e.comparisons.*.ci.0', 'gt', None), ('Within-max-payoff utility correlation', 'e.within_strata_spearman', 'ge', 'bottleneck.rank1_identity.within_maxpayoff_strata_spearman_min')],
            'C4.input_swap': [('Subspace/input-swap fraction', 'r.statistic', 'ge', 'bottleneck.input_swap_reference.pass_min')],
            'C5.cell1': [('Cell 1 change (logits)', 'r.statistic', 'ge', 'cells.cell1.min_change'), ('Slope CI contains reference', 'e.slope_ci', 'contains', 'cells.cell1.slope_ci_must_contain'), ('Slope CI excludes null', 'e.slope_ci', 'excludes', 'cells.cell1.slope_ci_must_exclude')],
            'C5.cell2': [('Cell 2 TOST 90% CI (logits)', 'e.ci90', 'inside', 'cells.cell2.bound')],
            'C5.cell3': [('Utility-directed change (logits)', 'r.statistic', 'ge', 'cells.cell3.min_change'), ('Directional CI lower', 'r.ci95.0', 'gt', None)],
            'C5.cell4': [('Family-directed change (logits)', 'r.statistic', 'ge', 'cells.cell4.min_change'), ('Directional CI lower', 'r.ci95.0', 'gt', None)],
            'C5.cue_specificity': [('Cue/value effect fraction', 'r.statistic', 'le', 'cue_tests.cue_only_max_share_of_value_effect')],
            'C5.cross_frame': [('Behavioral frame agreement', 'e.behavioral_agreement', 'ge', 'cross_frame.behavioral_agreement_min'), ('Cross/within-frame recovery', 'r.statistic', 'ge', 'cross_frame.unit_free_ratio_min'), ('Recovery CI lower', 'r.ci95.0', 'gt', 'cross_frame.unit_free_ci_lower_gt')],
            'necessity': [('Winning-subspace removed share', 'e.winner_removed', 'ge', 'necessity.winner_removed_min'), ('Random-subspace removed share', 'e.random_removed', 'le', 'necessity.random_removed_max')],
            'degradation': [('Valid-label mass', 'e.valid_label_mass', 'ge', 'degradation.valid_label_mass_min'), ('Relative perplexity increase', 'e.ppl_rel_increase', 'le', 'degradation.ppl_rel_increase_max'), ('ARC-Easy loss (percentage points)', 'e.arc_easy_drop_pts', 'le', 'degradation.arc_easy_drop_max_pts')],
            'C6': [('Attributed and knockout-verified effect share', 'e.effect_share', 'ge', 'circuit.entry.effect_share_min'), ('Attention head count', 'e.head_count', 'le', 'circuit.entry.max_heads')],
            'circuit.faithfulness': [('Faithfulness', 'r.statistic', 'ge', 'circuit.faithfulness_min')],
            'circuit.completeness': [('Completeness', 'r.statistic', 'ge', 'circuit.completeness_min')],
            'circuit.minimality': [('Component-removal faithfulness loss', 'e.component_drops.*', 'ge', 'circuit.minimality_drop_min')],
            'circuit.random': [('Equal-size random circuit faithfulness p95', 'r.statistic', 'le', 'circuit.random_p95_faithfulness_max')],
            'sae.fidelity': [('Reconstruction explained variance', 'r.statistic', 'ge', 'sae_fidelity.reconstruction_explained_variance_min')],
            'transfer': [('CE/choice agreement', 'e.ce_choice_agreement', 'ge', 'transfer.ce_choice_order_agreement_min'), ('Readout/CE Spearman', 'e.spearman', 'ge', 'transfer.readout_ce_spearman_min'), ('Advantage over EV CI lower', 'e.ev_advantage_ci.0', 'gt', None)],
        }
        for name, path, op, ref in rules.get(gate, []):
            add(name, path, op, ref, threshold=0. if ref is None else None)
    if gate == 'C1.permuted' or gate.startswith(('C4.', 'C5.cell')):
        # Use the matching statistic, never compare a logit effect to an IA null.
        value = evidence.get('permuted_comparison_statistic')
        if gate == 'C1.permuted':
            value = report.get('statistic')
        checks.append(criterion('Matching statistic exceeds permuted-target DAS p95', value, 'gt', report.get('permuted_p95'), 'collected matching permuted-target DAS p95'))
    return checks


def _profile_checks(evidence, gates, tolerance=None):
    out = []
    p = gates['profile']; s = p['seu']
    def add(name, value, op, limit, ref):
        out.append(criterion(name, value, op, limit, 'config/gates.yaml:profile.' + ref))
    # Historical diagnostic: no new scoring or diagnosis is performed here.
    if evidence.get('kind') == 'partial_actual_design_synthetic_diagnostic':
        for agent in evidence['agents']:
            add(f"SEU EU E, alpha={agent['alpha']}, dataset={evidence['dataset']}", agent['E'], 'eq', s['eu_agent_E'], 'seu.eu_agent_E')
        return out
    for dataset in evidence.get('datasets', []):
        label = str(dataset['dataset']); kind = dataset['dataset'][0]
        random = dataset.get('random_values', [])
        if kind == 'afriat':
            add(label + ' random GARP rejection share', None if not random else 1-sum(random)/len(random), 'ge', p['garp_power_random_fail_min'], 'garp_power_random_fail_min')
        elif kind == 'seu':
            add(label + ' maximum random E', max(random) if random else None, 'lt', s['random_E_max'], 'seu.random_E_max')
        for i, agent in enumerate(dataset.get('agents', [])):
            vals = agent.get('values', [])
            name = f"{label} {agent['kind']} #{i}"
            if agent['kind'] == 'eu':
                for j, value in enumerate(vals):
                    out.append(criterion(name + f' seed {j} E', value, 'approx_eq',
                                         [s['eu_agent_E'], tolerance] if tolerance is not None else None,
                                         'config/gates.yaml:profile.seu.eu_agent_E; recorded numerical equality_tolerance'))
            elif agent['kind'] in {'maxmin', 'state_dependent'}:
                share = sum(v <= s['non_seu_E_max'] for v in vals)/len(vals) if vals else None
                add(name + ' share with E <= ' + str(s['non_seu_E_max']), share, 'ge', s['non_seu_seed_share_min'], 'seu.non_seu_seed_share_min')
            else:
                for j, value in enumerate(vals):
                    coherent = agent['kind'] == 'coherent'
                    out.append(criterion(name + f' seed {j} L(p)', value, 'abs_le' if coherent else 'gt', tolerance if coherent else 0., 'coherence mathematical zero; recorded numerical equality_tolerance'))
    if 'seu_eu' in evidence:
        for i, value in enumerate(evidence['seu_eu']):
            out.append(criterion(f'EU E seed {i}', value, 'approx_eq', [s['eu_agent_E'], tolerance] if tolerance is not None else None,
                                 'config/gates.yaml:profile.seu.eu_agent_E; recorded numerical equality_tolerance'))
        for kind in ('maxmin', 'state_dependent'):
            vals = evidence.get('seu_'+kind, [])
            add(kind + ' non-SEU detection share', sum(v <= s['non_seu_E_max'] for v in vals)/len(vals) if vals else None, 'ge', s['non_seu_seed_share_min'], 'seu.non_seu_seed_share_min')
        random = evidence.get('seu_random', [])
        add('Maximum random SEU E', max(random) if random else None, 'lt', s['random_E_max'], 'seu.random_E_max')
        garp = evidence.get('garp_random_holds', [])
        add('Random GARP rejection share', 1-sum(garp)/len(garp) if garp else None, 'ge', p['garp_power_random_fail_min'], 'garp_power_random_fail_min')
        for key, op, bound in [('belief_coherent', 'abs_le', tolerance), ('belief_independent_noise', 'gt', 0.)]:
            for i, value in enumerate(evidence.get(key, [])):
                out.append(criterion(f'{key} seed {i}', value, op, bound, 'coherence mathematical zero; recorded numerical equality_tolerance'))
    return out


def disposition(report):
    if report['decision'] in {'BETWEEN', 'UNRESOLVED'}:
        return 'UNRESOLVED', 'Block dependent tasks; missing or ambiguous evidence is not support.'
    if report['decision'] == 'PASS':
        return 'GO_CANDIDATE', 'Requires all prerequisite evidence and a validated HUMAN transition; this review grants no access.'
    gate = report['gate_id']
    branches = {'C2.valid_mass': 'Model ineligible; preserve cohort accounting.',
                'C2.utility_gate': 'Use the prescribed EV branch; no utility-specific claim.',
                'C2.coherence': 'Apply the cohort coherence/descriptive fallback policy only with accepted scorers.',
                'C2.localization': 'Exhaust prespecified fallback sites before behavioral-only termination.',
                'C2.routing': 'Widen to the prespecified span/answer-slot procedure before DAS.',
                'C1.permuted': 'Causal use not shown; do not authorize confirmation.',
                'C6': 'Distributed, no compact circuit; close conditional circuit/SAE work.',
                'C5.cross_frame': 'Behavioral/frame-bound qualification according to the measured branch.',
                'transfer': 'Behavioral or format-specific finding; no interpreted transfer.'}
    if gate in branches:
        return 'PRESCRIBED_BRANCH', branches[gate]
    if gate.startswith(('C4.', 'C5.', 'circuit.')) or gate == 'necessity':
        return 'NONPASSING_FINDING', 'Apply frozen gate bands and C8 precedence; do not infer a new winner or repeat held-out confirmation.'
    return 'NO_GO', 'Stop affected dependent work. Human resolution plus fresh applicable evidence is required; no automatic threshold or design change.'


def _publish(path, raw):
    """Atomic no-clobber publication; deterministic retries may reuse bytes."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.review-', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if path.is_symlink() or path.read_bytes() != raw:
                raise ValueError('Immutable analytical review collision: ' + str(path))
        from econ_interp.shared.io import sync_directory
        sync_directory(path.parent)
    finally:
        os.unlink(name)


def write_review(root, report, evidence, *, run=None, reason=None, references=None):
    root = Path(root).resolve()
    report = GateReport.model_validate(report).model_dump(mode='json')
    run = run or _RUN.get()
    if run is None:
        raise ValueError('Run-local review requires an explicit run context')
    directory = Path(run['directory']).resolve()
    gates_path = root/'config/gates.yaml'
    gates = parse_data(gates_path.read_bytes())
    snapshot = directory/'run-config.json'
    if snapshot.exists():
        sealed = read_json(snapshot)
        if digest(sealed['payload']) != sealed['snapshot_sha256'] or sealed['snapshot_sha256'] != run.get('snapshot_sha256'):
            raise ValueError('Review run snapshot identity mismatch')
        gates = sealed['payload']['configuration']['common']['gates']
        if sealed['payload'].get('run_id') != run['run_id']:
            raise ValueError('Review run ID differs from sealed snapshot')
    # Historical packets may predate snapshots. Their recorded threshold block
    # wins over today's settings for the corresponding gate, without mutating it.
    from copy import deepcopy
    gates = deepcopy(gates)
    prefixes = {'C1.winner': 'das', 'C1.permuted': 'das', 'C3': 'cell2_filter', 'C3.confounds': 'stimuli.confounds', 'C7': 'power',
                'C2.utility_gate': 'behavior.utility_gate', 'C2.coherence': 'profile.coherence_precondition',
                'C2.localization': 'localization', 'C2.routing': 'routing', 'degradation': 'degradation',
                'necessity': 'necessity', 'C6': 'circuit.entry', 'transfer': 'transfer',
                'C4.full_site_floor': 'bottleneck.full_site_floor', 'C4.rank1': 'bottleneck.rank1',
                'C4.reverse_interchange': 'bottleneck.reverse_interchange', 'C4.content_audit': 'bottleneck.content_audit',
                'C4.rank1_identity': 'bottleneck.rank1_identity', 'C4.input_swap': 'bottleneck.input_swap_reference',
                'C5.cell1': 'cells.cell1', 'C5.cell2': 'cells.cell2', 'C5.cell3': 'cells.cell3', 'C5.cell4': 'cells.cell4',
                'C5.cross_frame': 'cross_frame', 'C5.cue_specificity': 'cue_tests', 'sae.fidelity': 'sae_fidelity'}
    if report['gate_id'] == 'profile.power':
        prefixes['profile.power'] = 'profile.seu' if 'eu_agent_E' in report['threshold'] else 'profile'
    prefix = prefixes.get(report['gate_id'])
    if prefix and report['threshold']:
        node = gates
        for part in prefix.split('.'):
            node = node[part]
        for key, value in report['threshold'].items():
            if key in node:
                if snapshot.exists() and node[key] != value:
                    raise ValueError('Gate report threshold differs from sealed run configuration')
                node[key] = value
    classification, action = disposition(report)
    if report['gate_id'].startswith('HUMAN-') and evidence.get('transition', {}).get('kind') == 'evidence_bound_policy_transition':
        if evidence['transition']['decision'] == 'TERMINAL':
            classification, action = 'PRESCRIBED_TERMINAL_BRANCH', 'Close the named branch and retain its evidence; this is not permission to execute its descendants.'
    refs = {}
    for name in references or []:
        path = (root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError('Missing/escaping review evidence reference')
        refs[name] = file_hash(path)
    if report['inputs_sha256'] not in {digest(evidence), *refs.values()}:
        raise ValueError('Review evidence does not match gate input identity')
    checks = measurements(report['gate_id'], evidence, report, gates)
    if evidence.get('measurement_status') == 'NUMERICAL_FAILURE':
        checks.append(criterion('Converged finite optimizer attempts', evidence.get('converged_count'), 'gt', 0,
                                'recorded fit_failure policy: require a converged finite fit'))
    packet = dict(schema_version=1, kind='human_analytical_review', human_label=checkpoint(report['gate_id']),
                  run_id=run['run_id'], snapshot_sha256=run.get('snapshot_sha256'), fixture=run.get('fixture', False),
                  report=report, evidence=evidence, references=refs, criteria=checks,
                  gates_sha256=digest(gates), disposition=classification, next_action=action,
                  gate_settings_source='sealed_run_configuration' if snapshot.exists() else 'recorded_gate_thresholds_with_unsealed_configuration_for_unspecified_fields',
                  reason=reason or report['branch_taken'], execution_authorized=False,
                  review_only=True, human_signature=None)
    fingerprint = digest(packet)
    safe = lambda v: re.sub(r'[^A-Za-z0-9_.-]', '_', str(v))
    name = f"{packet['human_label']}-{safe(report['model'] or 'cohort')}-{safe(report['gate_id'])}-{fingerprint[:16]}"
    target = directory/'reviews'/name
    def cell(value):
        return ('NOT MEASURED' if value is None else json.dumps(value, ensure_ascii=False)).replace('|', '\\|').replace('\n', ' ')
    lines = [f"# {packet['human_label']} — {classification}: {report['gate_id']}", '',
             f"Run: `{run['run_id']}`. Model: `{report['model'] or 'cohort'}`. Analysis: `{report['analysis']}`.", '',
             f"Recorded gate decision: **{report['decision']}**. {packet['reason']}", '',
             'This is an analytical review artifact, not a human signature or execution approval.', '',
             '## Collected metrics and applicable criteria', '',
             '| Metric | Observed | Required comparison | Criterion source | Assessment |',
             '| --- | --- | --- | --- | --- |']
    for c in checks:
        lines.append(f"| {cell(c['metric'])} | {cell(c['observed'])} | {c['operator']} {cell(c['threshold'])} | {cell(c['threshold_source'])} | {c['status']} |")
    if not checks:
        lines += ['| No comparable scalar supplied | NOT MEASURED | Inspect evidence below | No numerical breach invented | EVIDENCE REVIEW REQUIRED |']
    lines += ['', '## Why work stops or changes branch', '', action,
              '', 'Checks marked BREACHED identify observed violations of their stated criteria. NOT_MEASURED identifies unavailable evidence; it does not establish a measured failure.',
              'Nonpassing secondary findings cannot rescue or replace primary results. The recorded gate decision and frozen branch rules remain authoritative.',
              '', '## Evidence and provenance', '',
              f"Snapshot: `{run.get('snapshot_sha256') or 'not available: explicitly identified legacy/fixture run'}`.",
              f"Gate configuration digest: `{packet['gates_sha256']}`. Packet digest: `{fingerprint}`.",
              f"Gate inputs: `{report['inputs_sha256']}`. Review fixture: `{packet['fixture']}`.", '']
    lines += [f'- `{n}` — SHA-256 `{sha}`' for n, sha in refs.items()]
    lines += ['', 'Recorded gate thresholds/bands:', '', '```json', json.dumps(report['threshold'], indent=2, sort_keys=True), '```', '',
              'Full collected evidence (including uncertainty, counts and limitations supplied by the evaluator):', '',
              '```json', json.dumps(evidence, indent=2, sort_keys=True, allow_nan=False), '```', '',
              '## Continuation', '', 'For NO-GO: record human resolution of the identified stop; revalidate applicable evidence and policy transitions. A resolution alone is not a scientific PASS. Missing held-out receipts never authorize replay.', '']
    # JSON first; a Markdown presence always has a complete structured companion.
    packet_path, markdown_path = Path(str(target)+'.json'), Path(str(target)+'.md')
    _publish(packet_path, (json.dumps(packet, sort_keys=True, allow_nan=False)+'\n').encode())
    _publish(markdown_path, '\n'.join(lines).encode())
    return {'markdown': str(markdown_path), 'packet': str(packet_path), 'sha256': fingerprint}


def blocked_review(root, gate, reason, *, run, evidence=None):
    """Explain an unmet prerequisite without asserting a measured gate failure."""
    from datetime import datetime, timezone
    from econ_interp.shared.io import git_revision
    evidence = evidence or {'reason': reason, 'measurement_status': 'NOT_MEASURED'}
    report = dict(gate_id=gate, step=0, model=None, analysis='primary',
                  inputs_sha256=digest(evidence), statistic=None, ci95=None, threshold={},
                  permuted_p95=None, decision='UNRESOLVED', branch_taken=reason,
                  timestamp=datetime.now(timezone.utc).isoformat(), git_commit=git_revision(root))
    return write_review(root, report, evidence, run=run, reason=reason)


def copy_stop_reviews(root, *, run):
    """Attach existing stop evidence to a blocked run without re-scoring it."""
    root = Path(root).resolve(); result = []
    for path in sorted((root/'decisions').glob('NOGO-*.yaml')):
        stop = parse_data(path.read_bytes())
        if stop.get('decision') == 'RESUME' and stop.get('signed_by') and stop.get('signed_at'):
            continue
        gate = stop.get('gate_id', 'HUMAN-2')
        report_path = root/'reports/gates'/(gate+'.json')
        evidence_path = root/stop.get('evidence', 'reports/'+gate+'.evidence.json')
        if report_path.is_file() and evidence_path.is_file():
            for key, value_path in [('evidence_sha256', evidence_path), ('gate_report_sha256', report_path)]:
                if stop.get(key) and stop[key] != file_hash(value_path):
                    raise ValueError('Historical stop evidence changed: '+str(value_path))
            result.append(write_review(root, read_json(report_path), read_json(evidence_path), run=run,
                                       reason=stop.get('reason'), references=[str(p.relative_to(root)) for p in (path, report_path, evidence_path)]))
        else:
            result.append(blocked_review(root, gate, stop.get('reason', 'Unresolved stop'), run=run,
                                         evidence={'stop_record': stop, 'measurement_status': 'NOT_AVAILABLE_IN_STOP_RECORD'}))
    return result

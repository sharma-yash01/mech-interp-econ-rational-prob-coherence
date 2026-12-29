"""Pure checkpoint branch evaluation; no signatures, file mutation or launch."""
from econ_interp.shared.guards import Blocked
from econ_interp.shared.reports.gate_report import GateReport


def index_reports(reports):
    result = {}
    for raw in reports:
        report = GateReport.model_validate(raw)
        key = report.model, report.gate_id
        if key in result or report.analysis != 'primary':
            raise Blocked('Duplicate or nonprimary gate evidence')
        result[key] = report
    return result


def outcome(reports, model, gate):
    report = reports.get((model, gate))
    if report is None or report.decision in {'BETWEEN', 'UNRESOLVED'}:
        raise Blocked('Missing/unresolved prerequisite: ' + str((model, gate)))
    return report


def cohort(reports, policy, validation_losses):
    reports = index_reports(reports); coverage = policy['coverage']; models = coverage['models']
    primary = coverage["main_primary_candidate"]
    matrix = {}
    for model in models:
        failed = None
        for name in ('C2.valid_mass', 'C2.coherence'):
            gate = outcome(reports, model, name)
            if gate.decision == 'FAIL':
                failed = name.removeprefix('C2.')
                break
            if gate.decision != 'PASS':
                raise Blocked('Unaccepted screening evidence: ' + model + '/' + name)
        if failed:
            matrix[model] = {'status': 'INELIGIBLE', 'reason': failed}
            continue
        for name in ('C2.family', 'C2.certainty', 'C3', 'C2.mixture'):
            gate = outcome(reports, model, name)
            if gate.decision == 'PASS':
                continue
            if name == 'C3' and gate.decision == 'FAIL' and gate.branch_taken == 'repairs_exhausted':
                failed = name
                break
            raise Blocked('NO-GO prerequisite requires human continuation: ' + model + '/' + name)
        if failed:
            matrix[model] = {'status': 'INELIGIBLE', 'reason': failed}
            continue
        power = reports.get((model, 'C7'))
        # D73: a C7 failure no longer excludes the model, but its causal headline stays unresolved.
        continues = coverage.get('c7_failure') == 'continue_with_causal_headline_unresolved'
        if not continues and power and power.decision == 'FAIL' and power.branch_taken == 'repairs_exhausted':
            matrix[model] = {'status': 'INELIGIBLE', 'reason': 'C7'}
            continue
        utility = outcome(reports, model, 'C2.utility_gate').decision
        if utility not in {'PASS', 'FAIL'}:
            raise Blocked('Unaccepted utility-versus-EV evidence: ' + model)
        confounds = outcome(reports, model, 'C3.confounds')
        if confounds.decision == 'FAIL':
            matrix[model] = {'status': 'INELIGIBLE', 'reason': 'confounds'}
            continue
        allowed = {'PASS', 'FAIL'} if continues else {'PASS'}
        if confounds.decision != 'PASS' or outcome(reports, model, 'C7').decision not in allowed:
            raise Blocked('NO-GO prerequisite requires human continuation: ' + model + '/C3.confounds or C7')
        matrix[model] = {'status': 'ELIGIBLE', 'target_branch': 'utility' if utility == 'PASS' else 'ev',
                         'interpretation': ('two_option_value_following' if model in coverage.get('two_option_only_models', [])
                                            else 'coherent')}
        if power.decision == 'FAIL':
            matrix[model]['causal_headline'] = 'unresolved_C7_failed'
    candidates = [m for m in coverage['cross_family_replication_candidates'] if matrix[m]['status']=='ELIGIBLE' and m != primary]
    if any(m not in validation_losses for m in candidates):
        raise Blocked('Replication ranking requires bound primary-condition validation losses')
    import math
    if any(not math.isfinite(validation_losses[m]) for m in candidates):
        raise Blocked('Invalid replication validation loss')
    tie = coverage['replication_exact_tie_order']
    replication = min(candidates,key=lambda m:(validation_losses[m],tie.index(m))) if candidates else None
    return {'models':matrix,'primary':primary,'replication':replication,
            'headline_branch': ('primary_ineligible' if matrix[primary]['status'] != 'ELIGIBLE' else
                                'primary_causal_headline_unresolved' if 'causal_headline' in matrix[primary] else 'eligible'),
            'decision':'CONTINUE' if any(v['status']=='ELIGIBLE' for v in matrix.values()) else 'TERMINAL'}


def stage(gate, model, reports):
    indexed = index_reports(reports)
    required = {'HUMAN-3':['C2.localization','C2.routing'],
                'HUMAN-4':['C1.winner','C1.permuted'], 'HUMAN-5':['C6']}
    if gate not in required:
        raise ValueError('Use the cohort or benchmark evaluator for this checkpoint')
    first = outcome(indexed,model,required[gate][0])
    if first.decision == 'FAIL':
        branch = {'HUMAN-3':'behavioral_only','HUMAN-4':'causal_use_not_shown','HUMAN-5':'distributed_no_compact_circuit'}[gate]
        # A failed winner is never reclassified as H0.
        if gate == 'HUMAN-4':
            raise Blocked('Failed winner cannot authorize confirmation')
        return {'decision':'TERMINAL','branch':branch}
    for name in required[gate][1:]:
        report = outcome(indexed,model,name)
        if report.decision != 'PASS':
            if gate == 'HUMAN-4' and name == 'C1.permuted':
                return {'decision':'TERMINAL','branch':'causal_use_not_shown'}
            raise Blocked('Unaccepted routing/site prerequisite')
    return {'decision':'CONTINUE','branch':{'HUMAN-3':'sites_frozen','HUMAN-4':'winner_frozen','HUMAN-5':'circuit_and_sae'}[gate]}

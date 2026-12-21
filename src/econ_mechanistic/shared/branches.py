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
    valid = [m for m in models if outcome(reports,m,'C2.valid_mass').decision == 'PASS']
    coherent = [m for m in valid if outcome(reports,m,'C2.coherence').decision == 'PASS']
    descriptive = None
    if valid and not coherent:
        if any(outcome(reports,m,'C2.coherence').statistic is None for m in valid):
            raise Blocked('Descriptive fallback needs prespecified coherence statistics')
        descriptive = max(valid, key=lambda m: (outcome(reports,m,'C2.coherence').statistic, -models.index(m)))
    matrix = {}
    for model in models:
        if model not in valid or model not in coherent and model != descriptive:
            matrix[model] = {'status':'INELIGIBLE','reason':'valid_mass' if model not in valid else 'coherence'}
            continue
        for gate in ('C2.family','C2.mixture','C2.certainty','C3','C7'):
            if outcome(reports,model,gate).decision != 'PASS':
                raise Blocked('NO-GO prerequisite requires human continuation: ' + model + '/' + gate)
        utility = outcome(reports,model,'C2.utility_gate').decision == 'PASS'
        matrix[model] = {'status':'ELIGIBLE','target_branch':'utility' if utility else 'ev',
                         'interpretation':'descriptive_fit' if model == descriptive else 'coherent'}
    primary = coverage['main_primary_candidate']
    if matrix[primary]['status'] != 'ELIGIBLE':
        primary = descriptive
    candidates = [m for m in coverage['cross_family_replication_candidates'] if matrix[m]['status']=='ELIGIBLE' and m != primary]
    if any(m not in validation_losses for m in candidates):
        raise Blocked('Replication ranking requires bound primary-condition validation losses')
    import math
    if any(not math.isfinite(validation_losses[m]) for m in candidates):
        raise Blocked('Invalid replication validation loss')
    tie = coverage['replication_exact_tie_order']
    replication = min(candidates,key=lambda m:(validation_losses[m],tie.index(m))) if candidates else None
    return {'models':matrix,'primary':primary,'replication':replication,
            'headline_branch':'eligible' if primary else 'blocked_primary_ineligible',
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

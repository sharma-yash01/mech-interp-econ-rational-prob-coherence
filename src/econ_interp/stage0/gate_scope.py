"""Stage 0 gate scope and provenance for the December 27 roster change."""
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json
from econ_interp.shared.paths import package_root
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.shared.reports.review import _publish
from econ_interp.stage0.freeze import safe_path


LEGACY_ROSTER_GATES = ('C2.valid_mass', 'C2.coherence', 'C2.family')


def analysis_scope(root, model):
    if model is None:
        return 'primary'
    path = root/'config/scientific-spec.yaml'
    if not path.is_file():
        path = package_root()/'config/scientific-spec.yaml'
    coverage = parse_data(path.read_bytes())['coverage']
    return 'primary' if model in coverage['models'] else 'exploratory'


def bound_gate(root, model, gate, *, report_name=None, evidence_name=None):
    report_name = report_name or f'reports/gates/{model}.{gate}.json'
    evidence_name = evidence_name or f'reports/{model}./{gate}.evidence.json'
    report = GateReport.model_validate(read_json(safe_path(root, report_name)))
    evidence = read_json(safe_path(root, evidence_name))
    if ((report.model, report.gate_id, report.inputs_sha256) != (model, gate, digest(evidence))
            or evidence.get('decision') != report.decision):
        raise Blocked(f'Unbound gate evidence: {model}/{gate}')
    return report, evidence


def _reissue(root, model, gate):
    if gate not in LEGACY_ROSTER_GATES or analysis_scope(root, model) != 'primary':
        raise Blocked('Only existing screening reports for the selected roster can be re-emitted')
    policy = safe_path(root, 'config/scientific-spec.yaml')
    authority = parse_data(policy.read_bytes())['coverage']['roster_authority']
    record = safe_path(root, authority)
    if model not in parse_data(record.read_bytes())['instructions']['D28_job2_roster']:
        raise Blocked('Roster amendment does not authorize this model')
    source = f'reports/gates/{model}.{gate}.json'
    old = safe_path(root, source)
    report = GateReport.model_validate(read_json(old))
    if (report.model, report.gate_id) != (model, gate) or report.analysis not in {'primary', 'exploratory'}:
        raise Blocked(f'Stale or mismatched screening report: {source}')
    evidence = f'reports/{model}./{gate}.evidence.json'
    if digest(read_json(safe_path(root, evidence))) != report.inputs_sha256:
        raise Blocked(f'Screening evidence changed: {evidence}')
    if report.analysis == 'primary':
        return None
    updated = report.model_copy(update={'analysis': 'primary'}).model_dump(mode='json')
    provenance = {'source': source, 'source_sha256': file_hash(old), 'evidence': evidence,
                  'inputs_sha256': report.inputs_sha256, 'authority': authority,
                  'authority_sha256': file_hash(record), 'report_sha256': digest(updated)}
    return updated, provenance


def _paths(model, gate):
    base = f'reports/gates/{model}.{gate}.roster'
    return f'{base}.json', f'reports/validation/{model}.{gate}.re-emission.json'


def reemit(root, model):
    if (root/'prereg/frozen.json').exists():
        raise Blocked('Roster gate reports must be re-emitted before the freeze')
    pending = {gate: _reissue(root, model, gate) for gate in LEGACY_ROSTER_GATES}
    written = []
    for gate, result in pending.items():
        if result is None:
            continue
        report, provenance = result
        report_name, receipt_name = _paths(model, gate)
        _publish(root/receipt_name, canonical(provenance)+b'\n')
        _publish(root/report_name, canonical(report)+b'\n')
        written.append(report_name)
    return {'status': 'REISSUED', 'model': model, 'reports': written}


def resolve_report(root, name):
    """Return the active report and extra evidence paths for a freeze."""
    original = read_json(safe_path(root, name))
    if (original['analysis'] != 'exploratory' or original['gate_id'] not in LEGACY_ROSTER_GATES
            or analysis_scope(root, original['model']) != 'primary'):
        return name, []
    model, gate = original['model'], original['gate_id']
    if name != f'reports/gates/{model}.{gate}.json':
        raise Blocked('Provide the original screening report when resolving its roster re-emission')
    updated, provenance = _reissue(root, model, gate)
    report_name, receipt_name = _paths(model, gate)
    if (read_json(safe_path(root, report_name)) != updated
            or read_json(safe_path(root, receipt_name)) != provenance):
        raise Blocked('Roster re-emission or its provenance changed')
    return report_name, [name, receipt_name, provenance['authority']]

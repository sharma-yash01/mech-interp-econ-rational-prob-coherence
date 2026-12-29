"""Verify earlier exploratory Step 4/5 outputs and seal their Step 6 binding."""
from pathlib import Path
import re

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, read_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_interp.shared.reports.review import _publish
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared import pre_freeze


COMMIT = re.compile(r'[0-9a-f]{40}')


def bind_steps(upstream, model, *, producer_commit, step6_commit, output):
    ancestor = f'artifacts/job2/{model}/{pre_freeze.NAME}'
    if not all(COMMIT.fullmatch(commit or '') for commit in (producer_commit, step6_commit)):
        raise Blocked('Step 6 requires both full Git commit IDs')
    reports = f'reports/{pre_freeze.NAME}/gates'
    paths = {name: safe_path(upstream, f'{ancestor}/{name}')
             for name in ('step04.json', 'step05.json', 'exploratory-sites.json', 'run-config.json')}
    local_root = paths['step04.json'].parent
    bound, sites = pre_freeze.sites(upstream, local_root, model)
    config = read_json(paths['run-config.json'])
    if config.get('pre_freeze_sha256') != file_hash(safe_path(upstream, pre_freeze.snapshot_path(model))):
        raise Blocked('Step 4/5 run does not bind the exploratory snapshot')
    steps = []
    for number, gate in ((4, 'C2.localization'), (5, 'C2.routing')):
        key = f'step{number:02}.json'
        value = read_json(paths[key])
        steps.append(value)
        report_name = f'{reports}/{model}.{gate}.json'
        report = GateReport.model_validate(read_json(safe_path(upstream, report_name)))
        if ((value.get('step'), value.get('model'), value.get('analysis'), value.get('before_freeze'))
                != (number, model, 'exploratory', True)
                or value.get('identity_sha256') != digest(config)
                or (report.step, report.model, report.gate_id, report.analysis, report.git_commit,
                    report.inputs_sha256, report.decision) !=
                (number, model, gate, 'exploratory', producer_commit, digest(value), 'PASS')):
            raise Blocked(f'Step {number} result or producer report has changed')
        paths[report_name] = upstream/report_name
    if (steps[1].get('localization_sha256') != file_hash(paths['step04.json'])
            or steps[1]['result']['sites'] != sites or read_json(bound).get('analysis') != 'exploratory'):
        raise Blocked('Step 5 site selection has changed')
    fields = {'analysis': 'exploratory', 'model': model, 'steps45_commit': producer_commit,
              'step6_commit': step6_commit,
              'files': {str(path.relative_to(upstream)): file_hash(path) for path in paths.values()}}
    _publish(Path(output)/'exploratory-step06-binding.json', canonical(fields)+b'\n')
    return fields, sites

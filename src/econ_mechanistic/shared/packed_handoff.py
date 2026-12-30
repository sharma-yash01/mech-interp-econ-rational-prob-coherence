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


def bind_steps(upstream, model, *, producer_commit, step6_commit, output, localization_only=False):
    ancestor = f'artifacts/job2/{model}/{pre_freeze.NAME}'
    if not all(COMMIT.fullmatch(commit or '') for commit in (producer_commit, step6_commit)):
        raise Blocked('Step 6 requires both full Git commit IDs')
    reports = f'reports/{pre_freeze.NAME}/gates'
    names = ['step04.json', 'run-config.json']
    if not localization_only:
        names.append('step05.json')
    paths = {name: safe_path(upstream, f'{ancestor}/{name}') for name in names}
    local_root = paths['step04.json'].parent
    continuation = None
    o29 = (upstream/pre_freeze.CONTINUATION_AUTHORITY).is_file()
    if o29:
        if producer_commit != step6_commit:
            raise Blocked('O29 requires the same Steps 4–6 commit')
        paths[pre_freeze.CONTINUATION_AUTHORITY] = safe_path(upstream, pre_freeze.CONTINUATION_AUTHORITY)
        if localization_only:
            sites = []
        else:
            bound, continuation = pre_freeze.verify_continuation(upstream, local_root, model)
            sites = continuation['sites']
            for name in continuation['files']:
                paths[name] = safe_path(local_root, name)
    else:
        if localization_only:
            raise Blocked('Localization-only capture needs O29 authority')
        bound, sites = pre_freeze.sites(upstream, local_root, model)
    if not localization_only:
        paths[bound.name] = bound
    config = read_json(paths['run-config.json'])
    if config.get('pre_freeze_sha256') != file_hash(safe_path(upstream, pre_freeze.snapshot_path(model))):
        raise Blocked('Step 4/5 run does not bind the exploratory snapshot')
    steps, verdicts = [], {}
    checks = [(4, 'C2.localization')]
    if not localization_only:
        checks.append((5, 'C2.routing'))
    for number, gate in checks:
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
                (number, model, gate, 'exploratory', producer_commit, digest(value),
                 value['result']['decision'] if o29 else 'PASS')
                or o29 and report.branch_taken != value['result'].get('branch_taken', 'routing')):
            raise Blocked(f'Step {number} result or producer report has changed')
        paths[report_name] = upstream/report_name
        verdicts[gate] = {key: getattr(report, key) for key in ('decision', 'branch_taken', 'inputs_sha256')}
    if localization_only:
        authority = pre_freeze.continuation_authority(upstream)
        if steps[0].get('continuation_authority') != authority:
            raise Blocked('Step 4 does not bind O29 authority')
        for name, key in (('step04-exploratory-sites.json', 'exploratory_sites_sha256'),
                          ('step04-exploratory-fixed-chance.json', 'fixed_chance_sha256')):
            expected = steps[0]['result'].get(key)
            if expected:
                paths[name] = safe_path(local_root, name)
                if file_hash(paths[name]) != expected:
                    raise Blocked(f'Changed localization evidence: {name}')
    elif (steps[1].get('localization_sha256') != file_hash(paths['step04.json'])
          or (not continuation and steps[1]['result']['sites'] != sites) or read_json(bound).get('analysis') != 'exploratory'):
        raise Blocked('Step 5 site selection has changed')
    fields = {'analysis': 'exploratory', 'model': model, 'steps45_commit': producer_commit,
              'step6_commit': step6_commit,
              'files': {str(path.relative_to(upstream)): file_hash(path) for path in paths.values()}}
    if continuation:
        fields['verdicts'] = continuation['verdicts']
        fields['limitations'] = continuation['limitations']
        fields['probe'] = continuation['probe']
    if localization_only:
        fields.update(verdicts=verdicts, limitations=steps[0]['result']['scientific_checks'],
                      probe='blocked_missing_routing')
    _publish(Path(output)/'exploratory-step06-binding.json', canonical(fields)+b'\n')
    return fields, sites

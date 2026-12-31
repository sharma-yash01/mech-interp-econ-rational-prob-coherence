"""Publish model-scoped Stage 1 gate evidence and the HUMAN-3 site binding."""
from datetime import datetime, timezone

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes, digest, file_hash, git_revision, read_json, write_json
from econ_interp.shared.reports.gate_report import GateReport
from econ_mechanistic.shared.branches import stage
from econ_mechanistic.shared.policy import produce_transition
from econ_mechanistic.shared.pre_freeze import CONTINUATION, NAME as PRE_FREEZE, continuation_record


def publish(root, output, config, value, gates, *, pre_freeze=False):
    step, model, result = value['step'], value['model'], value['result']
    expansion = config['expansion_freeze']
    analysis = 'exploratory' if expansion or pre_freeze else 'primary'
    # A pre-freeze run keeps its reports and stops where no gate or stop check reads them.
    reports_root = root/'reports'/PRE_FREEZE if pre_freeze else root/'reports'
    name, threshold = ('C2.localization', gates['localization']) if step == 4 else ('C2.routing', gates['routing'])
    if step == 4:
        threshold = result.get('site_selection', threshold)
        values = result['candidates']
        best = max(values, key=lambda x: x['estimate']) if values else {}
    else:
        selected = result['sites']
        best = next((r['numbers'] for r in result['knockouts']
                     if selected and r['candidate']['layer'] == selected[0]['layer']), {})
    path = reports_root/f'gates/{model}.{name}.json'
    evidence_path = reports_root/f'{model}./{name}.evidence.json'
    report = GateReport(gate_id=name, step=step, model=model, analysis=analysis, inputs_sha256=digest(value),
                        statistic=best.get('estimate'), ci95=best.get('ci95'), threshold=threshold, permuted_p95=None,
                        decision=result['decision'], branch_taken=result.get('branch_taken', 'routing'),
                        timestamp=datetime.now(timezone.utc).isoformat(), git_commit=git_revision(root)).model_dump(mode='json')
    if path.exists():
        old = read_json(path)
        if {**old, 'timestamp': report['timestamp']} != report:
            raise Blocked('Published Job 2 gate differs')
    if evidence_path.exists() and digest(read_json(evidence_path)) != report['inputs_sha256']:
        raise Blocked('Published Job 2 gate evidence differs')
    if not evidence_path.exists():
        write_json(evidence_path, value)
    if not path.exists():
        write_json(path, report)
    if step == 4 and result['decision'] != 'UNRESOLVED':
        return {'decision': result['decision'], 'report': path.relative_to(root).as_posix()}
    if step == 5:
        local_path = reports_root/f'gates/{model}.C2.localization.json'
        local_report = read_json(local_path)
        if (local_report['model'] != model or local_report['analysis'] != analysis
                or local_report['inputs_sha256'] != digest(read_json(output/'step04.json'))):
            raise Blocked('Step 5 requires the bound Step 4 report')
        if pre_freeze and value.get('continuation_authority'):
            handoff = continuation_record(root, output, model, [read_json(output/'step04.json'), value],
                                          [local_report, report])
            binding = output/CONTINUATION
            if binding.exists() and read_json(binding) != handoff:
                raise Blocked('Exploratory continuation changed')
            if not binding.exists():
                write_json(binding, handoff)
            if result['decision'] != 'PASS':
                record_stop(reports_root, root, model, name, path, pre_freeze)
            return {'decision': result['decision'], 'completed': True, 'probe': handoff['probe'],
                    'report': path.relative_to(root).as_posix(), 'continuation': binding.relative_to(root).as_posix()}
        reports = [{**item, 'analysis': 'primary'} for item in (local_report, report)]
        try:
            branch = stage('HUMAN-3', model, reports)
        except Blocked:
            branch = None
        if branch is not None:
            site_path = output/('exploratory-sites.json' if pre_freeze else 'frozen-sites.json')
            sites = {'model': model, 'analysis': analysis, 'evaluation': branch, 'sites': result['sites'],
                     'label_swap_site_check': 'required_for_DAS', 'localization_sha256': value['localization_sha256'],
                     'routing_sha256': file_hash(output/'step05.json')}
            if site_path.exists() and read_json(site_path) != sites:
                raise Blocked('Frozen site inventory changed')
            if not site_path.exists():
                write_json(site_path, sites)
            if pre_freeze:
                return {'decision': branch['decision'], 'branch': branch['branch'],
                        'sites': site_path.relative_to(root).as_posix()}
            rel = lambda p: p.relative_to(root).as_posix()
            inputs = [rel(output/file) for file in ('step04.json', 'step05.json', 'run-config.json')]
            inputs.append(config['target_receipt'])
            extras = read_json(output/'step04.json')['result'].get('exploratory_sites_sha256')
            if extras:
                exploratory_path = output/'step04-exploratory-sites.json'
                if file_hash(exploratory_path) != extras:
                    raise Blocked('Exploratory site report changed after localization')
                inputs.append(rel(exploratory_path))
            return produce_transition(root, gate='HUMAN-3', model=model, inputs=inputs,
                                      outputs=[rel(site_path)], gate_reports=[rel(local_path), rel(path)],
                                      evaluation=branch, run_directory=output, run_id=value['identity_sha256'],
                                      predecessor='decisions/HUMAN-2.json', expansion_freeze=expansion)
    record_stop(reports_root, root, model, name, path, pre_freeze)
    return {'decision': 'UNRESOLVED', 'report': path.relative_to(root).as_posix(),
            'completed': bool(pre_freeze and step == 4 and value.get('continuation_authority'))}


def record_stop(reports_root, root, model, name, path, pre_freeze):
    stop = (reports_root/'stops' if pre_freeze else root/'decisions')/f'NOGO-{name}.{model}.yaml'
    if not stop.exists():
        import yaml
        atomic_bytes(stop, yaml.safe_dump({'gate_id': name, 'model': model, 'decision': 'STOP',
                                          'reason': 'Unresolved Job 2 evidence', 'report': path.relative_to(root).as_posix()}).encode())

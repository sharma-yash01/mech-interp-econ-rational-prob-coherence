"""Train-only DEF-10 baseline and DEF-16 value readouts."""
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, source_hash
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.storage import single_writer
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.stage2a.step7 import immutable_json


ROLES = ('position_baseline', 'value_readout_a_first', 'value_readout_a_second')


def listing_role(sign):
    if sign not in {-1, 1}:
        raise Blocked('Invalid listing position')
    return ROLES[1] if sign == 1 else ROLES[2]


def project(live, row, site, rotation):
    with torch.no_grad():
        values = live.capture(row, site).float()
        # A single rotation is shared over the span. Keep scale independent of span length.
        coordinates = rotation.rotate_layer(values)
        return coordinates.mean(dim=1).squeeze(0).cpu().numpy()


def fit_rows(rows, settings):
    if not rows or any(row['split'] != 'train' for row in rows):
        raise Blocked('Stage 2a readouts accept train rows only')
    if len({row['id'] for row in rows}) != len(rows):
        raise Blocked('Train readouts require unique prompts')
    baseline, result = {}, {}
    for sign in (1, -1):
        selected = [row for row in rows if row['a_first_sign'] == sign]
        groups = [row['cluster_id'] for row in selected]
        if len(set(groups)) < settings['inner_folds']:
            raise Blocked('Readout needs the declared number of train dependency clusters by position')
        x = np.asarray([row['projection'] for row in selected])
        y = np.asarray([row['value'] for row in selected])
        gaps = np.asarray([row['gap'] for row in selected])
        if not all(np.isfinite(item).all() for item in (x, y, gaps)):
            raise Blocked('Nonfinite train readout input')
        search = GridSearchCV(make_pipeline(StandardScaler(), Ridge()),
                              {'ridge__alpha': settings['alpha_grid']},
                              cv=GroupKFold(n_splits=settings['inner_folds']),
                              scoring='neg_mean_squared_error', error_score='raise')
        search.fit(x, y, groups=groups)
        scaler = search.best_estimator_.named_steps['standardscaler']
        estimator = search.best_estimator_.named_steps['ridge']
        baseline[str(sign)] = float(gaps.mean())
        result[listing_role(sign)] = {
            'center': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(),
            'weights': estimator.coef_.tolist(), 'intercept': float(estimator.intercept_),
            'alpha': float(estimator.alpha), 'a_first_sign': sign,
            'train_clusters': len(set(groups)), 'train_ids_sha256': digest(sorted(row['id'] for row in selected)),
        }
    result['position_baseline'] = {'mean_gap_by_listing_position': baseline}
    return result


def decode(fitted, features):
    center, scale, weights = [np.asarray(fitted[key]) for key in ('center', 'scale', 'weights')]
    if features.shape != weights.shape:
        raise Blocked('Value readout projection dimensions changed')
    return float(((features-center)/scale) @ weights + fitted['intercept'])


def load_records(root, refs, model, winner_sha, rotation_sha):
    if set(refs) != set(ROLES):
        raise Blocked('Bind the train position baseline and both listing-position readouts')
    payloads = {}
    for role, ref in refs.items():
        path = safe_path(root, ref['path'])
        if file_hash(path) != ref['sha256']:
            raise Blocked(f'Train readout receipt changed: {role}')
        record = read_json(path)
        if (record.get('role'), record.get('fit_split'), record.get('model'),
                record.get('winner_sha256'), record.get('rotation_sha256')) != (
                role, 'train', model, winner_sha, rotation_sha):
            raise Blocked('Readouts must bind this train split, model, winner and rotation')
        files = record.get('files', {})
        if len(files) != 1:
            raise Blocked('Readout must bind its fitted payload')
        configuration = record.get('run_config', {})
        config_path = safe_path(root, configuration.get('path', ''))
        if file_hash(config_path) != configuration.get('sha256'):
            raise Blocked('Train readout configuration changed')
        resolved = read_json(config_path)
        if any(resolved.get(key) != record.get(key) for key in
               ('model', 'fit_split', 'winner_sha256', 'rotation_sha256', 'train_ids_sha256')):
            raise Blocked('Train readout payload differs from the sealed run configuration')
        (name, sha), = files.items()
        payload = safe_path(root, name)
        if file_hash(payload) != sha:
            raise Blocked('Train readout payload changed')
        payloads[role] = read_json(payload)
    return payloads


def prepare(root, config, output):
    from econ_interp.shared.config import StimuliConfig, load
    from econ_interp.shared.config_data import parse_data
    from econ_interp.shared.guards import execution_scope, no_go
    from econ_interp.shared.models.adapters import load_model, load_tokenizer, tokenize
    from econ_interp.stage0.gate_scope import bound_gate
    from econ_mechanistic.shared import study_job2
    from econ_mechanistic.shared.interventions import LiveInterventions
    from econ_mechanistic.shared.study_confirmation import descriptor
    from econ_mechanistic.shared.study_job3 import _fits, _runtime
    from econ_mechanistic.shared.study_job3_reports import validate_winner
    from econ_mechanistic.shared.study_stage2a import methods
    from econ_mechanistic.stage2a.replay import load_rotation

    root, output = Path(root).resolve(), Path(output).resolve()
    if set(config) != {'job2'}:
        raise Blocked('Train readout preparation takes only the frozen Job 2 configuration')
    sub = parse_data(safe_path(root, config['job2']).read_bytes())
    model = sub['model']
    if output != root/'artifacts/job3'/model/'train-readouts':
        raise Blocked('Use the model-specific train-readouts output')
    with execution_scope('job3.step10', model), single_writer(output/'.stage2a.lock'):
        no_go(root)
        entry, spec, _, parity = study_job2.admission(root, sub, step=7)
        _runtime(sub, parity)
        winner_path, winner, _ = validate_winner(root, model)
        freeze = root/'prereg/frozen.json'
        if winner['freeze_sha256'] != file_hash(freeze):
            raise Blocked('Train readout winner is outside the cohort freeze')
        files = read_json(freeze)['files']
        assignments = descriptor(root, winner['split_manifest'], files)['assignments']
        clusters = descriptor(root, sub['clusters'], files)
        certainty, cert = bound_gate(root, model, 'C2.certainty')
        fits, fit_paths = _fits(root, model, entry['target_branch'], risky_only=cert['risky_only'],
                                certainty_hash=certainty.inputs_sha256)
        if any(files.get(str(path.relative_to(root))) != file_hash(path) for path in fit_paths):
            raise Blocked('Readout behavioral fits differ from the freeze')
        tokenizer = load_tokenizer(spec)
        lm, _ = load_model(spec, sub['device'], tokenizer=tokenizer)

        def allow(row):
            if row['split'] != 'train' or assignments.get(row['problem_id']) != 'train':
                raise Blocked('Train readout forward requires an assigned train prompt')

        live = LiveInterventions(lm, spec.revision, authorize=allow)
        chosen = winner['replay']['winner']
        site = Site(**chosen['job']['site'])
        rotation_sha = chosen['rotation_sha256']
        rotation = load_rotation(root, spec, sub['device'], rotation_sha, chosen)
        gates = parse_data((root/'config/gates.yaml').read_bytes())
        policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
        methods(policy)
        analysis = policy['analysis']
        templates = load(root/'config/stimuli.yaml', StimuliConfig)
        if gates['primary_analysis']['template'] not in {t.id for t in templates.templates}:
            raise Blocked('Unknown primary template for train readouts')
        comparator = fits[entry['target_branch']]
        rows = []
        for folder in (sub['stimuli'], sub['swapped_stimuli']):
            manifest = descriptor(root, f'{folder}/design_manifest.json', files)
            for part in manifest['prompt_files']:
                path = safe_path(root, f'{folder}/{part}')
                if file_hash(path) != manifest['files'][part]:
                    raise Blocked('Train formal stimulus file changed')
                for prompt in read_json(path):
                    problem = prompt['problem_id']
                    if (assignments.get(problem) != 'train' or prompt['family'] != 'gain' or prompt['formal']['kind'] != 'choice'
                            or prompt['template'] != gates['primary_analysis']['template']
                            or prompt['frame'] != gates['primary_analysis']['frame']):
                        continue
                    if set(prompt['label_roles']) != {'a', 'b'}:
                        raise Blocked('Train readout requires a binary choice prompt')
                    roles = prompt['label_roles']
                    a, b = (prompt['formal']['options'][roles.index(role)] for role in ('a', 'b'))
                    if cert['risky_only'] and len(b['outcomes']) == 1:
                        continue
                    row = tokenize(tokenizer, prompt, spec, assistant_prefill=None)
                    row.update(split='train', problem_id=problem, model_revision=spec.revision)
                    row['label_ids'] = [row['label_ids'][roles.index(role)] for role in ('a', 'b')]
                    presentation = 1 if prompt['listing_order'][0] == 'a' else -1
                    rows.append((prompt['id'], row, presentation, a))
        rank = chosen['job']['rank']
        from econ_mechanistic.shared.interventions import positions

        working = max((len(positions(row, site.role)) for _, row, _, _ in rows), default=0)*spec.d_model*4
        estimate = len(rows)*rank*4 + working
        train_ids_sha = digest(sorted(item[0] for item in rows))
        run_config = output/'run-config.json'
        immutable_json(run_config, {'model': model, 'model_revision': spec.revision,
                        'tokenizer_revision': spec.tokenizer_revision, 'git_commit': git_revision(root),
                        'source_sha256': source_hash(), 'freeze_sha256': file_hash(freeze), 'fit_split': 'train',
                        'job2_sha256': file_hash(safe_path(root, config['job2'])), 'train_ids_sha256': train_ids_sha,
                        'winner_sha256': file_hash(winner_path), 'rotation_sha256': rotation_sha,
                        'ridge_grid': analysis['probes']['alpha_grid'], 'inner_folds': analysis['probes']['inner_folds']})
        print(f'Stage 2a train projection cache estimate: {estimate} bytes', flush=True)
        immutable_json(output/'capture-estimate.json', {'bytes': estimate, 'rows': len(rows),
                        'train_ids_sha256': train_ids_sha, 'rotation_sha256': rotation_sha})
        train = []
        for identifier, row, sign, a in rows:
            train.append({'id': identifier, 'split': 'train', 'a_first_sign': sign,
                          'cluster_id': clusters[row['problem_id']], 'gap': float(live.baseline(row)['gap']),
                          'projection': project(live, row, site, rotation).tolist(),
                          'value': float(value(Lottery.from_dict(a), comparator['spec']['family'], comparator['params']))})
        fitted = fit_rows(train, analysis['probes'])
        winner_sha = file_hash(winner_path)
        refs = {}
        for role, result in fitted.items():
            path = output/f'{role}.payload.json'
            immutable_json(path, result)
            record = output/f'{role}.json'
            immutable_json(record, {'role': role, 'fit_split': 'train', 'model': model, 'winner_sha256': winner_sha,
                                    'rotation_sha256': rotation_sha,
                                    'train_ids_sha256': train_ids_sha,
                                    'run_config': {'path': str(run_config.relative_to(root)), 'sha256': file_hash(run_config)},
                                    'files': {str(path.relative_to(root)): file_hash(path)}})
            refs[role] = {'path': str(record.relative_to(root)), 'sha256': file_hash(record)}
        result = {'readouts': refs}
        if rank == 1 and 'utility' in fits:
            from scipy.stats import spearmanr
            rho = spearmanr([r['projection'][0] for r in train], [r['value'] for r in train]).statistic
            if not np.isfinite(rho) or rho == 0:
                raise Blocked('Train rank-1 utility polarity is undefined')
            calibration = output/'rank1-polarity.json'
            immutable_json(calibration, {'split': 'train', 'rotation_sha256': rotation_sha,
                                         'polarity': 1 if rho > 0 else -1})
            result['rank1_polarity'] = {'path': str(calibration.relative_to(root)), 'sha256': file_hash(calibration)}
        immutable_json(output/'stage2a-readouts.json', result)
        return result

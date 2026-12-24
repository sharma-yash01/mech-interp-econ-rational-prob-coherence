"""Declarative combined-job graph. Planning never authorizes measurements."""
from dataclasses import asdict, dataclass
from typing import Literal

from econ_interp.shared.io import digest


@dataclass(frozen=True)
class Task:
    id: str
    operation: str
    model: str | None
    queue: Literal['gpu', 'cpu', 'io']
    dependencies: tuple[str, ...]
    splits: tuple[str, ...] = ()
    checkpoint: str | None = None
    retry: Literal['idempotent', 'confirmation'] = 'idempotent'
    priority: int = 0
    advisory: bool = False

    def record(self):
        return asdict(self)


def validate(tasks):
    by_id = {t.id: t for t in tasks}
    if len(by_id) != len(tasks):
        raise ValueError('Duplicate task identity')
    visited, active = set(), set()

    def walk(name):
        if name not in by_id:
            raise ValueError('Unknown dependency: ' + name)
        if name in active:
            raise ValueError('Dependency cycle: ' + name)
        if name in visited:
            return
        active.add(name)
        task = by_id[name]
        if task.queue not in {'cpu', 'gpu', 'io'}:
            raise ValueError('Unknown task queue')
        if 'test' in task.splits and task.checkpoint != 'HUMAN-4':
            raise ValueError('Test tasks require HUMAN-4')
        if 'test' in task.splits and task.retry != 'confirmation':
            raise ValueError('Test tasks cannot use ordinary retry')
        for dep in task.dependencies:
            walk(dep)
        active.remove(name)
        visited.add(name)
    for task in tasks:
        walk(task.id)
    return tasks


def build(policy):
    """Expand all six models; eligibility is evaluated later, never guessed here."""
    coverage = policy['coverage']
    models = coverage['models']
    if len(models) != 6 or len(set(models)) != 6:
        raise ValueError('Combined study requires the six distinct roster models')
    primary = coverage['main_primary_candidate']
    if primary not in models:
        raise ValueError('Primary missing from roster')
    tasks = []

    def add(name, op, queue, deps, model=None, splits=(), checkpoint=None, retry='idempotent', advisory=False):
        priority = 0 if model is None or model == primary else (
            1 if model in coverage['cross_family_replication_candidates'] else 2)
        tasks.append(Task(name, op, model, queue, tuple(deps), tuple(splits), checkpoint, retry, priority, advisory))
        return name

    acceptance = add('cohort/target', 'target_acceptance', 'gpu', [], advisory=True)
    synthetic = add('cohort/synthetic', 'synthetic_acceptance', 'cpu', [])
    benchmark = add('cohort/benchmark', 'benchmark', 'gpu', [acceptance], splits=['pilot'], advisory=True)
    add('cohort/HUMAN-1', 'benchmark_transition', 'cpu', [benchmark], advisory=True)
    closures = []
    for model in models:
        def node(suffix, op, queue, deps, **kw):
            return add(model + '/' + suffix, op, queue, deps, model=model, **kw)
        pilot = node('pilot', 'collect_pilot', 'gpu', [], splits=['pilot'])
        pilot_mass = node('pilot-valid-mass', 'valid_mass', 'cpu', [pilot], splits=['pilot'])
        fit = node('fit', 'fit_pilot', 'cpu', [pilot, pilot_mass], splits=['pilot'])
        profile = node('profile', 'collect_profile', 'gpu', [pilot], splits=['profile'])
        profile_eval = node('profile-evaluate', 'evaluate_profile', 'cpu', [profile, synthetic], splits=['profile'])
        split = node('split', 'construct_split', 'cpu', [fit])
        pairs = node('pairs', 'construct_pairs', 'cpu', [fit, split])
        confounds = node('confounds', 'evaluate_confounds', 'cpu', [pairs])
        behavior = node('train-validation', 'collect_train_validation', 'gpu', [pairs, confounds], splits=['train', 'validation'])
        refit = node('train-fit', 'fit_train', 'cpu', [fit, behavior], splits=['pilot', 'train'])
        certainty = node('certainty', 'evaluate_certainty', 'cpu', [behavior], splits=['train', 'validation'])
        mass = node('valid-mass', 'valid_mass', 'cpu', [behavior], splits=['train', 'validation'])
        mixture = node('mixture', 'evaluate_mixture', 'cpu', [refit, behavior], splits=['pilot', 'validation'])
        evaluation = node('evaluate', 'evaluate_behavior', 'cpu', [refit, certainty, mass], splits=['validation'])
        joint = node('joint', 'collect_joint', 'gpu', [pilot, profile, behavior], splits=['pilot', 'profile', 'train', 'validation'], advisory=True)
        node('joint-analysis', 'analyze_joint', 'cpu', [joint], splits=['pilot', 'profile', 'train', 'validation'], advisory=True)
        power = node('power', 'power', 'cpu', [evaluation, pairs], splits=['pilot', 'train', 'validation'])
        closures.append(node('stage0', 'stage0_closure', 'cpu', [evaluation, mixture, profile_eval, power, confounds]))
    add('cohort/HUMAN-2', 'cohort_freeze', 'cpu', closures)
    completed = []
    for model in models:
        def node(suffix, op, queue, deps, **kw):
            return add(model + '/' + suffix, op, queue, deps, model=model, **kw)
        local = node('localize', 'localize', 'gpu', closures, splits=['train'], checkpoint='HUMAN-2')
        route = node('route', 'route', 'gpu', [local], splits=['train'], checkpoint='HUMAN-2')
        site = node('HUMAN-3', 'site_transition', 'cpu', [route], checkpoint='HUMAN-2')
        capture = node('capture', 'capture', 'gpu', [site], splits=['train', 'validation'], checkpoint='HUMAN-3')
        probe = node('probe', 'probe', 'cpu', [capture], splits=['train', 'validation'], checkpoint='HUMAN-3')
        das = node('das', 'das', 'gpu', [site], splits=['train', 'validation'], checkpoint='HUMAN-3')
        winner = node('HUMAN-4', 'winner_transition', 'cpu', [das], checkpoint='HUMAN-3')
        floor = node('floor', 'confirmation_floor', 'gpu', [winner], splits=['test'], checkpoint='HUMAN-4', retry='confirmation')
        floor_gate = node('floor-gate', 'floor_gate', 'cpu', [floor], checkpoint='HUMAN-4')
        confirm = node('confirmation', 'confirmation', 'gpu', [floor_gate], splits=['test'], checkpoint='HUMAN-4', retry='confirmation')
        cells = node('cells', 'cells_cues', 'gpu', [confirm], splits=['test'], checkpoint='HUMAN-4', retry='confirmation')
        necessity = node('necessity', 'necessity', 'gpu', [confirm], splits=['test'], checkpoint='HUMAN-4', retry='confirmation')
        degradation = node('degradation', 'degradation', 'gpu', [cells, necessity], checkpoint='HUMAN-4')
        report = node('stage2a', 'causal_report', 'cpu', [probe, cells, necessity, degradation], checkpoint='HUMAN-4')
        completed.append(report)
        node('transfer', 'transfer', 'gpu', [report], splits=['test'], checkpoint='HUMAN-4', retry='confirmation', advisory=True)
        if model == primary:
            screen = node('circuit-entry', 'circuit_screen', 'gpu', [report], splits=['train', 'validation'], checkpoint='HUMAN-4', advisory=True)
            entry = node('HUMAN-5', 'circuit_transition', 'cpu', [screen], checkpoint='HUMAN-4', advisory=True)
            path = node('paths', 'path_patch', 'gpu', [entry], splits=['train', 'validation'], checkpoint='HUMAN-5', advisory=True)
            circuit = node('circuit', 'circuit_validate', 'gpu', [path], splits=['train', 'validation'], checkpoint='HUMAN-5', advisory=True)
            sae = node('sae', 'sae', 'gpu', [entry], splits=['train'], checkpoint='HUMAN-5', advisory=True)
            node('circuit-report', 'circuit_report', 'cpu', [circuit, sae], checkpoint='HUMAN-5', advisory=True)
    replication = add('cohort/replication', 'replication_report', 'cpu', completed)
    add('cohort/completeness', 'completion_report', 'cpu', [replication])
    # Artifact publication belongs to each task's commit, not a delayed final upload.
    return validate(tasks)


def manifest(tasks, snapshot_hash):
    records = [t.record() for t in validate(tasks)]
    return {'schema_version': 1, 'snapshot_sha256': snapshot_hash,
            'tasks': records, 'graph_sha256': digest(records)}


def select(tasks, *, task_ids=(), operations=(), prerequisites=False):
    """Select execution scope without changing the immutable full graph identity."""
    by_id = {t.id: t for t in validate(tasks)}
    unknown = set(task_ids) - by_id.keys()
    unknown_ops = set(operations) - {t.operation for t in tasks}
    if unknown or unknown_ops:
        raise ValueError('Unknown task/operation: ' + str(sorted(unknown | unknown_ops)))
    selected = set(task_ids) | {t.id for t in tasks if t.operation in operations}
    if not task_ids and not operations:
        selected = set(by_id)
    def include(name):
        for dep in by_id[name].dependencies:
            if dep not in selected:
                selected.add(dep)
                include(dep)
    if prerequisites:
        for name in list(selected):
            include(name)
    return selected

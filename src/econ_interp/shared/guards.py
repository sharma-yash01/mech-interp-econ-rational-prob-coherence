# Wiring: Enforces signed decisions, source/freeze integrity and split/stage eligibility before
# collection, caching or analysis. Called by scripts/run_sweep.py, econ_interp.shared.adaptive, among other
# consumers.
from pathlib import Path
from contextvars import ContextVar
from contextlib import contextmanager
import yaml
from econ_interp.shared.io import file_hash, read_json


class Blocked(RuntimeError):
    pass


class FitFailure(Blocked):
    """Numerical failure with retained attempts, never a rival's scientific loss."""
    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence

    def __reduce__(self):
        return type(self), (str(self), self.evidence)


_SCOPE = ContextVar('scientific_operation_scope', default=None)


C7_CONTINUATION = 'decisions/USER-2026-12-29-pair-supply-and-c7-continuation.yaml'
C7_UNRESOLVED = 'causal_headline_unresolved'


def c7_continuation(root):
    """Models that D73 lets continue after a C7 failure; none without the recorded amendment."""
    path = Path(root)/C7_CONTINUATION
    if not path.is_file():
        return frozenset()
    rule = ((yaml.safe_load(path.read_text()) or {}).get('instructions') or {}).get('D73_c7_continuation') or {}
    if rule.get('on_c7_fail') != 'continue_with_causal_headline_unresolved' or not rule.get('models'):
        raise Blocked('Invalid C7 continuation authority')
    return frozenset(rule['models'])


FOUR_JOB_RUN = 'decisions/USER-2026-12-31-four-job-run.yaml'


def secondary_continuation(root):
    """R9 lets secondary targets have their sealed test after a C1 stop. The stop and main result stay."""
    path = Path(root)/FOUR_JOB_RUN
    if not path.is_file():
        return False
    rule = ((yaml.safe_load(path.read_text()) or {}).get('instructions') or {}).get('R9_secondary_confirmation') or {}
    return rule.get('decision') == 'approved' and rule.get('primary_report') == 'unchanged'


@contextmanager
def execution_scope(operation, model=None):
    token = _SCOPE.set((operation, model))
    try:
        yield
    finally:
        _SCOPE.reset(token)


def no_go(root):
    """A signed human RESUME in the stop record, or the recorded D73 amendment for C7, can reopen a branch."""
    scope = _SCOPE.get()
    for path in sorted((Path(root)/"decisions").glob("NOGO-*.yaml")):
        record=yaml.safe_load(path.read_text()) or {}
        if record.get("decision")!="RESUME" or not record.get("signed_by") or not record.get("signed_at"):
            # A later-stage stop for one model cannot block its Stage 0 checkpoints.
            if (scope and record.get('gate_id') == 'C4.floor' and record.get('model')
                    and path.name == f"NOGO-C4.floor.{record['model']}.yaml"
                    and set(record.get('affected', ())) == {'job3.step09', 'job3.step10'}
                    and (scope[0] not in record['affected'] or scope[1] not in {None, record['model']})):
                continue
            step7_stop = record.get('gate_id') in {'C1.winner', 'C1.permuted'}
            later_model_stop = ((step7_stop or record.get('gate_id') in {'C3.confounds', 'C2.localization', 'C2.routing'})
                                and record.get('model')
                                and path.name == f"NOGO-{record['gate_id']}.{record['model']}.yaml")
            # D73 continues these models with an unresolved causal headline; the stop stays on file.
            if (record.get('gate_id') == 'C7' and record.get('model') and path.name == f"NOGO-C7.{record['model']}.yaml"
                    and record['model'] in c7_continuation(root)):
                continue
            if later_model_stop and scope and scope[0] in {'HUMAN-1', 'HUMAN-2'}:
                continue
            if (step7_stop and later_model_stop and scope and scope == ('job3.secondary', record['model'])
                    and secondary_continuation(root)):
                continue
            if step7_stop and later_model_stop and scope and scope[0] in {'HUMAN-3', 'job2.step04', 'job2.step05', 'job2.step06'}:
                continue
            if (scope and scope[1] and record.get("gate_id") in {"C3", "C3.confounds", "C7", "C2.localization", "C2.routing", "C1.winner", "C1.permuted"} and
                    record.get("model") and scope[1] != record["model"] and
                    path.name == f'NOGO-{record["gate_id"]}.{record["model"]}.yaml'):
                continue
            # Only this recorded, explicit scope is currently mapped. Unknown
            # stop scopes and legacy records remain globally blocking.
            independent = {'behavior.pilot-fit', 'behavior.train-fit', 'behavior.evaluate', 'behavior.recovery',
                           'behavior.valid-mass', 'behavior.certainty', 'behavior.mixture',
                           'pairs.split', 'pairs.build', 'pairs.certainty-build', 'pairs.confounds',
                           'freeze.power', 'benchmark.run', 'benchmark.prepare', 'benchmark.certify',
                           'benchmark.budget', 'benchmark.smoke', 'environment.lock',
                           'pilot-inference', 'train-validation-inference'}
            if step7_stop and later_model_stop and scope and scope[0] in independent:
                continue
            if (scope and scope[0] in independent and record.get('gate_id') == 'profile.power'
                    and set(record.get('affected', [])) == {'profile_scoring', 'coherence_prerequisite', 'cohort_freeze'}):
                continue
            raise Blocked(f"Unresolved stop record: {path.name}")


def verify_sources(root):
    root=Path(root).resolve()
    manifest=read_json(root/"config/source_manifest.json")
    for local,entry in manifest.items():
        path=(root/local).resolve()
        if not path.is_relative_to(root):
            raise Blocked(f"Study source must be inside the standalone package: {local}")
        if not path.is_file():
            raise Blocked(f"Required study source is unavailable: {local}")
        if file_hash(path)!=entry["sha256"]:
            raise Blocked(f"Source snapshot changed: {local}")
        # Origin fields record authoring provenance only. Execution verifies the
        # reviewed local snapshot and never reads outside the deployed package.


def decision(root, gate, model=None):
    if gate == "HUMAN-0":
        raise Blocked("HUMAN-0.yaml is retired; use src/econ_interp/shared/config.py execution settings and stage0_requirements")
    with execution_scope(gate, model):
        no_go(root)
    # New evidence-bound records retain HUMAN-X names and are accepted only
    # after complete validation. Legacy signed approvals remain supported.
    policy_name = gate + ('.'+model if model else '') + '.json'
    policy_path = Path(root)/'decisions'/policy_name
    if policy_path.exists():
        from econ_mechanistic.shared.policy import validate_transition
        return validate_transition(root, read_json(policy_path), gate=gate, model=model)
    path = Path(root)/"decisions"/(gate+".yaml")
    if not path.exists():
        raise Blocked(f"Missing signed {path}")
    d = yaml.safe_load(path.read_text())
    if not isinstance(d, dict) or d.get("gate_id") != gate or d.get("decision") != "APPROVE" or not d.get("signed_by") or not d.get("signed_at"):
        raise Blocked(f"Unsigned or unapproved {gate}")
    return d


def frozen(root):
    root = Path(root).resolve()
    p = root/"prereg/frozen.json"
    if not p.exists():
        return False
    entries = read_json(p).get("files", {})
    if "config/gates.yaml" not in entries:
        raise Blocked("Freeze manifest omits gates.yaml")
    for name, expected in entries.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or file_hash(path) != expected:
            raise Blocked(f"Frozen input mismatch: {name}")
    # The frozen source manifest binds the package's reviewed contract snapshots.
    if "config/source_manifest.json" in entries:
        verify_sources(root)
    return True


def eligible(records, phase, split_manifest=None):
    allowed = {"pilot-inference": {"pilot"}, "profile-inference": {"profile"}, "train-validation-inference": {"train", "validation"}}[phase]
    manifest = read_json(split_manifest) if split_manifest else None
    if phase == "train-validation-inference" and not manifest:
        raise Blocked("Train/validation collection requires a split manifest")
    for r in records:
        split = r["split"]
        if manifest:
            assigned = manifest["assignments"].get(r["problem_id"])
            if assigned is None or (split != "unassigned" and split != assigned):
                raise Blocked("Missing or inconsistent split assignment")
            split = assigned
        if split not in allowed:
            raise Blocked(f"{phase} cannot evaluate {r['id']} in {split}")
        yield {**r, "split": split}


def archive_permission(root, records, fixture=False, *, collection_phase=None, sequestered=False):
    if fixture:
        if any(r["split"] != "fixture" for r in records):
            raise Blocked("Fixture capture cannot include study records")
        return
    if collection_phase is not None:
        # v1.2 explicitly permits eligible behavioral recording before freeze.
        # This branch authorizes storage/apparatus validation, never selection
        # of mechanistic sites or scientific internal analysis.
        allowed={"pilot-inference":{"pilot"},"profile-inference":{"profile"},
                 "train-validation-inference":{"train","validation"}}
        if collection_phase not in allowed or sequestered is not True:
            raise Blocked("Early archives require an eligible collection phase and sequestering")
        if not records or any(r["split"] not in allowed[collection_phase] for r in records):
            raise Blocked("Early archive contains an ineligible split")
        return
    # Later-stage capture is limited to eligible development observations.
    if any(r["split"] not in {"train", "validation"} or r["family"] not in {"gain"} for r in records):
        raise Blocked("Only eligible gain-domain train/validation records may be archived")

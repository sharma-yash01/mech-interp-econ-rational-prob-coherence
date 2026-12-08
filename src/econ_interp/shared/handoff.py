# Wiring: Validates portable collection envelopes and exports exploratory score/position/archive
# joins for later consumers. Called by econ_interp.shared.collection.
"""Portable collection handoff envelope; never authorizes internal analysis.

File integrity and declared coverage are checked here. Tensor reconstruction,
token replay and economic acceptance require their own evidence; a valid envelope
must not be reported as platform/scientific acceptance.
"""
from econ_interp.shared.intact import entries as archive_entries
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import Field, model_validator

from econ_interp.shared.config import Strict
from econ_interp.shared.io import digest, file_hash, read_json, write_json


def archive_location(output,row_id,condition):
    """Resolve canonical or fleet-sharded archives without assuming one directory."""
    output=Path(output).resolve();path=output/'fleet-archives.json'
    if not path.exists():
        return output/'residuals' if condition=='independent' else output/'recordings'/row_id
    from econ_interp.shared.storage import contained
    run=read_json(output/'resolved_config.json');relative=Path(run['output_path'])
    if relative.is_absolute() or '..' in relative.parts:raise ValueError('Invalid canonical fleet output')
    project=output.parents[len(relative.parts)-1]
    if contained(project,relative.as_posix())!=output:raise ValueError('Fleet output root mismatch')
    return contained(project,read_json(path)[row_id])


class Artifact(Strict):
    object: dict | None = None
    archive_root: str | None = None
    path: str
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size_bytes: int = Field(ge=0)
    role: Literal["resolved_config", "provenance", "model", "design", "splits",
                  "transcripts", "scores", "positions", "behavioral_fits",
                  "recording_index", "tensor_shard", "decisions", "freeze"]

    @model_validator(mode="after")
    def portable_path(self):
        path = PurePosixPath(self.path)
        if (not self.path or path.is_absolute() or ".." in path.parts
                or "\\" in self.path or path.as_posix() != self.path
                or self.path == "." or ":" in self.path):
            raise ValueError("Artifact paths must be normalized relative POSIX paths")
        return self


class RecordingSite(Strict):
    name: str = Field(min_length=1)
    component: str = Field(min_length=1)
    layer: int | None = Field(ge=0)
    hook: str = Field(min_length=1)
    operation: str = Field(min_length=1)
    normalization: str = Field(min_length=1)
    scaling: str = Field(min_length=1)
    compute_dtype: Literal["bfloat16", "float16", "float32"]
    storage_dtype: Literal["bfloat16", "float16", "float32"]
    aliases: list[str]


class HandoffManifest(Strict):
    schema_version: Literal[1, 2]
    kind: Literal["y1.collection_handoff"]
    run_identity: str = Field(pattern=r"^[a-f0-9]{64}$")
    model_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    tokenizer_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    condition: Literal["independent", "joint"]
    analysis: Literal["primary", "secondary", "exploratory"]
    phase: Literal["pilot-inference", "profile-inference", "train-validation-inference"]
    # Whole dependency units, not just a count of successfully scored prompts.
    expected_units: list[str]
    completed_units: list[str]
    unit_splits: dict[str, Literal["pilot", "profile", "train", "validation"]]
    status: Literal["partial", "complete"]
    requested_components: list[str]
    captured_components: list[str]
    requested_trajectories: list[str]
    captured_trajectories: list[str]
    sites: list[RecordingSite]
    behavioral_fits: Literal["included", "pending", "unavailable"]
    early_archives_sequestered: Literal[True]
    artifacts: list[Artifact]

    @model_validator(mode="after")
    def coverage(self):
        for name in ("expected_units", "completed_units", "requested_components",
                     "captured_components", "requested_trajectories", "captured_trajectories"):
            values = getattr(self, name)
            if len(values) != len(set(values)) or any(not v.strip() for v in values):
                raise ValueError(f"Empty or duplicate identifier in {name}")
        if not self.expected_units or set(self.unit_splits) != set(self.expected_units):
            raise ValueError("Every expected unit needs exactly one split assignment")
        allowed = {"pilot-inference": {"pilot"}, "profile-inference": {"profile"},
                   "train-validation-inference": {"train", "validation"}}[self.phase]
        if not set(self.unit_splits.values()) <= allowed:
            raise ValueError("Handoff includes a split outside its eligible phase")
        for requested, completed in ((self.expected_units, self.completed_units),
                                     (self.requested_components, self.captured_components),
                                     (self.requested_trajectories, self.captured_trajectories)):
            if not set(completed) <= set(requested):
                raise ValueError("Undeclared completed unit/component/trajectory")
            if self.status == "complete" and set(completed) != set(requested):
                raise ValueError("Incomplete coverage cannot be declared complete")
        if self.condition == "joint" and self.analysis == "primary":
            raise ValueError("Joint results cannot be primary evidence")
        if self.schema_version == 1 and any(a.object for a in self.artifacts):
            raise ValueError("Remote artifacts require handoff schema 2")
        paths = [a.path for a in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate artifact path")
        roles = {a.role for a in self.artifacts}
        required = {"resolved_config", "provenance", "model", "design", "splits",
                    "transcripts", "scores", "positions"}
        if not required <= roles:
            raise ValueError(f"Missing handoff artifacts: {sorted(required-roles)}")
        if (self.behavioral_fits == "included") != ("behavioral_fits" in roles):
            raise ValueError("Behavioral fit status disagrees with artifacts")
        if bool(self.requested_components) != bool(self.requested_trajectories):
            raise ValueError("Recording requires both components and trajectories")
        site_names = [s.name for s in self.sites]
        aliases = [alias for s in self.sites for alias in s.aliases]
        if len(set(site_names+aliases)) != len(site_names+aliases):
            raise ValueError("Ambiguous recording site/alias names")
        if {s.component for s in self.sites} != set(self.captured_components):
            raise ValueError("Captured components require exact operation metadata")
        if self.captured_components and not {"recording_index", "tensor_shard"} <= roles:
            raise ValueError("Captured components require an index and tensor shards")
        if not self.captured_components and {"recording_index", "tensor_shard"} & roles:
            raise ValueError("Undeclared recording artifacts")
        return self


def verify_handoff(root, manifest):
    root = Path(root).resolve()
    if not isinstance(manifest, HandoffManifest):
        manifest = HandoffManifest.model_validate(manifest, strict=True)
    for artifact in manifest.artifacts:
        if artifact.object is not None:
            from econ_interp.shared.storage import contained,verify_object
            if not artifact.archive_root: raise ValueError('Remote artifact requires archive root')
            archive=contained(root,artifact.archive_root)
            path=contained(root,artifact.path)
            if not path.is_relative_to(archive): raise ValueError('Object outside archive')
            verify_object(archive,{'file':str(path.relative_to(archive)), 'sha256':artifact.sha256,
                                   'size_bytes':artifact.size_bytes,'object':artifact.object})
            continue
        path = (root/artifact.path).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or escaping artifact: {artifact.path}")
        if path.stat().st_size != artifact.size_bytes or file_hash(path) != artifact.sha256:
            raise ValueError(f"Artifact integrity mismatch: {artifact.path}")
    return {"status": "INTEGRITY_VERIFIED", "schema_version": manifest.schema_version,
            "manifest_sha256": digest(manifest.model_dump(mode="json")),
            "collection_status": manifest.status, "analysis_authorized": False}


def write_handoff(root, manifest):
    """Commit only a verified envelope; existing handoffs are immutable."""
    manifest = HandoffManifest.model_validate(manifest, strict=True)
    result = verify_handoff(root, manifest)
    path = Path(root)/"handoff.json"
    value = manifest.model_dump(mode="json")
    if any(a.path == "handoff.json" for a in manifest.artifacts):
        raise ValueError("Handoff manifest cannot include itself")
    if path.exists() and read_json(path) != value:
        raise ValueError("Refusing to replace an existing handoff")
    write_json(path, value)
    return result


def export_exploratory_run(output, run, model_config, identity, rows, score_files, session=None):
    """Package completed exploratory records; no feature analysis or gate claims."""
    output=Path(output)
    row_ids=[row["id"] for row in rows]
    if len(set(row_ids))!=len(row_ids) or set(row_ids)!=set(identity["selection"]["selected_prompt_ids"]):
        raise ValueError("Handoff requires every selected prompt exactly once")
    if (output/"handoff.json").exists():
        existing=read_json(output/"handoff.json")
        if existing["run_identity"]!=digest(identity):
            raise ValueError("Handoff run identity changed")
        return verify_handoff(output,existing)
    artifacts=[]
    def reference(relative, role):
        path=output/relative
        artifacts.append({"path":relative,"role":role,"sha256":file_hash(path),
                          "size_bytes":path.stat().st_size})
    def document(name, role, value):
        relative="handoff/"+name+".json"
        write_json(output/relative,value)
        reference(relative,role)
    reference("resolved_config.json","resolved_config")
    reference("records/identity.json","provenance")
    document("model","model",model_config.model_dump())
    document("design","design",{"selection":identity["selection"],
        "source_manifest_sha256":identity["stimuli_manifest"],
        "prompts":[r["prompt"] for r in rows]})
    units=identity["selection"]["units"]
    document("splits","splits",units)
    for row in rows:
        candidates=row["candidate_encodings"]
        if ([t["candidate"] for t in candidates]!=row["prompt"]["candidates"]
                or [t["id"] for t in candidates]!=row["readout"].get("trajectory_ids",[])):
            raise ValueError("Handoff candidate encodings do not match the scored menu")
    document("transcripts","transcripts",[{
        "prompt_id":r["id"],"condition":"independent","sequence_id":r["id"],"turn":0,
        "parent_transcript_hash":None,"body":r["prompt"]["body"],"messages":r["encoding"]["messages"],
        "rendered_text":r["encoding"]["text"],"selected_response":r["selected_response"],
        "model_revision":r["model_revision"],"tokenizer_revision":r["tokenizer_revision"]} for r in rows])
    document("positions","positions",[{"prompt_id":r["id"],"encoding":r["encoding"],
                                         "candidate_encodings":r["candidate_encodings"],
                                         "archive_records":r["archive_records"]} for r in rows])
    for name in score_files:
        reference(name,"scores")
    trajectories=[]; sites=[]
    if session:
        archive_records=[]; shards={}
        for row in rows:
            session.verify_references(row["id"],row["archive_records"])
            for ref in row["archive_records"]:
                record=session.archive.store.get(ref["id"])
                archive_records.append(record); trajectories.append(ref["id"])
                from econ_interp.shared.storage_handoff import dependencies
                for chunk in archive_entries(record):
                    for dep in dependencies(chunk): shards['residuals/'+dep['file']]=dep
        document("recording_index","recording_index",{
            "identity":session.archive.identity,"estimate":session.archive.estimate,
            "records":archive_records})
        if set(trajectories)!=set(session.metadata):
            raise ValueError("Handoff omits requested recording trajectories")
        for name,dep in sorted(shards.items()):
            if 'object' in dep:
                artifacts.append({'path':name,'role':'tensor_shard','sha256':dep['sha256'],
                    'size_bytes':dep['size_bytes'],'object':dep['object'],'archive_root':'residuals'})
            else: reference(name,'tensor_shard')
        for b in session.boundaries:
            layer=int(b.name.split(".")[1]) if b.name.startswith("layer.") else None
            sites.append({"name":b.name,"component":getattr(b,"component","residual"),"layer":layer,
                "hook":b.module+":"+b.when,"operation":"activation at declared module input/output",
                "normalization":b.normalization,"scaling":"as emitted by the exact pinned model",
                "compute_dtype":run.precision,"storage_dtype":run.recording.storage_dtype,
                "aliases":list(b.aliases)})
    return write_handoff(output,{
        "schema_version":2 if session and session.archive.objects else 1,"kind":"y1.collection_handoff","run_identity":digest(identity),
        "model_revision":model_config.revision,"tokenizer_revision":model_config.tokenizer_revision,
        "condition":"independent","analysis":"exploratory","phase":run.phase,
        "expected_units":list(units),"completed_units":list(units),
        "unit_splits":{key:value["split"] for key,value in units.items()},"status":"complete",
        "requested_components":run.recording.components if session else [],
        "captured_components":run.recording.components if session else [],
        "requested_trajectories":trajectories,"captured_trajectories":trajectories,
        "sites":sites,"behavioral_fits":"pending","early_archives_sequestered":True,
        "artifacts":artifacts})

# Wiring: Defines strict study/run/model schemas and override resolution; supplies validated
# settings and execution checks to CLIs and collectors. Called by scripts/run_sweep.py,
# econ_interp.shared.adaptive, among other consumers.
"""Unresolved scientific settings are errors, never implicit defaults."""
from pathlib import Path
from copy import deepcopy
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator, model_serializer
from econ_interp.shared.capture_config import CaptureMode, DEFAULT_CAPTURE_MODE, capture_recording


# Execution switches: edit here, then invoke the corresponding CLI command.
# True permits a command; it does not run it or waive its scientific prerequisites.
# Unknown/missing switches fail closed. These settings replace HUMAN-0.yaml.
ENABLED_STEPS: dict[str, bool] = {
    "setup": True,
    "build": True,
    "collect.pilot-inference": True,
    "collect.profile-inference": True,
    "collect.train-validation-inference": True,
    "behavior.pilot-fit": True,
    "behavior.train-fit": True,
    "behavior.evaluate": True,
    "behavior.valid-mass": True,
    "behavior.certainty": True,
    "behavior.mixture": True,
    "profile.vendor": True,
    "profile.evaluate": True,
    "pairs.split": True,
    "pairs.build": True,
    "pairs.certainty-build": True,
    "pairs.confounds": True,
    "benchmark.run": True,
    "benchmark.budget": True,
    "freeze.power": True,
    "freeze.prepare": True,
    "freeze.finalize": True,
    "environment.lock": True,
    "model.resolve": True,
}

# Resolve DEF-19 here with 1–3 distinct model YAML paths under config/models/.
# Each selected checkpoint must be an additional open-weight 7B–20B instruct model.
# No model choice or successful scorer verification is inferred from a switch.
ADDITIONAL_MODEL_CONFIGS: tuple[str, ...] = ("config/models/qwen2.5-14b-instruct.yaml",)

# v2.2 engineering controls. All new tunable values live here; CLI arguments
# select resources, never scientific thresholds. None means derive from inputs.
PARALLEL_DEFAULTS = {
    "maximum_batch_size": 8,
    "candidate_batch_size": 8,
    "maximum_padded_tokens": None,
    "maximum_capture_bytes": None,
    "copy_buffer_bytes": None,
    "serializer_workers": 1,
    "memory_fraction": 0.5,
    "asynchronous_storage": True,
    "asynchronous_local_writes": False,
    "maximum_pending_write_batches": 2,
    "local_write_buffer_bytes": 8 * 1024 ** 3,
}
FLEET_DEFAULTS = {
    "gpus": None, "maximum_gpus": 8, "groups_per_shard": None,
    "shards_per_gpu": 4, "coordinator_workers": 2,
    "maximum_pending_finalizations": 2,
    "lease_seconds": 300.0, "heartbeat_seconds": 10.0,
    "poll_seconds": 0.25, "request_timeout_seconds": 30.0,
    "sqlite_timeout_seconds": 30.0, "attempts": 3,
    "host": "127.0.0.1", "port": 8765,
    "cpu_threads_per_worker": 1, "ledger_path": "artifacts/fleet",
    "token_environment": "Y1_FLEET_TOKEN",
    "token_bytes": 32, "http_max_body_bytes": 16777216,
    "maximum_s3_requests": 32, "endpoint_environment": "Y1_FLEET_ENDPOINT",
    "reserved_completion_requests": 4,
    "host_workers_environment": "Y1_HOST_GPU_WORKERS", "default_host_workers": 1,
}
UPLOAD_DEFAULTS = {
    "transport": "sdk", "workers": 2, "verification_workers": 2,
    "audit_workers": 4, "poll_seconds": 0.25,
    "retry_base_seconds": 1.0, "retry_max_seconds": 60.0,
    "attempts": 5, "request_timeout_seconds": 60.0,
    "sqlite_timeout_seconds": 30.0, "lease_seconds": 300.0,
    "spool_high_fraction": 0.9, "spool_low_fraction": 0.7,
    "ledger_path": "artifacts/upload-ledger.sqlite",
    "wait_timeout_seconds": 3600.0, "audit_page_objects": 256,
    "http_pool_connections": 8, "schema_version": 1,
    "sdk_request_attempts": 1,
    "maximum_host_requests": 8,
    "reserved_completion_requests": 2,
    "audit_revalidate_after_seconds": 0.0,
    "object_overhead_bytes": 4096,
}
PARALLEL_EXIT_CODES = {'BLOCKED': 2, 'FAILED': 1, 'TIMEOUT': 124}
PARALLEL_DEPENDENCIES = {'boto3': '1.40.76', 'botocore': '1.40.76', 's3transfer': '0.14.0', 'jmespath': '1.0.1'}
PARALLEL_ARCHIVE_SCHEMA = 4


def parallel_settings():
    return deepcopy(PARALLEL_DEFAULTS)


def require_step(name):
    from econ_interp.shared.guards import Blocked
    if name not in ENABLED_STEPS:
        raise Blocked(f"Unknown execution step {name!r}; declare it in src/econ_interp/shared/config.py")
    if type(ENABLED_STEPS[name]) is not bool:
        raise Blocked(f"ENABLED_STEPS[{name!r}] must be a Python bool")
    if not ENABLED_STEPS[name]:
        raise Blocked(f"Step {name!r} is disabled in src/econ_interp/shared/config.py")


def stage0_requirements(root):
    """Validate real inputs without reading or manufacturing a HUMAN-0 approval."""
    from econ_interp.shared.guards import Blocked, no_go
    from econ_interp.stage0.profile.vendor import verify
    root = Path(root).resolve()
    no_go(root)
    picks = ADDITIONAL_MODEL_CONFIGS
    if (not isinstance(picks, tuple) or not 1 <= len(picks) <= 3
            or any(not isinstance(p, str) or not p for p in picks)
            or len(set(picks)) != len(picks)):
        raise Blocked("Set ADDITIONAL_MODEL_CONFIGS in src/econ_interp/shared/config.py to 1–3 distinct model config paths")
    models = []
    for name in picks:
        path = (root/name).resolve()
        if not path.is_relative_to(root/"config/models") or not path.is_file():
            raise Blocked(f"Additional model config must exist under config/models/: {name}")
        model = load(path, ModelConfig)
        if model.chat_template != "instruct":
            raise Blocked(f"Additional screen model must be instruct: {name}")
        models.append(model)
    if len({m.hf_id for m in models}) != len(models):
        raise Blocked("Additional screen models must name distinct checkpoints")
    return {"additional_models": [m.model_dump() for m in models], "scorer": verify(root)}


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Template(Strict):
    id: str
    prefix: str
    instruction: str
    few_shot: str


class Stratum(Strict):
    id: str
    quota: int = Field(gt=0)
    levels: dict[str, list]
    continuous: dict[str, tuple[float, float]]
    fixed: dict
    varies: list[str]
    held_fixed: list[str]
    exclusions: list[str]
    # Explicit correlated parameter rows preserve algebraic matches/sweeps.
    candidates: list[dict] = Field(default_factory=list)
    # Rounded continuous-budget acceptance, declared in the scientific config.
    constraints: dict = Field(default_factory=dict)

    @model_serializer(mode='wrap')
    def preserve_old_design(self, handler):
        value = handler(self)
        for key in ('candidates', 'constraints'):
            if not value[key]: value.pop(key)
        return value

    @model_validator(mode="after")
    def validate_domains(self):
        keys = list(self.levels) + list(self.continuous) + list(self.fixed)
        if self.candidates:
            if self.levels or self.continuous:
                raise ValueError('Correlated rows cannot mix with independent factor draws')
            row_keys = set(self.candidates[0])
            if any(set(row) != row_keys for row in self.candidates) or row_keys & set(self.fixed):
                raise ValueError('Correlated rows must share disjoint parameter keys')
            if len(self.candidates) < self.quota:
                raise ValueError('Fewer declared candidate rows than the quota')
        if not set(self.constraints) <= {'return_ratio', 'price_order', 'price_spread'}:
            raise ValueError('Unknown construction constraint')
        if len(set(keys)) != len(keys):
            raise ValueError("Overlapping parameter domains")
        if any(not values for values in self.levels.values()):
            raise ValueError("Empty factor domain")
        if any(not lo < hi for lo, hi in self.continuous.values()):
            raise ValueError("Invalid continuous bounds")
        if self.exclusions:
            raise ValueError("Resolve exclusions into explicit admissible strata; no unevaluated predicates")
        return self


class Family(Strict):
    name: Literal["gain", "mixed_loss", "dominance", "preference_reversal", "independence_ratio", "independence_consequence", "transitivity", "decoy", "afriat", "seu", "belief"]
    set_id: str
    split: Literal["pilot", "profile", "unassigned", "fixture"]
    count: int = Field(gt=0)
    strata: list[Stratum]
    selection: Literal["seeded_stratified_without_replacement"]
    continuous_distribution: Literal["uniform", "none"]
    max_attempts_per_stratum: int = Field(gt=0)

    @model_validator(mode="after")
    def quotas(self):
        if sum(s.quota for s in self.strata) != self.count:
            raise ValueError("Stratum quotas do not sum to family count")
        if len({s.id for s in self.strata}) != len(self.strata):
            raise ValueError("Duplicate stratum ID")
        if any(s.continuous for s in self.strata) and self.continuous_distribution != "uniform":
            raise ValueError("Continuous sampling distribution must be explicit")
        return self


class StimuliConfig(Strict):
    schema_version: Literal[1]
    purpose: Literal["study", "fixture", "exploratory"]
    master_seed: int
    templates: list[Template]
    frames: list[Literal["canonical", "units", "fraction", "labels"]]
    orders: list[Literal["forward", "reverse"]]
    families: list[Family]
    construction_checks: dict = Field(default_factory=dict)

    @model_serializer(mode='wrap')
    def preserve_old_checks(self,handler):
        value=handler(self)
        if not value['construction_checks']: value.pop('construction_checks')
        return value

    @model_validator(mode="after")
    def complete(self):
        if not self.templates or not self.families or not self.frames or not self.orders:
            raise ValueError("Empty design")
        for vals in ([t.id for t in self.templates], self.frames, self.orders, [f.set_id for f in self.families]):
            if len(set(vals)) != len(vals):
                raise ValueError("Duplicate design identifiers")
        if self.purpose == "study":
            if not self.construction_checks:
                raise ValueError('Study requires explicit construction coverage checks')
            if len(self.templates) != 3 or set(self.frames) != {"canonical", "units", "fraction", "labels"} or len(self.orders) != 2:
                raise ValueError("Study requires three resolved templates, four frames and both orders")
            if any(f.split == "fixture" for f in self.families):
                raise ValueError("Fixture records cannot enter a study design")
        if self.purpose == "exploratory" and any(f.split not in {"pilot", "profile"} for f in self.families):
            raise ValueError("Exploratory construction admits only pilot/profile units")
        return self


class ModelConfig(Strict):
    name: str
    hf_id: str
    revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    tokenizer_revision: str = Field(pattern=r"^[a-f0-9]{40}$")
    architecture: Literal["qwen2", "llama", "gemma2"]
    chat_template: Literal["instruct", "base"]
    leading_space: bool
    label_sets: dict[str, list[str]]
    verified_label_ids: dict[str, list[int]]
    n_layers: int = Field(gt=0)
    d_model: int = Field(gt=0)
    n_heads: int = Field(gt=0)
    head_dim: int = Field(gt=0)
    layer_module_path: str
    attn_module_path: str
    o_proj_path: str
    cache_layers: list[int]


from econ_interp.shared.storage import StoragePolicy


class RecordingConfig(Strict):
    model_config = ConfigDict(extra="forbid", strict=True)
    components: list[Literal["residual", "attention", "qkv", "heads", "mlp", "normalization", "experts"]] = Field(default_factory=list)
    trajectories: Literal["prompt", "all_candidates"] = "prompt"
    storage_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    shard_bytes: int | None = Field(default=None, gt=0)
    metadata_bytes: int | None = Field(default=None, ge=0)
    temporary_bytes: int | None = Field(default=None, gt=0)
    io_bytes_per_second: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def unique_components(self):
        if len(set(self.components)) != len(self.components):
            raise ValueError("Duplicate recording components")
        return self


class RunConfig(Strict):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    phase: Literal["pilot-inference", "profile-inference", "train-validation-inference"]
    model_config_path: str
    stimuli_path: str
    output_path: str
    batch_size: int = Field(gt=0)
    candidate_batch_size: int = Field(gt=0)
    device: str
    capture: CaptureMode
    split_manifest: str | None
    context_mode: Literal["independent", "joint"] = "independent"
    sequence_manifest: str | None = None
    precision: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    recording: RecordingConfig = Field(default_factory=RecordingConfig)
    storage: StoragePolicy | None = None
    dependency_lock_path: str = "requirements.lock"
    resume: bool = True
    purpose: Literal["study", "exploratory"] = "study"
    subset_count: int | None = Field(default=None, gt=0)
    subset_seed: int | None = None
    minimum_free_memory_bytes: int | None = Field(default=None, gt=0)
    readout_atol: float | None = Field(default=None, ge=0)
    readout_rtol: float | None = Field(default=None, ge=0)
    response_protocol: Literal["legacy", "empty_assistant_ce_codes_v1"] = "legacy"
    parallel: dict | None = None
    shard: dict | None = None

    @model_serializer(mode="wrap")
    def preserve_legacy_identity(self, handler):
        value=handler(self)
        # Old resolved configs/identities predate this field; retain exact replay.
        if self.response_protocol=="legacy":
            value.pop("response_protocol",None)
        for name in ('parallel', 'shard'):
            if value[name] is None: value.pop(name)
        return value

    @model_validator(mode="after")
    def compatible(self):
        import re
        if not re.fullmatch(r"cpu|mps|cuda(?::[0-9]+)?", self.device):
            raise ValueError("Device must be cpu, mps, cuda or cuda:<index>")
        for name in ("model_config_path", "stimuli_path", "output_path", "dependency_lock_path"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} cannot be empty")
        if (self.context_mode == "joint") != bool(self.sequence_manifest):
            raise ValueError("A sequence_manifest is required exactly for joint collection")
        if self.phase == "train-validation-inference" and not self.split_manifest:
            raise ValueError("Train/validation collection requires a split_manifest")
        components = self.recording.components
        if self.capture == "off" and components:
            raise ValueError("Recording components require capture")
        if self.capture == "residual" and components != ["residual"]:
            raise ValueError("Residual capture requires exactly recording.components: [residual]")
        if self.capture == "components" and not components:
            raise ValueError("Component capture requires explicit recording.components")
        if self.capture != "off" and self.recording.shard_bytes is None:
            raise ValueError("Capture requires an explicit recording.shard_bytes limit")
        if (self.subset_count is None) != (self.subset_seed is None):
            raise ValueError("Subset count and seed must be specified together")
        if self.subset_count is not None and self.purpose != "exploratory":
            raise ValueError("Subset collection must be explicitly exploratory")
        if self.purpose == "exploratory":
            if self.phase == "train-validation-inference":
                raise ValueError("Initial exploratory collection admits only pilot/profile data")
            if not Path(self.output_path).name.startswith("exploratory"):
                raise ValueError("Exploratory output directory must start with exploratory")
        if self.parallel is not None:
            local_keys = {'asynchronous_local_writes','maximum_pending_write_batches','local_write_buffer_bytes'}
            if not set(PARALLEL_DEFAULTS)-local_keys <= set(self.parallel) or set(self.parallel)-set(PARALLEL_DEFAULTS):
                raise ValueError('Parallel controls must resolve completely from config.py')
            for key in ('maximum_batch_size', 'candidate_batch_size', 'serializer_workers'):
                if type(self.parallel[key]) is not int or self.parallel[key] <= 0:
                    raise ValueError('Invalid parallel batch limit')
            for key in ('maximum_padded_tokens', 'maximum_capture_bytes', 'copy_buffer_bytes'):
                if self.parallel[key] is not None and (type(self.parallel[key]) is not int or self.parallel[key] <= 0):
                    raise ValueError('Invalid parallel resource limit')
            if not 0 < self.parallel['memory_fraction'] < 1 or type(self.parallel['asynchronous_storage']) is not bool:
                raise ValueError('Invalid parallel memory/storage controls')
        from econ_interp.shared.intact import enabled
        if enabled(self.storage) and self.recording.storage_dtype != self.precision:
            raise ValueError('Intact storage must preserve the configured compute dtype')
        if self.parallel:
            p = self.parallel
            if type(p.get('asynchronous_local_writes', False)) is not bool:
                raise ValueError('asynchronous_local_writes must be boolean')
            n = p.get('maximum_pending_write_batches', 2)
            if type(n) is not int or n <= 0:
                raise ValueError('maximum_pending_write_batches must be positive')
            budget = p.get('local_write_buffer_bytes')
            if budget is not None and (type(budget) is not int or budget <= 0):
                raise ValueError('local_write_buffer_bytes must be positive')
            if p.get('asynchronous_local_writes', False):
                if not self.device.startswith('cuda') or self.capture == 'off' or not enabled(self.storage) or budget is None:
                    raise ValueError('Async local writes require CUDA capture, intact storage and explicit buffer bytes')
        if self.shard is not None:
            if set(self.shard) != {'id', 'problem_ids', 'plan_sha256'} or not self.shard['problem_ids'] or len(set(self.shard['problem_ids'])) != len(self.shard['problem_ids']):
                raise ValueError('Invalid fleet shard')
        if self.parallel is None and self.capture != "off" and (self.batch_size != 1 or self.candidate_batch_size != 1):
            raise ValueError("Initial bounded capture requires batch sizes of one")
        return self


# Editable execution defaults, not a resolved scientific design. Required paths,
# phase and batch sizes must be supplied here, in a file, or on the command line.
COLLECTION_DEFAULTS: dict = {
    "schema_version": 1,
    "device": "cuda:0",
    "capture": DEFAULT_CAPTURE_MODE,
    "split_manifest": None,
}


def _merge(base, update):
    result = deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _yaml_value(text):
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid configuration YAML: {exc}") from exc


def resolve_run(config_path=None, overrides=None, dotted=(), *, defaults=None, runtime_profile=None):
    """Resolve without reading study inputs, importing models or creating outputs.

    Dotted overrides win over ordinary CLI flags; duplicate/overlapping dotted
    paths are rejected so their order cannot alter the result.
    """
    from econ_interp.shared.io import digest, file_hash
    value = deepcopy(COLLECTION_DEFAULTS if defaults is None else defaults)
    provenance = {"precedence": ["python", "file", "cli", "dotted"],
                  "defaults_sha256": digest(value), "file": None}
    if config_path is not None:
        path = Path(config_path)
        document = _yaml_value(path.read_text())
        if not isinstance(document, dict):
            raise ValueError("Experiment configuration must be a mapping")
        value = _merge(value, document)
        provenance["file"] = {"path": str(path), "sha256": file_hash(path)}
    if runtime_profile is not None:
        profile = Path(runtime_profile)
        document = _yaml_value(profile.read_text())
        if not isinstance(document, dict): raise ValueError("Runtime profile must be a mapping")
        value = _merge(value, document)
        provenance["runtime_profile"] = {"path": str(profile), "sha256": file_hash(profile)}
        provenance["precedence"] = ["python", "file", "runtime_profile", "cli", "dotted"]
    # An explicit mode selects a complete profile, not stale recording fields
    # inherited from a different mode in the experiment/runtime file.
    if 'capture' in (overrides or {}) or any(x.partition('=')[0] == 'capture' for x in dotted):
        value.pop('recording', None)
    value = _merge(value, overrides or {})
    patch = {}
    paths = []
    for expression in dotted:
        key, separator, raw = expression.partition("=")
        parts = key.split(".")
        if not separator or any(not part.isidentifier() for part in parts):
            raise ValueError("Use --set field[.nested_field]=YAML_value")
        if any(key == old or key.startswith(old+".") or old.startswith(key+".") for old in paths):
            raise ValueError(f"Duplicate or overlapping override: {key}")
        paths.append(key)
        cursor = patch
        for part in parts[:-1]:
            cursor = cursor.setdefault(part, {})
        cursor[parts[-1]] = _yaml_value(raw)
    value = _merge(value, patch)
    # Resolve the mode first, then fill its centralized recording settings.
    # Explicit low-level recording overrides remain supported for fixture and
    # adapter acceptance work; the production sweep supplies the whole policy.
    if 'capture' in value:
        value['recording'] = _merge(capture_recording(value['capture']), value.get('recording', {}))
    # Pydantic's coercion must not turn strings such as "false" or fractional
    # batch sizes into unintended execution settings.
    run = RunConfig.model_validate(value, strict=True)
    provenance["cli_fields"] = sorted((overrides or {}).keys())
    provenance["dotted_fields"] = sorted(paths)
    provenance["resolved_sha256"] = digest(run.model_dump(mode="json"))
    return run, provenance


def add_collection_arguments(parser):
    import argparse
    parser.add_argument("--config", type=Path)
    parser.add_argument("--runtime-profile", type=Path)
    parser.add_argument("--storage-env", action="store_true",
                        help="Resolve local/S3/filesystem policy from Y1_STORAGE_* arguments")
    parser.add_argument("--adaptive-config", type=Path, help="Exploratory finite-grid controller configuration")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-config", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--diagnose-next-token", action="store_true",
                      help="Three prompt-only forwards bound to a completed exploratory pilot")
    mode.add_argument("--audit-label-spacing", action="store_true",
                      help="Tokenizer-only bare/leading-space audit; no model weights or inference")
    mode.add_argument("--diagnose-ce-single-token", action="store_true",
                      help="All CE items in the authorized pilot, with one-token amount codes")
    parser.add_argument("--reference-run", type=Path,
                        help="Completed pilot directory for either diagnostic mode")
    parser.add_argument("--diagnostic-plan-only", action="store_true",
                        help="Verify/select diagnostic inputs without tokenizer or model loading")
    parser.add_argument("--top-k", type=int, default=None,
                        help="Diagnostic vocabulary summary size (default: 10)")
    parser.add_argument("--assistant-prefill", choices=["answer","empty"],default=None,
                        help="Next-token diagnostic only: original Answer: or approved empty assistant boundary")
    parser.add_argument("--all-pilot-choices",action="store_true",
                        help="Extend the empty-assistant diagnostic to all choices in the authorized pilot reference")
    parser.add_argument("--set", dest="dotted", action="append", default=[])
    fields = {"phase": str, "model_config_path": str, "stimuli_path": str,
              "output_path": str, "batch_size": int, "candidate_batch_size": int,
              "device": str, "capture": str, "split_manifest": str,
              "context_mode": str, "sequence_manifest": str, "precision": str,
              "dependency_lock_path": str}
    fields.update(purpose=str, subset_count=int, subset_seed=int,
                  response_protocol=str,
                  minimum_free_memory_bytes=int, readout_atol=float, readout_rtol=float)
    for field, kind in fields.items():
        parser.add_argument("--"+field.replace("_", "-"), type=kind, default=argparse.SUPPRESS)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)


def run_from_arguments(args):
    overrides = {key: value for key, value in vars(args).items() if key in RunConfig.model_fields}
    if getattr(args, 'storage_env', False):
        from econ_interp.shared.storage import policy_from_env
        overrides['storage'] = policy_from_env().model_dump()
    return resolve_run(args.config, overrides, args.dotted, runtime_profile=args.runtime_profile)


def load(path, schema):
    return schema.model_validate(yaml.safe_load(Path(path).read_text()))


def validate_gates(value, schema_path):
    """Strict recursive key/type contract, without duplicating gate thresholds."""
    import json
    schema=json.loads(Path(schema_path).read_text())
    # G10 has no numerical default. Permit the explicitly resolved criterion in
    # gates.yaml; pair construction still refuses when it is absent.
    if "pair_tail_limit" in value.get("cell2_filter", {}):
        schema["cell2_filter"]["pair_tail_limit"] = "number"
    def check(v,s,path):
        if isinstance(s,dict):
            if not isinstance(v,dict) or set(v)!=set(s):
                raise ValueError(f"Gate keys differ at {path}")
            for k in s: check(v[k],s[k],path+"."+k)
        elif s=="list":
            if not isinstance(v,list) or not v: raise ValueError(f"Invalid gate list {path}")
        elif s=="number":
            import math
            if type(v) not in {int,float} or not math.isfinite(v): raise ValueError(f"Invalid numeric gate {path}")
        elif s=="bool":
            if type(v) is not bool: raise ValueError(f"Invalid boolean gate {path}")
        elif not isinstance(v,str) or not v: raise ValueError(f"Invalid gate string {path}")
    check(value,schema,"gates")

# v2.3 controls are deliberately unresolved until apparatus acceptance.
# The operator supplies a JSON file through --checkpoint-config / Y1_CHECKPOINT_CONFIG.
class CheckpointConfig(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal[1] = 1
    run_id: str = Field(pattern=r'^[a-zA-Z0-9_-]+$')
    phase: Literal['pilot-inference', 'profile-inference', 'train-validation-inference']
    include: list[str] = Field(min_length=1)
    destination: str
    ownership: str
    acceptance: str
    interval_seconds: float = Field(gt=0)
    safe_point_seconds: float = Field(gt=0)
    shutdown_seconds: float = Field(gt=0)
    lease_seconds: float = Field(gt=0)
    maximum_pending_generations: int = Field(gt=0)
    maximum_pending_bytes: int = Field(gt=0)
    maximum_manifest_bytes: int = Field(gt=0)
    path_mapping: dict[str, str]
    relaunch: list[str] = Field(min_length=1)
    storage: dict | None = None
    host_id: str | None = None
    host_endpoints: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def bounds(self):
        from econ_interp.shared.storage import safe_relative, StoragePolicy
        for name in self.include: safe_relative(name)
        if self.safe_point_seconds >= FLEET_DEFAULTS['lease_seconds']:
            raise ValueError('Safe-point deadline must fit within existing fleet task leases')
        if self.lease_seconds <= self.safe_point_seconds:
            raise ValueError('Ownership lease must exceed the safe-point deadline')
        if any('token' in x.lower() or 'secret' in x.lower() or 'password' in x.lower() for x in self.relaunch):
            raise ValueError('Relaunch arguments must not contain secrets')
        if self.storage is not None: StoragePolicy.model_validate(self.storage)
        if self.host_id is not None and self.host_id not in self.host_endpoints:
            raise ValueError('Worker checkpoint host_id requires its explicit endpoint')
        if self.host_endpoints and not self.ownership.startswith('s3://'):
            raise ValueError('Multi-host checkpoint orchestration requires shared S3 ownership')
        if (self.destination.startswith('s3://') or self.ownership.startswith('s3://')) and self.storage is None:
            raise ValueError('S3 checkpoints/ownership require an explicit storage policy')
        return self

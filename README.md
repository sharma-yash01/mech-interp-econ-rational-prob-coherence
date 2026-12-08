# mech-interp-econ-rational-prob-coherence
Repo for running mech-interp workflows to interpret economic rationality &amp; probability coherence in LLMs

## Stage organization (December 7, 2026)

`src/econ_interp/stage0/` contains the existing Stage 0 dispatcher; domain implementations
remain in `behavior/`, `profile/` and `stimuli/`. Shared artifact I/O lives in
`src/econ_interp/shared/io.py`, with compatible `econ_interp.shared.io` exports. Per-step scripts are unchanged.
Bundled `econ_mechanistic/{shared,stage1,stage2a,stage2b,stage3}` reserves downstream
ownership only: production stage drivers are not implemented. Existing path and
search apparatus retain their stable paths. Both namespaces ship in this package;
do not co-install the sibling apparatus copy as another provider of the namespace.

Stage 0 is incomplete. The two fixed H100 jobs require a dependency controller,
bounded signed-decision checkpoints and all required live measurements; the
current sweep runs only one collection phase. Organization is not scientific or
GPU acceptance. Authoring references: [completion plan](../plans/v2.5-plan.md),
[code map](../context/CODE_ORGANIZATION.md), [status](../plans/STATUS.md).
Historical deployment examples below remain subject to current capture policy:
Stage 0 uses `--capture off` except separately authorized pilot scope.

## Standalone cloud deployment

v2.2 adds opt-in prompt/candidate/joint batching, durable asynchronous uploads and
fenced fleets through eight GPUs, including multiple manually configured hosts.
New controls and SDK pins live in `src/econ_interp/shared/config.py`. After bootstrap and the
existing storage setup, launch one eligible phase with
`bash scripts/run_experiment.sh pilot-inference --parallel --gpus 8 --capture components --storage-env`.
Use `scripts/run_sweep.py --help` for fleet/status/recovery actions and the optional
operator [execution guide](../plans/v2.2-exec.md). Offline fixtures do not establish
H100/S3 acceptance. Existing invocations retain serial behavior.

This repository contains both `econ_interp` and `econ_mechanistic`, the configuration, tests,
and verified study-contract snapshots. No sibling checkout, `plans/`, or `context/`
is required to install, validate, or run it. Links to external authoring guides
below are optional background, not deployment prerequisites.

From a prepared local environment, validate and create the deployment archive:

```bash
python scripts/validate_local.py
python scripts/run_sweep.py check --phase pilot-inference
python scripts/release.py bundle --output artifacts/releases/y1-standalone.tar.gz
```

The archive contains one directory, `mech-interp-econ-rational-prob-coherence/`,
including accepted `artifacts/stimuli/` inputs and local validation evidence.
Weights, credentials, virtual environments, observations and activations are excluded.
For a fresh Git clone, first construct inputs with
`python scripts/step01a_build.py --config config/stimuli.yaml --output artifacts/stimuli`.
`bundle --source-only` deliberately omits those reproducible inputs.

Upload and extract the archive on the allocated Linux/NVIDIA instance, then:

```bash
cd mech-interp-econ-rational-prob-coherence
export Y1_ROOT="$PWD"
export Y1_VENV="$PWD/.venv"
export Y1_PYTHON="$Y1_VENV/bin/python"
export Y1_PHASE=pilot-inference
export CUDA_VISIBLE_DEVICES=0
bash scripts/bootstrap_h100.sh
# Authenticate with Hugging Face if gated models need access:
"$Y1_VENV/bin/hf" auth login
bash scripts/launch/aws.sh
```

The historical `h100`/`aws` script names also work on an allocated Lambda A100.
Bootstrap installs dependencies and checks CUDA; the launcher runs each job's
production preflight before collection. GPU memory acceptance is checked on the
actual device. The selected phase runs all six models, independent then joint
(12 jobs); it does not automatically advance to later phases. Keep these exports
when resuming in a new shell. `HF_HOME` may point to a persistent cache directory.

Stage 0 foundation and collection infrastructure for Y1, **Utility or Comparison?**
The independent collector now supports the validated empty-assistant choice
boundary and single-token CE amount codes through a versioned response protocol.
Start with the external [main-path runbook](../plans/v1.3-main-path-runbook.md) for
the next complete 72-prompt pilot and current readiness gaps. Historical artifacts
retain their original protocol. Joint/component collection and full-study
acceptance remain outstanding.

Study authority is [PLAN.md](PLAN.md), [the proposal](config/contracts/proposal.md), and
[AGENTS.md](AGENTS.md). Implementation scope is P0–P4 of
[STAGE0_IMPLEMENTATION.md](STAGE0_IMPLEMENTATION.md).

The remaining Stage 0 analysis, profile adapters, pair/uncertainty checks, timing
harness, power simulation and signed freeze workflow now have implementations.
Scientific execution remains pending; the full offline suite passes. Start with
[TESTING.md](TESTING.md); the new action/configuration contracts are in
[STAGE0_COMMANDS.md](../plans/STAGE0_COMMANDS.md). External scorer access and unresolved
scientific choices remain blockers, not silent defaults.

The package generates formal economic problems from declared strata and seeds,
records the complete parameter ledger, renders fixed templates, and collects
label logits or teacher-forced answer-grid distributions with frozen model weights.
It includes full-token residual recording infrastructure for later authorized stages.
There is no fine-tuning, generation, or automatic transition to the next stage.

## Current status

Local fixture tests cover generators, deterministic regeneration, golden arithmetic,
token sites, readouts, split/freeze protections, resumable records and bf16 archives.
Pinned-Qwen MPS choice/CE diagnostics completed; H100 preflight and the adopted
protocol's complete main-path model run remain pending.
The supplied study configs deliberately fail validation until unresolved settings
are supplied; see [the gap register](reports/stage0_spec_gaps.md) and
[implementation status](reports/implementation_status.md).

## Install and exercise the local fixture

Use a clean Python 3.11+ environment. The direct dependency pins in
`requirements.lock` are provisional pending full Linux/CUDA resolution and testing.
Do not mix these dependencies with another inference stack.

```bash
python -m venv .venv-stage0
.venv-stage0/bin/python -m pip install -r requirements.in
.venv-stage0/bin/python -m pip install --no-deps -e .
PYTHONPATH=src .venv-stage0/bin/python -m unittest discover -s tests -v
.venv-stage0/bin/python scripts/step01a_build.py \
  --config config/fixture.yaml --output artifacts/fixture
.venv-stage0/bin/python scripts/step00_setup.py
```

The fixture seed and small design are engineering examples, never study defaults.
`step00_setup.py` exits with code 2 while required settings or scorer evidence remain unresolved.
The HF integration test instantiates tiny random models locally; it skips with an
explicit reason if the local Transformers installation cannot import. A skip does
not satisfy real-model acceptance. On this Mac, the installed Torch wheel requires
`arch -arm64` before the Python command.

## Execution controls and setup checklist

Edit [src/econ_interp/shared/config.py](src/econ_interp/shared/config.py) to control which commands may run:

```python
# Set entries in the existing dictionary; keep all other entries intact.
ENABLED_STEPS["collect.pilot-inference"] = True
ENABLED_STEPS["profile.evaluate"] = False
ENABLED_STEPS["benchmark.run"] = False
```

The dictionary includes every implemented command/action and each collection
phase. `True` permits an explicitly invoked command; `False` blocks it before work
starts, including dry runs. Unknown keys and non-boolean values fail closed.
Disabling a prerequisite does not waive its required outputs for downstream steps.
CLI flags still identify the requested action and its experiment input file.

**User-requested workflow amendment:** `decisions/HUMAN-0.yaml` is no longer required
or read. This supersedes the HUMAN-0 approval-file instructions in the original
PLAN/AGENTS snapshots. Model selection lives in `ADDITIONAL_MODEL_CONFIGS` in
`config.py`; scorer access is verified from the actual files and test evidence.
Later signed checkpoints, frozen scientific gates and test-split restrictions remain
in force. `config.py` is included in the preregistration source hashes; freeze the
desired switches before HUMAN-2, since editing them afterward changes frozen source.

- [ ] Select 1–3 additional open-weight, 7B–20B instruct models and add their
  configurations under `config/models/`, including pinned model/tokenizer revisions.
- [ ] Set `ADDITIONAL_MODEL_CONFIGS` to a tuple of those repository-relative YAML
  paths in `src/econ_interp/shared/config.py`, and set the desired `ENABLED_STEPS` booleans there.
- [ ] Obtain the original `andrews_scorers.py`, its source commit and supplied
  synthetic-agent tests. Vendor the scorer unchanged and read-only; do not recreate it.
- [ ] Record the source commit and checksum in `config/scorer_provenance.json`.
- [ ] In the provisioned venv, run the scorer's supplied tests and save their actual
  result. A passing report must include `status: PASS` and the matching
  `scorer_sha256`; reference it through `synthetic_test_report` in the provenance file.
- [ ] Run the setup checks and resolve reported blockers before study collection.

Completing this checklist does not replace environment, configuration or H100
preflight validation. No approval or test result is implied by these instructions.

## Study collection sequence

1. Resolve the gap register, pin checkpoint/tokenizer commits, verify label IDs,
   define all scientific strata/wordings/seeds and vendor the shared scorer read-only.
   Set model selections and command switches in `src/econ_interp/shared/config.py`.
2. Build resolved study stimuli with `step01a_build.py --config config/stimuli.yaml
   --output artifacts/stimuli`. Inspect its ledger, coverage and acceptance reports.
3. Run `step02_behavior.py --config config/experiment/stage0.yaml --dry-run`.
4. On an actual H100, run the same command with `--preflight`, then without either
   flag to collect. Choose explicit batch sizes first. A changed model, input,
   source, runtime or batching configuration invalidates preflight/resume identity.
5. Re-run the identical collection command after interruption to resume completed
   prompt records. Results go to checksummed per-prompt JSON and final Parquet.

The experiment config selects `pilot-inference`, `profile-inference`, or
`train-validation-inference`. Train/validation scoring requires the Step 1b split
manifest. Unassigned/test records are never scored by a Stage 0 command.
All candidates are scored; partial grids are never marked complete. Change batch
sizes explicitly after an OOM; the program does not truncate or quantize silently.

The scorer provenance file `config/scorer_provenance.json` must contain its
`source_commit`, `sha256`, and a `synthetic_test_report` path. That report must record
`status: PASS` and the matching `scorer_sha256`, based on the scorer's supplied tests.
No HUMAN-0 approval file or scorer-access checkbox is needed.

## Generator contract

Each family declares its total, strata, selection method, maximum attempts, and
continuous distribution. Each stratum declares `levels` (discrete candidate axes),
`continuous` (explicit uniform ranges), `fixed` parameters, quota, fields varied
and held fixed, and exclusions. Unsupported exclusions fail instead of being ignored.
Specify joint scientific conditions as separate strata; a large Cartesian space
must be partitioned rather than silently subsampled without coverage accounting.

Constructors cover gain/mixed lotteries, FOSD, EV-matched preference reversals,
common-ratio/common-consequence independence, linked transitivity triples,
asymmetrically dominated decoys, Afriat/SEU budgets and finite-partition belief
batches. Gain problems include a linked CE item. All constructed values, accepted
and rejected candidates, derived relations and actual continuous draws are saved.
Budget prices/returns are rounded before scorer conversion. Budget wording and
partition semantics must be explicitly resolved by the study owner.

Study counts and B-type balance are checked against `config/gates.yaml`.
Fit-dependent certainty/cell/heuristic construction and statistical confound gates
remain with P5/P7; no substitute fits or new thresholds are invented here.
Parquet stores ID columns plus canonical JSON payloads to preserve exact rational
numbers and heterogeneous formal records. JSON is also retained for transparent audit.

## Residual archive

Production collection defaults to `--capture components`. The single policy
selector is accepted by `run_sweep.py`, `step02_behavior.py`, phase launchers,
`preflight_h100.sh`, and the CARC supervisor. Modes are `components`, `residual`,
and `off`; definitions and the default live only in `src/econ_interp/shared/capture_config.py`.
An explicit CLI selection overrides `Y1_CAPTURE` in shell launchers. Historical
exploratory/diagnostic configs retain their explicit capture-off settings.

`components` saves full-token residuals, attention patterns, pre/post-RoPE Q/K/V,
per-head output-projection contributions, MLP projections/gated states, and
normalization outputs. Both enabled modes record the prompt and every answer
candidate trajectory, including full-history recomputation in joint collection.
Early archives remain sequestered; recording does not authorize mechanistic
selection, test-split access or later scientific stages.

Sweep output roots are `artifacts/full-sweep-capture-components` and
`artifacts/full-sweep-capture-residual`; explicit `off` retains `artifacts/full-sweep`.
Changed modes, sources or recording policies never resume incompatible observations.
Independent tensors are under each job's `residuals/shards/`; joint tensors are
under `recordings/<turn>/shards/`. Checksummed archive records join tensors to
prompts, token offsets, model revisions and behavioral readouts.

Before recording, the code prints/logs the storage estimate and refuses inadequate
disk capacity. Independent preflight sizes **all** declared trajectories before
sampling its apparatus checks; joint capacity uses the declared context upper
bound. Disposable preflight tensors use the output filesystem, not `/tmp`.
These checks are conservative and do not reserve capacity against other processes.
The central profile uses 64 MiB shards, 64 MiB additional metadata allowance,
256 MiB temporary-write allowance and **assumes** 100 MiB/s for write-time planning;
this throughput is not a benchmark. Full component archives can require many TiB.
Per-model capture/readout fidelity and GPU memory preflight must pass on the target.

```bash
bash scripts/preflight_h100.sh pilot-inference --inputs-only --capture components
bash scripts/run_experiment.sh pilot-inference --capture components
```

Do not change capture settings in an active process or reuse behavioral-only output
directories. Stop the old collector gracefully, deploy the updated code and local
validation evidence, then launch the new capture mode. Later phases still require
their joint policies, model-specific splits and applicable study gates.

`models.registry.boundaries()` maps Qwen2, Llama and Gemma2 to actual residual
boundaries, including post-attention additions and final normalized readout.
Gemma2's raw embedding and scaled block input are distinct. Adjacent block
outputs/inputs are deduplicated through aliases. These maps still require real HF
integration acceptance in a compatible environment before study capture.

Call `cache.estimate.estimate()` and `authorize()` before constructing `Archive`.
Declare exact trajectory IDs/lengths, candidate/intervention IDs, model/tokenizer
revisions and storage allowances. The estimate is printed and logged; missing
estimates/space, unapproved splits and undeclared trajectories fail.
Use `Capture` inside inference mode for one trajectory at a time, then commit
`Archive.finish()` only after all boundaries fire. Tensor payload chunks are bounded
by `shard_bytes`; safetensors headers/indexes require the explicit metadata allowance.
Synchronous writes provide backpressure without accumulating layers in GPU memory.

`cache.cache.read_slice()` lazily yields checksummed token/layer slices for offline
tools. Record metadata joins back to prompt, formal problem, seed ledger and scores.
Early capture stores sequestered activations; it produces no internal-selection plots, projections or causal claims.


## v1.4 software additions (2026-11-23)

See [local validation and the full cloud sweep](../plans/CLOUD_STARTUP.md).
`python scripts/validate_local.py` exercises synthetic and tiny-HF collection,
joint recovery, dense component capture, economic scorers, adaptive search and the
bundled path-patching module. No runtime scorer imports `plans/`.
`python scripts/release.py readiness` lists remaining full-study/cloud blockers;
a passing local suite does not establish full-suite H100 readiness.

Cloud launchers run `scripts/run_sweep.py collect --phase <eligible-phase>` using
`config/experiment/full-sweep.yaml`: all six named proposal checkpoints, with
independent and joint conditions. The 36-job collection matrix is phase-scoped;
no automatic scientific-gate crossing or small-run fallback exists. Rehearsals
use only `exploratory-local-*` configs locally. Run `run_sweep.py check` before
upload to see unresolved metadata/design/history prerequisites. Collection
orchestration is not completion of the later scientific analysis pipeline.

For USC CARC, submit `scripts/launch/carc_collection.slurm` from this package root
with your account and GPU resources. It loads modules, bootstraps the environment,
checks inputs and runs all six models in both conditions; the default phase is the
behavioral pilot. See [CARC commands and monitoring](../plans/RUN_CARC.md).
`--phase` selects an eligible phase; `--all` requires all three collection phases
ready before any inference. Later policies/splits remain unresolved, so use the
default pilot now. Use the standalone release above to include the stimulus artifacts.

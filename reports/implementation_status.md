> 2026-11-23 AI-design resolution: full Step 1a templates/families/coverage and
> the pilot joint policy are populated under the user's explicit authorization.
> See `../plans/STUDY_DESIGN.md` and current `reports/readiness/sweep-local.json`.
> Historical empty-design/pilot-policy blockers below are superseded. Scientific
> power, fitting, later history policies and analysis acceptance are separate.
>
> 2026-11-23 full-sweep correction: cloud launchers now expand all six named
> proposal checkpoints across independent/joint conditions, one eligible phase at
> a time. Rehearsals are local only. `reports/readiness/sweep-local.json` records
> current collection blockers; this does not establish full-experiment readiness.
> Commands: `../plans/CLOUD_STARTUP.md`.
>
> 2026-11-23 update: the original-scorer-repository requirement below is historical
> and superseded by the November 19 amendment. Study-owned scorers, joint collection,
> dense component recording and exploratory search now exist. Current implementation
> scope and outstanding acceptance are in `../plans/V14_LOCAL_AND_H100.md` and
> `reports/readiness/full-suite.json`. Historical evidence below retains its original
> scope; it must not be read as acceptance of the new code.

# Foundation and collection implementation

## Shared continuation encoding — implemented, awaiting user validation (2026-11-20)

After the choice-only repair, the user's 7B preflight failed with
`Candidate merges with prompt boundary; resolve tokenization`. The remaining
full-string re-tokenization assumptions were in numerical scoring and candidate
archive reconstruction. Both now use `models/continuations.py`: preserve the
prompt IDs, append separately encoded answer IDs, check exact decoded continuation
and compose character offsets. Choice readout uses the same validator and still
requires one non-special label token with distinct, verified IDs. There are no
Qwen-specific branches or prompt/spacing changes.

Numerical scoring validates a common prefix and continuation masks before forward
execution, keeps the complete menu, and sums every answer token's log probability.
Replay validates token IDs, offsets, rendered text, prefix length and the versioned
encoding convention. Candidate encodings are retained in score records and handoff
positions even with prompt-only residual capture; storage estimates include them.
Source identity changes prevent resuming an earlier implementation as this run.

Added offline regressions for BPE punctuation/number merges, both spacing modes,
negative/decimal/fraction answers, Unicode character offsets, invalid continuations,
bad scoring masks, corrupted replay metadata, batching and summed-token scores.
The full-menu capture/preflight/interruption/resume/handoff regression now uses a
merging HF/BPE tokenizer. **No tests or model execution were run by the agent.**
Static AST parsing passed for all ten changed Python files; edited Markdown
code fences are balanced. These checks do not establish runtime acceptance.
The earlier 37 passing user tests do not certify this patch. See the updated
[M1 guide](../../plans/LOCAL_M1_MAX.md#qwen-label-boundary-repair) for focused tests
and a fresh one-unit preflight; actual 7B acceptance remains outstanding.

## Qwen label-boundary repair — implemented, awaiting user validation (2026-11-19)

The user reported `Label merges with prompt boundary` using the resolved 7B
config with `leading_space: false`; the suggested spaced variant then failed
because `' 1'` is multiple tokens. The original choice check incorrectly required
canonical re-encoding of prompt+label to preserve the prefix. Single-token choice
readout instead scores a label ID after an already-tokenized prompt.

`label_ids` now verifies exact decoded continuation of that fixed prefix while
retaining single-token, distinct-ID, non-special-token and pinned-ID checks.
The prompt/prefill, one spacing convention per model and scientific settings
are unchanged. Keep the existing unspaced exploratory config. Numerical
teacher-forced candidate encoding and continuation masks are unchanged.

Resolution checks all label sets under the rendered chat/prefill; collection
loads the tokenizer and validates selected prompts/candidates before loading
weights. Early preflight failures now persist `FAILED` with the reason.
Regression coverage was added for an offline HF/BPE tokenizer with punctuation
merges, invalid decoded continuations, resolver refusal, and failure before
weight loading. Static AST parsing passed for the eight changed Python files;
these tests have **not been run by the agent**. The user's earlier
37 passing tests precede this patch and do not validate it. Actual 7B preflight
still needs to pass. User commands: [M1 guide](../../plans/LOCAL_M1_MAX.md#qwen-label-boundary-repair).

## Independent M1 exploratory collector — implemented, not executed (2026-11-19)

Implemented the next bounded v1.2 collection milestone:

- Lazy CPU/native-MPS/single-GPU CUDA discovery, explicit compute precision,
  memory headroom and backend-specific synchronization/accounting. Silent MPS
  CPU fallback and disabled allocator limits are rejected. Model loading no longer
  hardcodes bf16 for exploratory runs; study precision remains bf16.
- User-invoked metadata/tokenizer resolver through `step00_setup.py`, with exact
  revisions, architecture dimensions and label IDs. No pinned checkpoint has
  actually been resolved by the agent; the resolver command must run first.
- Separate exploratory stimulus construction, deterministic whole-dependency-unit
  subsets and recorded selection. Full linked menus and numerical grids remain
  intact. Raw exploratory collection no longer invokes legacy screen/scorer
  prerequisites and cannot be consumed as primary gate PASS evidence.
- Eligible sequestered early residual capture, float32/float16/bf16 storage,
  cache-size estimation/logging, bounded shards and resumed-shard verification.
  Preflight checks capture-on/off readouts and choice readout replay from saved
  normalized states; actual hardware/checkpoint acceptance remains outstanding.
- Complete numerical token scores and candidate probabilities, deterministic
  answer/tie records, per-run preflight identity, progress/interruption/resume,
  and an integrated portable exploratory handoff with exact selected prompt joins.
- Platform-specific dependency locking with a collection-only direct dependency
  list, leaving the legacy lock untouched. No tested platform lock is claimed.

New `test_local_collection.py` covers synthetic CPU collection/capture/preflight,
complete numerical menus, interrupted/resumed runs, corrupt shards, selection and
split protection. `test_runtime_mps.py` is opt-in for user-run tiny-Qwen CPU/MPS,
batch/single and archived-readout comparisons. Existing configuration regressions
were adjusted for bounded capture. **None of these new/changed tests has run.**
The previous 18-test report belongs to the earlier increment and does not certify
this source revision. Static Python syntax checks are not runtime acceptance.

The development example uses eight gain units, four frames/both orders and linked
CE questions: 64 choice prompts plus eight numerical prompts with 21 candidates
each. All values are explicit exploratory example settings, not adopted scientific
defaults. The runbook starts with an explicit two-unit subset (18 prompts). It
records prompt residuals; an explicit `all_candidates` mode also records numerical
continuations. No duration, model result, activation or causal finding is claimed.

See [the M1 runbook](../../plans/LOCAL_M1_MAX.md) for exact user-run test, lock,
model-resolution, generation, preflight, collection and resume commands.
Still outstanding: user validation, actual M1 checkpoint acceptance, joint
transcripts, full component capture, study-owned scorers/full-design resolution,
broader backend/model support and later scientific stages. The separate SAE/path
package remains deferred. No package-local documentation directory was recreated.

## Documentation relocation (2026-11-19)

At the user's request, the four package `docs/` files now live outside the
publication package: command/configuration/M1 guides under top-level `plans/`,
and the artifact handoff contract under top-level `context/`. The package proposal
was byte-identical to the authoritative `context/proposal.md`; that single
top-level copy is retained and the duplicate removed. Empty package `docs/` and
`context/` directories were removed. Links and instruction paths were updated.

`config/source_manifest.json` now pins the external proposal path/checksum. Freeze
assembly binds that checksum through the source manifest instead of copying the
proposal into the package; finalization/frozen verification recheck the declared
sources. A study checkout therefore still needs the external proposal at the
recorded sibling path, and fails explicitly if it is unavailable. The published
package does not embed the proposal. Frozen artifact paths remain confined to the
package. No existing freeze was present or modified.

Source-manifest hashes were reconciled for the authorized instruction/path edits.
The prior 18-test result remains historical evidence for that earlier revision.
A regression check for altered/missing external proposal files was added but
**not run**; the no-agent-tests instruction remains in force.

## v1.2 continuation — configuration and handoff foundation (2026-11-19)

Implemented collection Python/file/CLI resolution, strict dotted overrides,
configuration-only YAML output, explicit blockers for unimplemented collection
modes, resolved run snapshots, dependency-lock/source identity, and a versioned
artifact handoff envelope with checksum/path/coverage validation. Added regression
tests in `test_run_config.py` and `test_handoff.py`. See
`../plans/V1_2_CONFIGURATION.md` and `../context/ARTIFACT_HANDOFF.md` for scope and limits.

Validation: the user subsequently ran all three focused suites and supplied their
complete verbose terminal output: **18 tests passed, no failures/errors/skips**.

| Suite | Passed | Reported duration |
| --- | ---: | ---: |
| `tests/test_run_config.py` | 8 | 0.021 s |
| `tests/test_handoff.py` | 4 | 0.013 s |
| `tests/test_execution_config.py` | 6 | 0.016 s |

The attributable record is
[validation/v1.2_configuration_user_tests.json](validation/v1.2_configuration_user_tests.json).
The source hash, dependency versions and execution timestamp were not supplied;
they are not invented. This validates the focused configuration, handoff-envelope
and execution-switch regressions, not full W0/W1 acceptance, MPS inference or
residual fidelity. The original-scorer test still tests obsolete implementation;
passing it does not reinstate that requirement.

The agent performed only source/document inspection and static checks, including
syntax parsing and verification of the four source snapshots. The earlier
`v1.2_configuration_static_review.json` remains unchanged as a historical record
of that earlier check; the user-test report adds subsequent evidence. The user
explicitly instructed the agent **not to run tests** and will manage tests,
dependencies and iteration in Cursor. No agent installs or model runs occurred.

Remaining: baseline/platform acceptance, separate tested locks, scorer replacement,
resolved designs, MPS/NVIDIA runtime work, joint and early-capture collection,
complete action-configuration parity and payload-level handoff integration.
At that earlier increment, collection remained H100-only and capture-off; the
new independent runtime implementation is described above. Handoff envelope
integrity is not replay/scientific acceptance. HUMAN-0 is settled by v1.2 §3:
retain Python execution switches instead of a separate HUMAN-0 YAML approval.
Do not ask the user to decide this again; later HUMAN checkpoints still apply.
The earlier clarification question was redundant. No checkpoint authorization
was created by this pass.

The user's next requested milestone is a fast, explicitly exploratory subset on
M1 Max, with a small model and residual archives for subsequent separate-package
SAE/path-patching development. At that earlier inspection, the collector rejected
MPS/non-bf16/capture and lacked subset selection. Those independent-collector
paths are now implemented pending validation, and the small-model metadata must
still be resolved by the user. See [the M1 guide](../../plans/LOCAL_M1_MAX.md)
for the current commands and acceptance sequence. No completed archive is claimed.
A small archive is development material,
not sufficient SAE-training data or causal evidence by itself.

The following sections are historical implementation records. Their claims that
the original scorer must be recovered are superseded by the explicit v1.2 user
amendment; source implementation of that replacement is still pending.

## Execution configuration amendment

At the user's request, HUMAN-0 YAML approval has been replaced by Python settings
in `src/y1/config.py`: `ENABLED_STEPS` for command/action switches and
`ADDITIONAL_MODEL_CONFIGS` for the additional behavioral-screen models. All current
CLI dispatch paths check the switches. Original scorer provenance/tests, later
checkpoints and scientific prerequisites remain enforced. Freeze assembly records
`config.py` instead of requiring `decisions/HUMAN-0.yaml`. Earlier HUMAN-0 approval
references below describe the previous implementation. Its six execution-switch
regression tests subsequently passed in the user-run validation recorded above.

## Latest pass: additional Stage 0 components

Added CPU behavioral value/noise fitting, clustered pilot CV and joint bootstrap,
Bradley–Terry mixtures with unseen-item refusal, behavioral gate/report commands,
original-scorer API bindings and read-only import tooling, dataset conversion and
profile summaries, seeded splits, cell/uncertainty/confound checks, pilot power
simulation, disposable pyvene timing and budget reporting, environment locking,
and candidate/final freeze assembly with signed-hash checks.

**No project code, tests or installs were run in this pass**, at the user's request.
The new tests and commands need validation in the user's clean venv. Previous
fixture results do not validate this code. See `TESTING.md` and
`../plans/STAGE0_COMMANDS.md` for exact handoff instructions.

This is not a claim that Stage 0 is ready to execute. The original scorer and its
synthetic-test API remain unavailable. Scientific choices in the gap register are
still unresolved; notably free-item mixture prediction on unseen lotteries and the
formal ordering-mixture transitivity comparison. Final donor coverage/selection,
model-selection evidence and all checkpoint/GPU acceptance also remain required.

The earlier P0–P4 implementation record follows for context; its statement that no
statistical code existed described the earlier pass, not the additions above.

Implemented: package/config schemas; provisional gate config copied from PLAN;
source hashing, parameter ledgers, checksummed JSON/Parquet and safe resume;
split/freeze/approval guards; algebraic stimulus constructors and quota selection;
choice and complete answer-grid scoring; offset-based sites and model adapters;
bounded bf16 residual shards/readers; scorer access checks; study build, setup,
dry-run, H100 preflight and collection entrypoints.

This is infrastructure implementation, not completion of P0–P4 acceptance or Stage 0.
No study model was queried, no training ran, and no study residuals were collected.
No human decision files were created. The actual study configs remain unresolved.

| Work package | Implemented | Remaining acceptance |
| --- | --- | --- |
| P0 | Layout, schemas, gate report writer, gate config, source/decision audit | Fully resolved and tested dependency lock, resolved configs and HUMAN-0 |
| P1 | Exact formal construction, IDs, full seeded ledger, atomic records, Parquet, split guards | Final scientific design and full study-size audit |
| P2 | HF adapters, readouts/sites, architecture capture maps, streaming writer and lazy reader | Compatible HF integration, all named checkpoint/tokenizer tests, actual GPU checks |
| P3 | All independent family constructors; linked CE; deterministic selection/rounding/relation tests | Approved secondary wording and coverage design, dataset-specific coverage/power checks; fit-dependent cells await P5/P7 |
| P4 | Resumable inference, H100 preflight, scorer provenance boundary | Original scorer and its tests, HUMAN-0, actual H100 execution |

The fixture test suite is the local engineering evidence. Its HF integration test
must run without skipping in the target environment. `reports/setup.json` records
the unresolved configuration checks; `reports/gates/HUMAN-0.json` records the stop.
No later statistical, causal or circuit work is included.

The dependency file pins direct requirements but is explicitly provisional; it is
not falsely presented as a fully resolved, tested Linux/CUDA lock. Pyvene 0.1.8 was
checked against its [published release](https://pypi.org/project/pyvene/0.1.8/).

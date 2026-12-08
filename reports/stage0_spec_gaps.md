> December 7, 2026 audit: current completion gaps are consolidated in the authoring
> workspace's `plans/v2.5-plan.md`. The table below is historical. In particular,
> synthetic power-result validation exists but the production evidence producer
> is missing; `cell2_filter.pair_tail_limit` is absent and blocks pair construction.
> Full fit settings, DEF-17 prediction, MPI settings, later joint policies, GPU
> acceptance and end-to-end batch orchestration remain open. Stage organization
> adds no scientific acceptance or execution authorization.
>
> 2026-11-23 AI-design resolution: full Step 1a templates/families/coverage and
> the pilot joint policy are populated under the user's explicit authorization.
> See `../plans/STUDY_DESIGN.md` and current `reports/readiness/sweep-local.json`.
> Historical empty-design/pilot-policy blockers below are superseded. Scientific
> power, fitting, later history policies and analysis acceptance are separate.
>
> 2026-11-23 superseding update: Qwen14B is configured as the additional screen
> entry; all six named proposal checkpoints are mandatory in `full-sweep.yaml`.
> Cloud rehearsal configs were replaced with local-only configs. Missing model
> assets, study design, scientific history policies and later analysis remain
> blockers. See `reports/readiness/sweep-local.json` and `../plans/CLOUD_STARTUP.md`.
>
> 2026-11-23 cloud configuration update: master_seed=20261119, the primary Qwen7B
> revision/tokenizer, and study-pilot H100 runtime fields are populated. Templates,
> family coverage and additional screen-model selection remain unresolved.
> `../plans/CLOUD_STARTUP.md` provides the separate eight-problem independent/joint
> rehearsal. Its checks do not establish full-study readiness.
>
> 2026-11-23 update: the original-scorer-repository requirement below is historical
> and superseded by the November 19 amendment. Study-owned scorers, joint collection,
> dense component recording and exploratory search now exist. Current implementation
> scope and outstanding acceptance are in `../plans/V14_LOCAL_AND_H100.md` and
> `reports/readiness/full-suite.json`. Historical evidence below retains its original
> scope; it must not be read as acceptance of the new code.

# Stage 0 unresolved settings

Latest continuation: independent CPU/MPS exploratory collection, early residual
capture, whole-unit subsets, per-run preflight/resume and portable export now have
implementations. Their new tests and actual hardware/checkpoint acceptance remain
unexecuted. User-run commands are in `../plans/LOCAL_M1_MAX.md` (relative to the
package). The exact checkpoint is resolved by a user-invoked metadata command;
the agent has not downloaded or accepted it. Joint/component recording and the
scientific scorer/design gaps remain open. Historical runtime blockers below now
describe the pre-implementation state, not the new source capabilities.

v1.2 continuation (2026-11-19): the register below preserves historical gaps.
G02's original-repository requirement is superseded by
`decisions/USER-2026-11-19-evaluation-scope.yaml`; implement and validate study-owned
source-grounded scorers instead. G07/G08 now require M1 and deployed NVIDIA
acceptance, eligible early capture and the v1.2 recording contract. G01's original
screen roster and HUMAN-0 wording must be read with the v1.2 plan and the current
execution-switch clarification. None of those revisions constitutes acceptance.

The new configuration resolver and handoff envelope do not resolve scientific
design settings, MPI cycle aggregation, the DEF-17 unseen-lottery issue or the
additional checkpoint roster. The user ran the configuration, handoff and
execution-switch suites: 18 tests passed, with evidence in
`reports/validation/v1.2_configuration_user_tests.json`. This does not resolve
these design gaps or establish MPS/recording acceptance. HUMAN-0 uses Python
switches under v1.2 §3; no separate HUMAN-0 approval file is needed. The agent
remains prohibited from running tests; the user owns execution and Cursor iteration.

These gaps block dependent study execution, not local infrastructure tests.
No scientific default or human approval has been fabricated.

The follow-up pass adds code for analysis, profiles, pair checks, timing and freeze,
but does not resolve these scientific choices or run any code/tests. Scorer import
and binding tools are now available; the original source and synthetic-test API
are still required. Full contracts are in `../plans/STAGE0_COMMANDS.md`.

Additional choices made explicit by the implementation: the response likelihood,
contextual link, random-parameter distribution/quadrature and position adjustment,
fit bounds/starts, calibration bins, modal/hit-rate ties, valid-mass aggregation,
SEU wording-to-form mapping, prespecified coherence dataset, pair cancellation
limit, and numerical optimizer/power settings. None has a study default here.

| ID | Source | Affected work | Required resolution | Status |
| --- | --- | --- | --- | --- |
| G01 | PLAN HUMAN-0, DEF-19 | Study inference | Human chooses 1–3 extra screen models and signs HUMAN-0 | Open |
| G02 | PLAN DEF-24 | Scorer integration/HUMAN-0 | Supply original `andrews_scorers.py`, source commit and its synthetic tests; vendor read-only | Open; no scorer reimplementation |
| G03 | PLAN §2.3, DEF-4 | Model loading/labels | Pin model and tokenizer commits; verify dimensions for scale models and each single-token label convention; select leading space from paired pilot observations | Open |
| G04 | PLAN structured-generation contract | Study stimuli | Resolve master seed, domains, strata/quotas, contrasts, exclusions and selection limits for each family | Open; fixture settings are not defaults |
| G05 | PLAN Step 1a, DEF-4 | Prompt acceptance | Resolve secondary templates and base-model few-shot wording; explicit profile wordings, fixed roles and stated/omitted SEU forms | Open |
| G06 | PLAN Step 1a | Budgets/beliefs/mixed items | Resolve loss bounds, continuous distributions/ranges, rounded intersection strata, Afriat dataset multiplicity, partition semantics/event quotas | Open |
| G07 | Implementation P0/P4 | GPU acceptance | Resolve complete transitive Linux/CUDA dependency lock and verify it on H100; choose explicit batch/storage limits, verify actual checkpoints/tokenizers | Open |
| G08 | Implementation P2, PLAN §11.1 | Study archive | Validate all architecture maps on real HF models; specify authorized trajectory IDs/lengths, metadata/temp/I/O budget and shard payload limit | Infrastructure tested on a local Torch fixture; study blocked |
| G09 | PLAN DEF-1/2, Step 1b | Confirmatory collection | Pilot fits and finalized 360/120/120 split manifest before train/validation inference | Later P5/P7 work |
| G10 | PLAN C3, DEF-3/17 | Fit-dependent builders | Resolve likelihood/noise/mixture conventions, fit provenance and pair-level cancellation criterion | Later P5/P7 work; not invented |

The target repository has a real initial commit. The implementation is uncommitted;
a future freeze must record the final source revision, not reuse the initial commit
as if it contained this implementation. Runtime identities also hash package source.

Local environment limitation: native Torch works under ARM, but Transformers 4.57.6
rejects installed huggingface-hub 1.8.0. Attempting to install the compatible pinned
version failed because this shell cannot reach the package index. No global packages
were replaced. The HF integration test records a skip; this is not GPU acceptance.

An arithmetic check corrected PLAN §1.1's rounded TK value from 0.2398 to 0.2397:
the formula yields 0.23973132165063155. The proposal's displayed payoff value 59.9,
scientific design and all thresholds remain unchanged.

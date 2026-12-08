# Stage 0 implementation and H100 collection plan

Status: P0–P4 infrastructure has been implemented in this repository; acceptance remains blocked on resolved study settings, scorer/HUMAN-0, dependency validation and actual GPU checks. See that repository's `reports/implementation_status.md`. Stage 0 and GPU readiness are not complete.

## 1. Scope and authority

Implement Stage 0 of [PLAN.md](PLAN.md), including its seeded-stimulus and full-residual-archive amendments. Follow `AGENTS.md`, `../context/proposal.md`, and PLAN source precedence. Numeric scientific thresholds and counts come from PLAN and then `config/gates.yaml`; do not duplicate them as independent constants in code or this checklist. The current working plan is `plans/PLAN.md`; correct the stale `context/PLAN.md` references in AGENTS.md when implementing repository setup, without altering its operating rules.

The collection workload is fixed-weight inference: no fine-tuning, optimizer on model weights, free generation, chain of thought, or training checkpoints. Behavioral curve/noise fitting is a separate statistical analysis. The existing DEF-18 DAS timing benchmark fits an intervention instrument with the language model frozen; it is a separate explicit command, never a side effect of inference. It remains a Stage 0 requirement unless explicitly amended; an inference-only collection run does not imply that benchmark or the whole stage is complete.

Stage 0 collects permitted behavioral data and prepares a reproducible experiment. Residual collection on study prompts begins in Stage 1 after HUMAN-2; held-out test collection waits until Step 8 and HUMAN-4. Build the archive machinery now and validate it using synthetic tensors/a tiny local model. Do not implement later-stage causal analyses or launch their data collection as part of this plan. Profile-only tasks remain behavioral under the current specification.

## 2. Build order and milestones

Implement these packages in order of dependency. They are engineering work packages, not additional scientific stages or approvals. Checkboxes remain unchecked until the named acceptance evidence exists.

| Package | Deliverable | Depends on |
| --- | --- | --- |
| P0 | Repository, source/decision audit, executable configuration contracts | None |
| P1 | Artifact schemas, seed/parameter ledger, protected split handling | P0 |
| P2 | Model adapters, deterministic scoring, streaming residual infrastructure | P1 |
| P3 | All Stage 0 stimulus generators and coverage tests | P1; P2 for tokenizer checks |
| P4 | Vendored scorer integration, inference orchestration, H100 preflight | P2–P3, HUMAN-0 |
| P5 | Pilot fitting, uncertainty, behavioral gates | P4 |
| P6 | Rationality profiles and synthetic-agent checks | P4 |
| P7 | Model-specific pairs, split manifest, confounds and C3 | Pilot portion of P5 |
| P8 | Pilot-only DAS timing and budget report | Pilot stimuli, P2, HUMAN-0 |
| P9 | Power, final selections, freeze and HUMAN-2 handoff | P5–P8 |

**First implementation:** P0/P1, followed by one vertical slice: seeded pilot lottery → ledger → rendered prompt → tokenized input → label scores → persisted row → exact regeneration. This slice validates the interfaces; complete every required stimulus family and acceptance check before claiming general Stage 0 readiness.

**Dependency within the study:** build Step 1a stimuli → collect and fit pilot behavior with Step 2 → prepare Step 1b splits/pairs using pilot fits → resume Step 2 on only train/validation behavior → finalize gates and Step 1b acceptance → Step 3. Do not score the unsplit pool of confirmatory prompts while waiting for the split manifest. Model-dependent pairs use candidate models' pilot fits; final model selection is at Step 3. This staging implements DEF-1/DEF-2 without using test behavior.

## 3. P0 — Repository and configuration contracts

- [ ] Create PLAN §2 layout, package metadata, `src/econ_interp/`, `scripts/`, tests, and artifact/report directories. Record a real source-control revision; if git metadata is unavailable, report that as a freeze blocker rather than fabricate `git_commit`.
- [ ] Pin a tested dependency set in `requirements.lock`, including the specified HF, pyvene, numerical, dataframe and safetensors tooling. Verify the lock on the target Linux/CUDA environment; no vLLM or implicit quantization substitution.
- [ ] Materialize provisional `config/gates.yaml` from PLAN Appendix C, with schema validation. All gates read it. Changes before freeze remain recorded; after freeze hash mismatch fails.
- [ ] Define schemas for `config/stimuli.yaml`, `config/models/*.yaml`, and `config/experiment/stage0.yaml`, including seeds, paths, selected tasks, run phases, model revision, scoring/capture modes, batching and shard configuration. Reject missing required fields and unknown keys.
- [ ] Implement the PLAN §2.4 gate-report writer and decision-file checks. Preserve PASS/FAIL/BETWEEN/UNRESOLVED semantics. A signed HUMAN decision is supplied by the human, never generated as approval by code.
- [ ] Maintain `reports/stage0_spec_gaps.md`: source reference, affected task, unresolved choice, required resolution, and status. Stop the affected work on missing scientific choices; proceed with independent infrastructure. On an actual proposal conflict, follow SPEC-CONFLICT/NOGO recording and stop rules.

Acceptance: configuration and gate reports validate; missing approvals, changed frozen inputs, and unresolved required settings prevent dependent execution. Existing proposal arithmetic is represented by every row of `tests/test_golden.py`.

## 4. P1 — Reproducibility and artifact contracts

- [ ] Define typed formal records for lotteries, menus, budget datasets, event partitions, paired contrasts, and rendered prompts. Store numeric values before formatting, exact logical relations, role, template/frame/order/label mappings, and candidate answer strings.
- [ ] Implement PLAN §4's seed/parameter ledger. Store master/derived seeds, RNG and package versions, complete resolved parameters, actual draws, derived values, rejected candidate IDs/reasons, generator/config/template hashes, and pilot-fit provenance where applicable. Determinism must not depend on worker scheduling.
- [ ] Give each economic problem, matched set, prompt variant, candidate trajectory, and run a stable ID. Maintain explicit joins between ledgers, stimuli, scores, fits, reports, and activation shard indexes.
- [ ] Store columnar stimuli/results and JSON manifests with checksums. Write completion records atomically; incomplete files are not completed work. Resume only when model/config/input hashes match; avoid duplicate records.
- [ ] Implement split-aware loaders before GPU inference. Deny test records in all Stage 0 scoring, cache, plotting, and analysis entrypoints. Keep variants together; record connected donor/recipient components for clustered resampling. Construction metadata does not authorize evaluating test responses.
- [ ] Treat specification-approved sampling of stored response distributions separately from model generation; record those analysis seeds too.

Acceptance: repeated generation reproduces exact formal parameters and prompt bytes; interrupted writes/resume do not lose or duplicate records; attempts to pass test IDs into Stage 0 jobs fail before model execution. Identical seeds across different recorded software versions do not alone establish reproducibility.

## 5. P2 — Models, scoring, and residual infrastructure

### Adapters and readout

- [ ] Implement `models/adapters.py` and `registry.py`; model-specific module paths, dimensions, revisions, chat conventions and label mappings stay in the registry/configs.
- [ ] Load one model at a time in bf16 with eager attention. Use evaluation mode and inference mode for collection. Record model/tokenizer revisions and actual device/runtime details.
- [ ] Implement DEF-4 chat rendering and pilot-only leading-space selection. Assert single-token labels for each required label set; preserve option-to-label mappings when order changes.
- [ ] Locate option lines, numeric spans and answer positions via character offsets (DEF-5), accounting for merged punctuation/newline tokens and chat wrappers. Capture alignment failures rather than guessing positions.
- [ ] `readout/choice.py`: store full-vocabulary valid-label mass, label logits, A-minus-B gap and conditional label probabilities at the correct answer position. No sampled choices or generated text.
- [ ] `readout/teacher_forced.py`: score every allowed answer string using summed continuation log-probabilities and normalize across the specified candidate grid. Test multi-token candidates, prompt/candidate token boundaries and padding; no length normalization or candidate pruning unless specified.
- [ ] Confirm scoring matches between single-item and batched runs within a documented numerical tolerance, with no changes to the underlying economic condition. Numerical test tolerances are engineering checks, not scientific gates.

### Archive capability, built now and enabled only at permitted stages

- [ ] Implement the complete boundary contract in PLAN §11.1: every non-padding input position at embeddings, decoder residual boundaries and final normalized readout state. Resolve actual boundaries per architecture; do not substitute only three positions or reduced-dimensional projections.
- [ ] Stream detached bf16 tensors into bounded safetensors shards through bounded CPU buffers. Avoid retaining all layer outputs on GPU. Backpressure the collector if disk writes lag; never discard tensors silently.
- [ ] Persist input tokens, masks, offsets, actual lengths, boundary/module names, shapes, intervention/candidate identities and ledger/result links. Deduplicate identical boundaries while preserving their aliases in metadata.
- [ ] Estimate disk footprint from actual tokenized lengths and selected boundaries, including metadata/temporary space; log before capture and refuse without adequate capacity. Capture mode must never silently turn on for Stage 0 study jobs.
- [ ] Implement shard readers that select prompt/token/layer slices without loading the archive at once, verify checksums, and join stimulus factors and label scores for downstream visualization. Derived figures/projections are separately versioned; exploratory names and split restrictions apply.
- [ ] Verify on tiny-model fixtures: capture on/off preserves scores, tensors reconstruct the expected boundaries, final-state readout agrees with model logits, padding/lengths are correct, resume works, and memory is bounded. No study-model internal plots during Stage 0.

Acceptance: `test_tokenization.py`, `test_sites.py`, readout and archive tests pass. Archive schema is ready for downstream tools; this does not claim the model represents utility or authorize a Stage 1 run.

## 6. P3 — Seeded generators for every Stage 0 task

Implement `stimuli/lotteries.py`, `frames.py`, `templates.py`, `profile_items.py`, `pairs.py`, `splits.py`, and `confounds.py` against the structured-generation contract in PLAN §4. Numbers are generated from recorded seeds and constraints and then interpolated into fixed templates. Freeze stored items before confirmatory execution.

| Generator | Construction and validation deliverable |
| --- | --- |
| Gain/pilot/base lotteries | Configured probability/payoff sweeps and strata, sure/risky B balance, exact valid distributions; broad pilot coverage and separately protected confirmatory base IDs |
| Mixed/loss lotteries | Matched probability, gain and loss changes; loss-domain restrictions and provenance for behavioral CPT analysis |
| Dominance | Formal distribution-level dominance proof/check, improvement factors and counterbalanced labels/orders |
| Independence | Common-ratio and common-consequence quadruples derived algebraically, retaining base menus and transformation parameters |
| Transitivity | Three fixed lotteries and their three linked pairwise menus, with shared identities across presentations |
| Decoy/regularity | Asymmetrically dominated decoys, paired control/expanded menus, before/after positions, exploratory artifact labels |
| Afriat | Seeded continuous prices in declared strata, rendered-price bundle conversion, budget intersections, state probabilities, fixed role and linked wordings |
| SEU | Three-state price datasets, required allocation grid and paired stated/omitted-probability versions; preserve dataset boundaries |
| Dutch-book beliefs | Finite atomic partition, algebraic related events, event-incidence matrix, complements/intersections/unions and compatible scorer inputs; preserve whole batches |
| CE/preference reversal | Fixed answer-grid enumeration and EV-matched high-probability/high-payoff pairs; stage/split-aware linkage to source lotteries |
| Certainty and cells/diagnostics | Builders accepting pilot fits and uncertainty draws; instantiate only when P5 provides them, with existing matched-contrast constraints |
| Frames/templates | Mechanical units/fraction/label/order transformations and versioned wording; exact identity of the underlying problem |

- [ ] Validate counts, support/grid membership, complete matched sets, rounding, coverage quotas, factor invariants, token-length alignment, uniqueness and variant linkage.
- [ ] Produce `artifacts/stimuli/design_manifest.json`, the parameter ledger, stimulus tables and `reports/stimuli_coverage.json` before inference. Candidate rejection/coverage failures are visible, not replaced with unstructured random draws.
- [ ] Do not expand fixed sample counts to obtain full Cartesian coverage. Resolve infeasible declared coverage and unspecified domains before generating that family.

Acceptance: all required stimulus families have deterministic fixtures and formal validity tests; a dry run can enumerate eligible prompts and answer candidates without accessing model weights or test outcomes.

## 7. P4 — Scorer access, inference orchestration and first H100 run

- [ ] Obtain `andrews_scorers.py` with its source commit, vendor read-only, record its checksum and run its supplied synthetic-agent tests. Do not independently recreate CCEI/E/L(p) implementations when the dependency is unavailable.
- [ ] Obtain signed `decisions/HUMAN-0.yaml` covering scorer access and additional behavioral-screen models. Stop at HUMAN-0 if unmet.
- [ ] Implement bounded, resumable inference batches keyed by stable prompt IDs. Keep scoring separate from fitting so data can be analyzed on CPU without rerunning the GPU. Record failures and incomplete grids; do not silently score partial candidate sets.
- [ ] Resolve the actual H100 device/VRAM variant and runtime, model access and disk path. Check available GPU memory, RAM, writable disk, dependency compatibility, and pinned checkpoint availability. Do not infer capacity solely from parameter count.
- [ ] Measure peak VRAM and throughput on permitted representative prompts, including longest eligible sequences and largest candidate grids. Tune batch/candidate microbatch size without changing stimuli. No truncation to make a run fit. If one-item inference cannot fit, report that model as not runnable under this configuration; do not silently quantize or replace it.
- [ ] Produce `reports/h100_preflight.json`: device/runtime identity, model/revision, tested lengths/batches, measured peak memory, throughput, input/config hashes, disk estimate and resumability check. Persisting residuals is independently capacity-tested on permitted fixture data; behavioral readiness is not proof of residual-capture capacity.
- [ ] Keep actual H100 timing separate from A100 planning units. Do not use an assumed conversion factor to claim compliance with the A100-hour budget.

**H100 behavioral-ready milestone:** P0–P4 acceptance, resolved task settings and HUMAN-0 are complete. At this point pilot and independent profile behavior can be collected before P5–P9 are finished. Confirmatory train/validation behavior additionally requires the P7 split manifest. No study residual archive is produced by Stage 0 inference commands.

## 8. P5 — Behavioral fitting and selection

- [ ] Implement the specified EV, CRRA, rank-dependent TK weighting, mixed-domain CPT, probabilistic priority heuristic, single-cue baselines and mixture-of-orderings models in `behavior/`. Implement both prescribed noise models and position terms; verify definitions against the cited primary sources before coding unspecified details.
- [ ] Keep model-weight inference fixed; fit statistical parameters from stored pilot/train scores on CPU where appropriate. Document the response target and likelihood convention; unresolved conventions block fitting rather than receiving silent defaults.
- [ ] Pilot phase: problem-clustered CV, family/noise selection and joint parameter bootstrap. Persist folds, fit configuration, convergence results, uncertainty draws and seeds.
- [ ] Supply pilot-fit outputs to P7, then resume with train/validation scoring. Apply DEF-2 training/evaluation boundaries and prevent validation/test inputs from entering training routines.
- [ ] Implement C2 valid-label mass, utility-vs-rivals, family, mixture and certainty gates, with primary-first and per-template reports. Include calibration/hit rate/log loss, model/template exclusions, and the explicit EV branch or descriptive-fit qualification as applicable.
- [ ] Ensure mixture predictions are defined for the evaluation items; resolve the pilot-only free-item-score versus new-item evaluation issue before running that comparison.
- [ ] Use `analysis/bootstrap.py` with PLAN cluster definitions, B-type stratification and configured resample counts. Report insufficient/failed fits explicitly; do not select favorable seeds.

Acceptance: mathematical/golden and synthetic-parameter tests, leakage tests and gate-boundary tests pass; stored behavior alone reproduces fits/gates; C2 reports and `fits.parquet`, `bootstrap_draws.parquet`, `behavior_report.md` exist.

## 9. P6 — Rationality profiles

- [ ] Wrap the vendored scorer with the exact rendered-budget/event conversion; integrate exact GARP, MPI, CCEI, E and L(p) through its supported APIs.
- [ ] Run the required EU, non-SEU, coherent/incoherent reporter and random-chooser checks before accepting each index. Use the prescribed seeds/counts and report power failures via existing branches.
- [ ] Implement independence, weak stochastic transitivity, dominance and regularity measurements on intact linked sets. Do not infer a mechanism from these behavioral scores.
- [ ] Compute modal-response and response-distribution-sampled datasets; report ties and the specified summary intervals against random-chooser baselines on the same design.
- [ ] Emit `profile.parquet`, synthetic-power results and the coherence report. Apply the prescribed most-coherent/descriptive-fit branch if necessary; do not treat secondary profile results as rescue gates.

Acceptance: scorer tests and formal conversion fixtures pass; random baselines use identical menus; the coherence precondition is available before Stage 1. Complete remaining profile outputs for this full Stage 0 deliverable even where PLAN permits them to finish later.

## 10. P7 — Pairs, splits and confounds

- [ ] Materialize the prescribed split manifest before any confirmatory behavioral scoring, with all variants linked to their problem split. Persist it for Step 2 to consume; reject split regeneration based on outcomes.
- [ ] Use only candidate-model pilot fits to select near-indifference recipients and build Cells 1–4, cross-frame pairs, heuristic diagnostics, dissociation/curvature/long-shot subsets, CE links and the prescribed training-pair pool.
- [ ] Enforce donor/recipient constraints, intact matched sets, B-type balance and model-specific token alignment. Do not move donor activations between models.
- [ ] Run single-cue and joint nuisance confound checks, utility/EV/max-payoff correlations, and coverage audits. Use only the authorized construction/fit inputs, never held-out model outcomes.
- [ ] Propagate joint pilot bootstrap uncertainty through C3, including pair-level tail/cancellation checks. Persist draws and rejection reasons; failed filtering cannot silently reduce required counts or loosen gates.
- [ ] Produce C3 gate reports, finalized stimulus/split hashes and cluster manifests. Resume P5 validation behavior/gates on the authorized split IDs.

Acceptance: test split remains unscored; every pair and variant has valid provenance/cluster membership; C3 and confound results meet their specified acceptance or stop with the prescribed report.

## 11. P8 — Required timing benchmark and compute account

- [ ] Implement only the minimal DEF-18 timing harness on pilot stimuli and a random target. Keep pretrained weights frozen; this is intervention-instrument optimization, not LLM training.
- [ ] Run the specified primary/replication-candidate timing jobs only after prerequisites. Retain wall-clock/memory accounting; discard fitted instruments and activation data as required. Do not reuse the benchmark to select a site or claim a scientific result.
- [ ] Recompute compute/storage estimates, including full residual archival I/O for later stages. H100 measurements are reported as H100 measurements; unresolved A100-budget comparison is recorded for HUMAN-1 rather than guessed.
- [ ] If the budget condition triggers, stop at HUMAN-1 and follow the prescribed equal-target cut order. If the user prohibits even fitting this disposable instrument, record that the benchmark requires a plan amendment; do not quietly mark Stage 0 complete.

Acceptance: benchmark/budget report exists, and any required HUMAN-1 decision is signed. The inference CLI never launches this benchmark implicitly.

## 12. P9 — Power, freeze and Stage 0 exit

- [ ] Implement clustered TOST power simulations using behavioral pilot input-swap SD and joint parameter uncertainty, unequal clusters and donor reuse. Evaluate the PLAN-prescribed true shifts; produce C7 and `power_sim.json`.
- [ ] Apply model/family/noise selection and all branches from the completed primary behavioral/coherence reports. Leave unresolved outcomes unresolved.
- [ ] Resolve the DEF register, including paper checks and later-stage settings that must be frozen now; record explicit overrides in the required decision file. Do not implement later-stage analyses just to fill these fields.
- [ ] Prepare `prereg/PREREG.md`, `prereg/frozen.json`, model configurations, stimulus/split/ledger/template hashes, capture configuration and source revision. Record the new full-archive storage plan; do not quote the compact-cache estimates as its storage budget.
- [ ] Present the complete review bundle at HUMAN-2; keep execution blocked until the signed decision exists. Any approved changes require regenerating the affected hashes before finalizing the freeze/tag.
- [ ] Verify `test_freeze.py` catches changes to every frozen input and verifies the decision references the final manifest. Emit a Stage 0 completion summary linking the required artifacts and C2/C3/C7/coherence reports.

Acceptance: Stage 0 deliverables in PLAN Appendix B exist, required gates/branches and signed decisions are recorded, and the approved freeze is internally consistent. The outcome is a behavioral foundation and a frozen utility-or-EV target for the next stage, not an internal localization result.

## 13. CLI contract and run sequence

These are the full Stage 0 entrypoints. Setup, stimulus build and inference collection now have implementations; fitting, profiling, pair construction, benchmarking and freeze remain planned. See the repository README for currently supported commands. Implement one CLI per study step; phases share libraries and artifact schemas.

| Entrypoint | Responsibilities |
| --- | --- |
| `scripts/step00_setup.py` | Configuration/source audit, adapter/token/site checks, scorer checks, device preflight and fixture-only capture checks |
| `scripts/step01a_build.py` | Seeded pilot/base/profile construction, rendering, parameter ledger and coverage report |
| `scripts/step02_behavior.py` | Explicit pilot-inference, pilot-fit, train-validation-inference and evaluate phases; no unapproved automatic transitions |
| `scripts/step02b_profile.py` | Synthetic checks, profile inference and CPU index evaluation as separately resumable phases |
| `scripts/step01b_pairs.py` | Pilot-dependent split/pair construction and confound/C3 acceptance |
| `scripts/step00_benchmark.py` | Explicit DEF-18 disposable instrument timing only |
| `scripts/step03_freeze.py` | Power, review bundle, decision validation and freeze verification/finalization |

Each CLI accepts an experiment config, applicable model config, explicit phase and output root, with dry-run/resume support. It checks source hashes, decision requirements and split eligibility before loading weights. Dry-run reports work counts and storage estimates and does not query a model. Logs and completion manifests identify which families/phases remain incomplete.

Run sequence: setup/HUMAN-0 → build → pilot/profile inference → pilot fitting → pairs/splits → train/validation inference and final behavioral/profile gates → power/freeze/HUMAN-2. Run the separate pilot timing benchmark at its authorized point and stop at HUMAN-1 if required.

## 14. Known settings to resolve before dependent execution

Do not treat this list as permission to invent defaults. Check proposal/PLAN and available decisions first; record only choices still unresolved in the gap report.

- Additional screen models, scorer source/access, pinned model revisions and actual GPU/storage environment.
- Exact secondary wording and family-specific coverage domains, bin/stratum quotas, distributions and seed values; mixed/loss payoff bounds, Afriat price distribution/range, dataset multiplicity and belief-partition content where unspecified.
- Statistical likelihood/optimization conventions, noise distributions and parameter bounds not already defined by the cited models; priority-heuristic applicability exclusions, mixture generalization and formal weak-transitivity comparison details.
- C3 pair-level cancellation criterion and any required numerical tolerance that the authoritative sources have not specified.
- Capture boundary mappings for each selected architecture, permitted trajectories, shard/batch capacities and validated H100 runtime. These are engineering settings, but must be explicit and reproducible.
- Source and unit-consistent compute evidence for the benchmark; the current absence of git metadata, if still applicable, blocks a real commit hash/tag.

## 15. When the GPU can be used

1. **Behavioral collection:** immediately after the P0–P4/HUMAN-0 readiness milestone, with the model passing preflight on the actual H100. This does not wait for all statistical-analysis code or Stage 0 completion. Only manifest-authorized prompts run.
2. **Full residual collection:** after Stage 0/HUMAN-2, when the Stage 1 collection entrypoint passes its archive/space preflight; use already eligible train/validation prompts and persist all configured residual boundaries for offline processing. This plan builds the reusable machinery, not a premature Stage 1 analysis.
3. **Held-out residuals/results:** only the authorized one-time Step 8 run after HUMAN-4, with the frozen winner and input hashes verified.

No calendar completion date or model-fit guarantee is inferred from the H100 name. Readiness is evidenced by the acceptance checks above, and measured throughput determines collection time. Run one approved model at a time without updating its weights; retaining residuals increases disk/I/O requirements even when the model itself fits in VRAM.

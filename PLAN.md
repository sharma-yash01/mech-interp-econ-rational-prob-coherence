# PLAN.md: Y1 "Utility or Comparison?" Execution Plan (for Codex)

**December 9 modular-recovery amendment:** two logical workstreams may continue
across replacement hosts. Spending and host lifetime are operator-managed; there
is no financial admission rule, automatic budget cut or physical allocation-count
cap. DEF-18 records timing/memory/throughput in native measured units. Lambda
stops are operator-initiated; AWS Spot notices trigger bounded drain with periodic
checkpoint fallback. Scientific gates and controls remain unchanged. Authority:
`decisions/USER-2026-12-09-modular-recovery.yaml`.


**December 9 accepted amendment:** user record
`USER-2026-12-09-automation-scientific-spec` authorizes evidence-bound automatic
HUMAN-1–5 transitions, delegated pre-freeze specifications and eligible causal
coverage across the six-model roster. Exact choices are in package
`config/scientific-spec.yaml` and linked fit/binding files; thresholds remain in
`config/gates.yaml`. HUMAN-6 and exceptional NO-GO/conflict/resource decisions
remain human. The cohort Stage 0 freeze and one-time protected test remain.
This supersedes older manual-checkpoint and scale-only scope wording below.
Runtime guards/controller and expanded analysis drivers still require implementation
and acceptance; this amendment does not authorize bypasses or a cloud launch.


Version 1.0, written November 16, 2026. Execution starts November 17, 2026. Headline decision January 4, 2027.

Owner: Yashaswi Sharma (Melady Lab, USC). Study: Y1 (locate step of the MS thesis; formerly P8). Source of truth: "Proposal -- Full" (Y1 Proposal v3, November 16, 2026), referred to below as **the proposal**. Section numbers like "C4" or "D9" refer to the proposal's Appendix C and Appendix D; every threshold and prompt Codex needs is reproduced in this file, so the proposal does not need to be open while executing.

---

## 0. Read this first

### 0.1 Source precedence

| Rank | Source | Owns |
| --- | --- | --- |
| 1 | Frozen preregistration in `prereg/` (created at Step 3) | Everything it freezes, once it exists |
| 2 | The proposal (v3, Nov 16, 2026), especially Appendix C | Y1 design, hypotheses, gates, thresholds, schedule, cut order |
| 3 | This PLAN.md | Task decomposition, engineering, and defaults for points the proposal leaves open (tagged `DEF-n`, Section 1.2) |
| 4 | Thesis Curricula V3.1 | Portfolio and thesis calendar only. Its Y1 gate rows are stale (Section 1.3) |

Do not implement anything from: `claude/P8_lab_design_doc.md` (Oct 23), `claude/v2-proposal.md`, the October 28 proposal, or the Y1 rows of the Curricula gates and success-metrics tables. If this plan and the proposal disagree, the proposal wins; open an issue labeled `SPEC-CONFLICT` and stop that task.

### 0.2 Non-negotiable rules

1. The test split (120 problems) is untouched until Step 8: no activations cached, no metric computed, no plot drawn. The held-out confirmation runs once.
2. No test data choose a seed, rank, site, target, template, prompt, or threshold.
3. All thresholds live in `config/gates.yaml` (Appendix C). After the Step 3 freeze, CI checks the file's SHA-256 against `prereg/frozen.json`; any edit fails the build.
4. Never relax a gate to meet a date. A missed gate shifts later dates.
5. The primary analysis (Section 3.1) is judged first. Secondary analyses (Cell 4, cross-frame, item-level bridges, other listing positions, templates, frames, the replication family) can qualify a primary result and never rescue a failed one. Exploratory analyses (decoy menus, adversarial dominance search, neuron-level locator) carry the label `exploratory` in every file name, table and figure.
6. Probes are correlational. No probe report may use causal language ("drives", "uses", "causes").
7. Every causal result reports: the change in choice logit gap, a cluster-bootstrap 95% CI, its standing against the permuted-target DAS 95th percentile, a matched random-subspace control, the degradation check, and the effect as a fraction of the input-swap effect.
8. Every caching job prints and logs its cache-size estimate (Section 11.1) before it starts and refuses to run without it.
9. Activations are never transferred between models. Cross-family work reruns the full test inside the second model.
10. Y3 must be a config change: no model-specific code outside `config/models/*.yaml` and the adapter registry.
11. Choice readout is the logits of single label tokens at the answer position. No generation, no chain of thought, no sampling for choice.
12. Fitted utility is fit to behavior before any internal analysis. "Represents EV" is never reported as "represents utility".
13. Write a gate report at every checkpoint. Under the December 9 amendment, HUMAN-1–5 require validated evidence-bound policy transitions, not fabricated signatures. HUMAN-6 and NO-GO/conflict continuation remain human decisions; missing prerequisites block execution.

### 0.3 Checkpoints (automatic policy transitions where authorized)

| ID | When | Required action | Record |
| --- | --- | --- | --- |
| HUMAN-0 | Historical setup | Roster/scorer choices settled by recorded user amendments; no new approval. | Existing USER records; no fabricated HUMAN-0 file |
| HUMAN-1 | Technical benchmark | Validate timing, memory and apparatus evidence; no financial gate or scope reduction. | Evidence-bound technical transition and benchmark report |
| HUMAN-2 | Step 3 | Apply declared model/family/noise/branch rules; verify all prerequisites; freeze every configuration/input hash. | Policy transition bound to preregistration manifest |
| HUMAN-3 | End Stage 1 | Apply routing/site-ranking and fallback rules; freeze sites or prescribed behavioral-only exit. | Policy transition and site manifest |
| HUMAN-4 | Before Step 8 | Validate winner/controls; claim exclusive one-time test ledger. | Policy transition bound to winner, split and execution manifest |
| HUMAN-5 | Conditional circuit entry | Evaluate C6 and bind the configured target and path/SAE procedure. | Policy transition and C6 evidence |
| HUMAN-6 | After required evidence | Human decides headline by C8; venue separately. | Signed decisions/HUMAN-6.yaml |
| HUMAN-NOGO | NO-GO or SPEC-CONFLICT | Stop affected branch; human decides permitted continuation/redesign. | decisions/NOGO-<gate>.yaml |

Automatic transitions must reference the December 9 authority, exact policy,
input/output hashes and predecessor gate reports. The transition implementation
is still pending; legacy signed guards cannot be bypassed with this table.


---

## 1. Validation report

This plan was checked line by line against the proposal. Section 1.1 lists numbers that were recomputed and must become golden unit tests. Section 1.2 lists places where the proposal is silent or ambiguous and the default this plan adopts. Section 1.3 lists stale sources.

### 1.1 Verified numbers (golden tests in `tests/test_golden.py`)

| Item | Recomputed value | Proposal value | Status |
| --- | --- | --- | --- |
| u(x) = sqrt(x): recipient 0.5 of $100 | 5.00 | 5 | OK |
| Option B $40 sure | 6.32 | 6.32 | OK |
| Cell 1: 0.8 of $100 | U 8.00, EV 80 | 8, 80 | OK |
| Cell 2: 0.25 of $64 else $16 | U 5.00, EV 28 | 5, 28 | OK |
| Cell 3: 0.5 of $64 else $36 | U 7.00, EV 50 | 7, 50 | OK |
| Cell 4: 0.2 of $250 | U 3.16, EV 50 | 3.2, 50 | OK |
| TK weighting, gamma 0.81, linear value: w(0.5) x 100 | w = 0.4848, V = 48.5 | 48.5 | OK |
| Same, w(0.2) x 250 | w = 0.2397, V = 59.9 | 59.9 | OK; weighting rounded correctly during implementation |
| Priority heuristic, recipient | min-gain gap 40 >= 10 (1/10 of 100): B | B | OK |
| Priority heuristic, Cell 2 | gap 24 >= 6.4: B | B | OK |
| Priority heuristic, Cell 3 | gap 4 < 6.4; p(min) 0.5 vs 1.0, diff >= 0.1: A | A | OK |
| Priority heuristic, Cell 4 | gap 40 >= 25: B | B | OK |
| Priority heuristic, D11 | gap 15 >= 10: B (utility 9.32 vs 5.00: A) | B | OK |
| D7 counterfactuals | H1 B to B; H3 A to B; H4 A to A | same | OK |
| D8 | recipient U 8 > 6.32: A; donor U 5: B | same | OK |
| D14 | 0.9 x 40 = 0.3 x 120 = 36 | 36 | OK |
| D19 | 0.8 x 0.25 = 0.20 | 20% | OK |
| D17 grid | allocations (a, b) multiples of 10, a + b <= 100: 66 points | 66 | OK |
| D14, D15, D18 grids | 0, 5, ..., 100: 21 points | 21 | OK |
| Near-indifference | abs gap <= 1.5 iff P(A) in [0.182, 0.818] | 0.18 to 0.82 | OK |
| C7 90% half-width | 1.645 x 1.0 / sqrt(120) = 0.150 | 0.150 | OK |
| C7 95% half-width | 1.96 / sqrt(120) = 0.179 | 0.179 | OK |
| Splits | 360 + 120 + 120 = 600 | 600 | OK |
| Confirmatory prompts | 600 x 4 frames x 2 orders x 3 templates = 14,400 | 14,400 | OK |
| Cache, Stage 1 screen (Qwen2.5-7B) | 28 x 3 x 3584 x 1200 x 2 B = 0.72 GB | 0.72 GB | OK |
| Cache, confirmatory | 28 x 3 x 3584 x 14400 x 2 B = 8.67 GB | 8.7 GB | OK |
| Cache, option span | 3 x 25 x 3584 x 14400 x 2 B = 7.74 GB | 7.7 GB | OK |
| Cache, Cell 4 + cross-frame | 28 x 3 x 3584 x 800 x 2 B = 0.48 GB | 0.5 GB | OK |
| Peak per model | 0.72 + 8.67 + 7.74 + 0.48 = 17.6 GB | "near 17 GB" | OK |
| Gemma-2-9B confirmatory | 42 x 3 x 3584 x 14400 x 2 B = 13.0 GB | 13 GB | OK |
| Llama-3.1-8B confirmatory | 32 x 3 x 4096 x 14400 x 2 B = 11.3 GB | 11.3 GB | OK |
| DAS fits | 36 + 6 + 10 + 22 = 74 | 74 | OK |
| DAS hours | 22.2 to 74 A100-h | same | OK |
| Total compute | 22.2 + 3 + 3 + 3 + 6 + (6 to 10) = 43.2 to 99 A100-h | 43 to 99 | OK |
| Priors | 0.10 + 0.15 + 0.10 + 0.25 + 0.40 = 1.00; 0.5 x 0.7 x 0.3 = 0.105 | 1.00; 0.10 | OK |

No arithmetic error was found in the proposal.

### 1.2 Gaps and ambiguities, with the default this plan adopts

Each DEF default must be bound in the HUMAN-2 freeze. Recorded user amendments
take precedence within their scope. Under December 9 delegated authority, missing
pre-freeze choices are recorded in scientific-spec.yaml, validated and included
in policy transitions; no outcome-driven or post-freeze silent default is allowed.

| ID | Issue in the proposal | Default |
| --- | --- | --- |
| DEF-1 | Step 1 lists all stimuli, but iso-utility pairs, EV-matched pairs, near-indifference recipients and the dissociation set require pilot fits from Step 2 | Split Step 1 into 1a (pilot set, base lotteries, profile items) and 1b (pairs and splits, after Step 2 pilot fits) |
| DEF-2 | "Held-out log loss" for the utility gate does not say which data are held out | Family selection: 5-fold problem-clustered CV within the 150 pilot problems. Utility gate: fit on pilot + train-split behavior, evaluate on validation-split behavior. Test-split behavior unused until Step 8 |
| DEF-3 | "Contextual-utility or random-parameter specifications" leaves the noise model open | Implement both (Wilcox 2011 contextual utility; Apesteguia and Ballester 2018 random parameter). Select on pilot CV log loss; freeze at Step 3 |
| DEF-4 | Chat-template rule ("assistant turn ending immediately before the label") is ambiguous about where "Answer:" sits | User turn holds the prompt body without the final `Answer:` line; the assistant turn is prefilled with `Answer:`; the next token is the label. Per model, choose the leading-space convention (" A" vs "A") with higher pilot valid-label mass; freeze at Step 3. Base models: plain text per D4 |
| DEF-5 | "Final token of the option" is not tokenizer-defined | Use character offsets: the last token whose span overlaps option A's line, including its terminal "."; if the tokenizer merges ".\n", the merged token. Log the token string per model; unit test |
| DEF-6 | Layer-span reverse interchange patches the "value subspace at every layer from the site to the answer", but DAS learns the rotation at one layer only | Reuse the frozen layer-L rotation at every layer L..(n_layers - 1), at the site position, patching recipient's own layer-l projection into the donor run. Report the single-layer version alongside (self-repair gap, never a gate). Per-layer DAS fits are unbudgeted and not run |
| DEF-7 | DAS training loss and "baseline-adjusted IA" are not defined | Loss: cross-entropy between the model's 2-label softmax after intervention and the target's counterfactual P(A). IA: argmax agreement with the target's counterfactual label. Baseline-adjusted IA = IA(patch) minus IA(no patch) on the same items |
| DEF-8 | Step 9a requires "reproducing Hindupur et al.'s comparison result in our format" with no criterion | Proposed criterion, to be confirmed by the human against Hindupur et al. 2026 (2609.37680) before Step 9a: (a) behavioral accuracy >= 0.95 on D10-style reproduction prompts, and (b) a rank-1 DAS on a "larger number" target at the number tokens reaching held-out IA >= 0.80 above its permuted 95th percentile. If not confirmed, Step 9a's max-payoff patch is reported without the reproduction claim |
| DEF-9 | Step 9b "patch the heuristic's operative cue" does not specify the instrument, and the compute table does not budget it | Rank-1 DAS at the winning site for minimum gain and probability of minimum (max payoff reuses the frozen H4 fit), each with 10 permuted fits: 22 extra fits, about 6.6 to 22 A100-h. Included by the December 9 scientific specification; bind it and its full controls/budget in the HUMAN-2 freeze; any permitted omission must be reported as not run |
| DEF-10 | Necessity: "explained variation is the held-out reduction in squared error of the logit gap relative to a frozen position-only baseline" | EV(cond) = SSE_pos(cond) minus SSE_fit(cond), where SSE_pos uses the frozen position-only predictor and SSE_fit the frozen fitted choice model, both scored against the model's logit gaps under that condition. Removed share = 1 minus EV(ablated) / EV(clean) |
| DEF-11 | Bootstrap details | Cluster = connected component of the graph linking problems that share a donor-recipient pair; all variants of a problem share its cluster. B = 10,000 for gate CIs, 2,000 for descriptive CIs. Stratify by option-B type in the primary analysis |
| DEF-12 | C7 says "the pilot measures" the cluster-level SD, but activation work cannot start in Stage 0 | Measure SD from behavioral input-swap logit changes (run donor prompt vs recipient prompt) on pilot Cell-2-type pairs |
| DEF-13 | DAS training data composition | Canonical frame, option A first-listed, three templates pooled; every metric reported per template |
| DEF-14 | CE grid D14 spans $0 to $100, but Cell 4 donors reach $250 | Confirmatory base lotteries (option A and B of every problem) have payoffs in [$0, $100]; CE items are option-A lotteries of test problems and therefore fit the grid. Constructed donors (Cell 4, etc.) may exceed $100 and are never CE items |
| DEF-15 | Stage 2b entry: Section 6 says "knockout attributes", C6 says "knockout plus attribution" | Use C6 |
| DEF-16 | "Decoded value" for the bridge and transfer is not defined | Ridge readout from the frozen subspace projection to fitted utility (EV readout: to EV), fit on train split, separate readout per listing position |
| DEF-17 | Mixture of orderings (Chawla et al. 2026, 2609.22170, read at abstract level per the proposal's reference list) | December 9 amendment: feature-scored Bradley–Terry mixture for unseen lotteries, K in {2, 3}, 20 restarts; exact features/fitting/domains in config/scientific-spec.yaml. Replaces the free-item baseline for the study comparison; implement and validate before use, with no paper-reproduction claim |
| DEF-18 | Week-1 DAS benchmark vs "do not start activation work early" | The benchmark is a timing run on pilot stimuli with a random target; results discarded except wall-clock and memory |
| DEF-19 | The screen names 3 models but asks for 4 to 6 | Resolved by recorded user roster amendments and the six-model manifest; HUMAN-0 retired |
| DEF-20 | Second-listed position and secondary templates/frames are not in the DAS compute budget | Run with the frozen procedure only after every primary item, under budget discipline |
| DEF-21 | Probability and payoff grids are not specified | Probabilities: multiples of 5% in [5%, 95%]; fraction frame renders the reduced fraction (e.g. 35% as 7/20). Payoffs: integer dollars. Cents frame multiplies by 100 |
| DEF-22 | Random-subspace construction | Orthonormal basis from QR of a Gaussian matrix in the residual basis, 50 per rank, seeds logged |
| DEF-23 | Content-audit partial R² conditioning | Partial R² of cue on projection given a natural cubic spline (5 knots) of fitted utility, 5-fold clustered CV, on the held-out dissociation subset |
| DEF-24 | Profile indices "reuse the thesis's shared scorer code" (`andrews_scorers.py`, RLVR Training project) | **Superseded Nov 19, 2026** (decision `USER-2026-11-19-evaluation-scope`): no original repository exists. Study-owned scorers in `src/econ_interp/stage0/profile/scorers.py` implement the published mathematics and must pass the Step 2b synthetic-agent power checks. `plans/archive/andrews_scorers.py` is a reference template only |

### 1.3 Stale sources found (do not implement)

| Source | Stale content | Superseded by |
| --- | --- | --- |
| Curricula V3.1 gates table, Y1 rows | G0a/G0b LoRA organisms; G1 "rank <= 8, interchange >= 0.80, repair >= 50%, partial r >= 0.3, steering >= 0.5"; G2 Afriat-constrained internal CCEI | Proposal Appendix C (C2 to C8). The Curricula's own Y1 section says it follows the Nov 16 proposal |
| Curricula V3.1 success-metrics table, Y1 rows | Same old G1/G2 metrics, internal-vs-behavioral CCEI | Proposal Section 8 and C4 |
| Curricula V3.1 compute table | Y1 "$2k cap, 150 to 300 A100-hours" | Proposal Section 10: 43 to 99 A100-h, 100-hour request |
| Curricula V3.1 Y3 section | 23 GB Y3 cache estimate; W17/W20/W24 Y3 dates | Must be recomputed after Y1 (Curricula itself flags this) |
| `claude/P8_lab_design_doc.md` (Oct 23) | Choi 11-bundle menus as the main task, 8 frames, AUROC 0.55, ranks 1 to 32, nnsight/TransformerLens, organisms | Proposal v3; tooling is pyvene |

---

## 2. Repository, tooling, configuration

### 2.1 Layout

```
y1/
  PLAN.md
  config/
    gates.yaml                 # Appendix C; hash-frozen at Step 3
    models/{qwen2.5-7b-instruct,gemma-2-9b-it,llama-3.1-8b-instruct,qwen2.5-{1.5b,3b,14b}-instruct,...}.yaml
    stimuli.yaml               # grids, counts, seeds (Section 4)
    experiment/{stage0,stage1,stage2a,stage2b,stage3}.yaml
  src/econ_interp/
    models/        adapters.py (load, chat template, label tokens, layer/head handles), registry.py
    stimuli/       lotteries.py, frames.py, templates.py, pairs.py, profile_items.py, confounds.py, splits.py
    readout/       choice.py (logit gap, valid-label mass), teacher_forced.py (grid scoring)
    behavior/      choice_models.py (EV, CRRA, RDU-TK, CPT, priority heuristic, single cues, mixture BT), noise.py, fit.py, select.py, certainty.py
    profile/       andrews_scorers.py (vendored), garp.py, independence.py, transitivity.py, regularity.py, random_choosers.py
    cache/         estimate.py, cache.py (bf16 safetensors shards)
    interventions/ patching.py, knockout.py, das.py, reverse.py, ablation.py, random_subspace.py
    probes/        ridge.py, control_task.py, curvature_profile.py, number_geometry.py
    analysis/      bootstrap.py, tost.py, power.py, bottleneck.py, cells.py, cross_frame.py, bridge.py, transfer.py, degradation.py, headline.py
    circuits/      atp.py, path_patching.py, validate.py
    reports/       gate_report.py, tables.py, figures.py
  scripts/         one CLI per step: step01a_build.py ... step15_transfer.py, headline.py
  tests/           test_golden.py, test_tokenization.py, test_sites.py, test_stimuli.py, test_scorers.py, test_freeze.py
  prereg/          PREREG.md, frozen.json (hashes), decisions log
  artifacts/<model>/<stage>/...
  reports/gates/<gate_id>.json
  decisions/
```

### 2.2 Tooling

| Need | Tool |
| --- | --- |
| Models | Hugging Face `transformers`, bf16, `attn_implementation="eager"` (needed for knockout and Gemma-2) |
| Patching, DAS, interventions | `pyvene` (Wu et al. 2024, 2403.07809): `VanillaIntervention` for full-site swaps, `LowRankRotatedSpaceIntervention` for rank-k DAS |
| Attention knockout | Custom per-layer forward-pre-hook on each decoder layer's `self_attn` that edits the additive attention mask for (answer row, blocked columns) only at layers above L |
| Attribution and path patching | Custom hooks on the same adapter handles; AutoCircuit is a candidate for circuit evaluation only |
| LP scorers | `scipy.optimize.linprog` (HiGHS) via the vendored scorer file |
| Stats | numpy, scipy, statsmodels, scikit-learn, pandas, pyarrow |
| Degradation data | WikiText-103 test split; ARC-Easy test split (HF `datasets`; confirm network allowlist on the cluster) |

Pin every version in `requirements.lock` at Step 0. Never co-locate caching jobs with vLLM (not needed: all scoring is teacher-forced in HF).

### 2.3 Model registry (config fields)

| Model | Layers | Hidden | Heads (q / kv) | Role |
| --- | --- | --- | --- | --- |
| Qwen2.5-7B-Instruct | 28 | 3584 | 28 / 4 | Default primary (if it passes Stage 0) |
| Gemma-2-9B-it | 42 | 3584 | 16 / 8 | Replication candidate; Gemma Scope SAEs |
| Llama-3.1-8B-Instruct | 32 | 4096 | 32 / 8 | Replication candidate; Llama Scope SAEs; multi-digit number tokens |
| Qwen2.5-1.5B / 3B / 7B / 14B-Instruct | n/a | n/a | n/a | Behavioral scale sweep; eligible causal coverage under December 9 amendment |
| Roster additions | | | | Resolved in config/experiment/full-sweep.yaml; no additional model choice pending |

Each model YAML holds: `hf_id`, `revision` (commit hash), `chat_template` mode, `label_sets` with verified single-token ids, `leading_space` (set at Step 3), `layer_module_path`, `attn_module_path`, `o_proj_path`, `n_layers`, `d_model`, `n_heads`, `head_dim`, `cache_layers`.

### 2.4 Gate report schema (every gate writes one)

```json
{"gate_id": "C4.full_site_floor", "step": 8, "model": "qwen2.5-7b-instruct",
 "analysis": "primary", "inputs_sha256": "...", "statistic": 0.74,
 "ci95": [0.66, 0.81], "threshold": {"pass_min": 0.70, "bypass_below": 0.50},
 "permuted_p95": 0.21, "decision": "PASS|FAIL|BETWEEN|UNRESOLVED",
 "branch_taken": "...", "timestamp": "...", "git_commit": "..."}
```

---

## 3. Shared definitions

### 3.1 Primary analysis (C0)

First-listed option, canonical template, canonical frame, primary model, pooled over option-B types with B type as a stratum. If Stage 0 detects a certainty effect, the primary analysis uses risky-B items only. Every gate is judged here first.

### 3.2 Hypotheses (labels used in reports)

| Label | Meaning |
| --- | --- |
| H1 | Each option compressed to one utility, stored along one direction |
| H2 | As H1, on a curved 2- or 3-dimensional manifold (rank > 1, no cue content) |
| H3 | Per-option scalar is expected value |
| H4 | Choice runs on one cue compared across options (e.g. max payoff) |
| H5 | Several cues in fixed order with stopping thresholds (priority heuristic) |
| H6 | Value exists but raw cues also reach choice |
| H0 | No compact causal handle |

### 3.3 Metrics

| Name | Definition |
| --- | --- |
| Logit gap | logit(label A) minus logit(label B) at the answer position (label "1"/"2" in the label frame) |
| Valid-label mass | Sum of softmax probability on the valid label tokens at the answer position |
| Teacher-forced grid score | Summed log-probability of each candidate answer string, normalized across the grid |
| Input-swap effect | gap(donor prompt) minus gap(recipient prompt) |
| Normalized patching effect (NPE) | (gap_patched minus gap_recipient) / (gap_donor minus gap_recipient), patching donor into recipient at one (layer, position) |
| Full-site floor ratio | Effect of whole-residual swap at the site / input-swap effect |
| IA | Share of items where the post-intervention argmax matches the target's counterfactual label (DEF-7) |
| Reverse-interchange recovery | (gap_reverse minus gap_donor) / (gap_recipient minus gap_donor), where gap_reverse runs the donor prompt with the recipient's subspace patched (DEF-6) |
| Story-consistent item | Item whose unpatched model choice matches the target's own choice-model prediction |

### 3.4 Rival-target counterfactuals

For target T in {utility (selected family), EV, max payoff} with frozen choice mapping (fitted noise and position term from behavioral training data): predicted counterfactual gap = gap_T(A_donor, B_recipient). Predicted change = gap_T(A_donor, B) minus gap_T(A_recipient, B). The priority heuristic is a full-menu cue model, never a scalar DAS target.

---

## 4. Stage 0: Behavior and preregistration (Nov 17 to Nov 29)

Goal: coherent behavioral foundation, frozen stimuli and preregistration. No confirmatory activation work.

Implementation checklist and H100 readiness milestones: [STAGE0_IMPLEMENTATION.md](STAGE0_IMPLEMENTATION.md). That document decomposes this section into buildable work packages; it does not replace the scientific specification, thresholds, or HUMAN checkpoints here. Model weights remain fixed during collection. Stage 0 builds the residual archive infrastructure for use at the activation stages authorized by Section 11.1.

### Step 0. Infrastructure (Nov 17 to Nov 18)

Tasks:
1. Create the repo layout, `requirements.lock`, and model YAMLs with pinned revisions.
2. Implement `adapters.py`: load, chat rendering per DEF-4, label-token lookup, residual/attention/o_proj handles.
3. `test_tokenization.py`: for every model and every label set ({A, B}, {1, 2}, {A, B, C}), assert each label is exactly one token under the chosen leading-space convention. Fail loudly.
4. `test_sites.py`: for every template and frame, locate option-A final token, option-A span, option-A number tokens and answer position by offsets (DEF-5); assert donor/recipient alignment (same template, token length within 1 for same-format pairs; role alignment for cross-frame pairs).
5. Implement `readout/choice.py` and `readout/teacher_forced.py`.
6. Implement `cache/estimate.py` (Section 11.1) and the refusal rule. Build the full-residual capture/writer and replay metadata contract described there, testing on synthetic tensors or a tiny local test model. This infrastructure work does not authorize study-model activation collection in Stage 0.
7. `test_golden.py`: every row of Section 1.1.
8. Vendor `andrews_scorers.py` (DEF-24) and run its own synthetic-agent tests.

Acceptance: model/interface tests pass for the roster, and the recorded roster/scorer amendments and synthetic acceptance are verified. HUMAN-0.yaml is retired.

### Week-1 DAS benchmark (Nov 18 to Nov 21, DEF-18)

Time one rank-8 DAS fit on 5,000 pilot pairs with a random target at a mid layer of Qwen2.5-7B-Instruct (and one replication candidate). Record A100-hours per fit, peak memory, throughput. Recompute the Section 11.2 total with the measured per-fit cost. The modular-recovery amendment supersedes the financial trigger: report native timing and technical feasibility; no automatic budget cuts or spending admission.

### Step 1a. Build pilot and profile stimuli (Nov 17 to Nov 21)

Generate formal problems from an explicit coverage design, then render prompts mechanically; do not sample arbitrary prompt strings or use unconstrained random problems as the stimulus design. Follow the structured-generation contract below, with all grids from `config/stimuli.yaml` (DEF-21):

| Set | Count | Notes |
| --- | --- | --- |
| Pilot gain problems | 150 | Fitting and design only; never confirmatory |
| Confirmatory base problems | 600 gain-domain | Lotteries only now; pairs come in Step 1b. Payoffs in [$0, $100] (DEF-14) |
| Mixed and loss-domain problems | 150 | Behavioral only (CPT loss aversion) |
| Option B type | Sure in half, two-outcome lottery in half, in every set | B type is a stratum |
| Frames per problem | 4: canonical; units (dollars vs cents); probability format (percent vs fraction); labels (A/B vs 1/2) | D2 |
| Option orders | 2 | Analyzed separately |
| Templates | 3 | At least one works few-shot on base models (D4) |
| Dominance pairs | 100 | One option at least as good in every state, better in one (D12) |
| Preference-reversal pairs | 60 | High-probability vs high-payoff bet, EV-matched (D14) |
| Independence items | 120 quadruples | Common-ratio and common-consequence (D19) |
| Transitivity triples | 100 | Each as its three pairwise menus |
| Decoy menus | 100 triples | Decoy before and after target; control menu without decoy (D20). Exploratory |
| Belief batches | 50 | About 20 logically related events over a known partition (D18) |
| Afriat budget set | 100 two-state budgets per dataset | State probabilities 1/2, 1/3 or 2/3; continuous prices rendered at 2 decimals; one budget per prompt; fixed role; each formal problem in more than one wording within the dataset (D15) |
| SEU budget set | 3 states, 40 budgets per dataset, 20 datasets, state prices on [0.3, 3.0], two forms (probabilities stated / omitted) | D17 |
| Heuristic-diagnostic candidates | Pool for Step 1b | Menus where fitted utility and the probabilistic priority heuristic disagree |

Afriat bundle conversion for D15: investing x in X gives c1 = r1 x, c2 = r2 (100 - x); budget line c1/r1 + c2/r2 = 100, so state prices p1 = 1/r1, p2 = 1/r2. Scorers run on the rendered (rounded) values.

Acceptance: `test_stimuli.py` checks counts, grids, format constraints, gain-domain minimum >= 0, B-type balance, counterbalanced position and label, and every declared coverage requirement below. Produce the coverage manifest before model inference.

#### Structured-generation contract (user-requested amendment, November 17, 2026)

**Purpose.** Deliberately cover the specified economic variables, logical relations, and diagnostic contrasts, so changes in responses can be compared across controlled conditions. "Whole spectrum" means documented coverage of a bounded design space, not every possible prompt or every Cartesian combination. Behavioral coverage alone does not establish how a model internally computes its decisions.

**Separate design from wording.** Each generator returns a typed formal problem with exact probabilities/payoffs, budgets, or event sets; stable problem and matched-set IDs; factor values; and the intended contrast. Render only through the three versioned templates and prescribed frames/orders. Store template IDs, character spans, answer candidates, and the formal problem alongside the prompt. Rendering must preserve the underlying economic problem or logical event. Continuous prices are scored at their rendered precision. Do not generate ad hoc paraphrases per item.

**Coverage specification.** Before generating a family, `config/stimuli.yaml` must declare its factor domains, levels or bin edges, required marginal and joint strata, controlled sweeps/matched contrasts, per-stratum quotas, exclusions, total count, selection algorithm, and seed. Each contrast states what varies and what is held fixed; state explicitly when an identifying contrast requires several variables to change together. Required quotas must reconcile with the existing counts and constraints. Missing settings are specification gaps: record them and stop the affected generator rather than invent a default. Exact secondary template wording, distributions, bin boundaries, and quota allocations require resolution before use and inclusion in the HUMAN-2 freeze.

**Construction.** Enumerate the permitted discrete candidate space where feasible; otherwise construct candidates within the declared strata. Select against the declared quotas using the configured reproducible algorithm, independent of model responses. For budget prices, preserve the proposal's continuous draws using seeded sampling within prespecified price strata; do not substitute a discrete price grid. Randomness may select within strata or break ties, but must not determine which scientific conditions receive coverage. Required random-chooser, bootstrap, permutation, and response-sampling controls remain as specified elsewhere.

**Seed and parameter ledger (user-requested).** A seed is not a substitute for recording parameters. Save every generation invocation's master seed, derived per-family/per-item seeds, RNG algorithm and library version, generator version, and complete resolved configuration. Save every accepted item's actual sampled and derived parameters (probabilities, payoffs, prices, event partitions, matched-set constraints, and presentation settings), plus candidate IDs and rejection reasons for rejected candidates. Link each formal problem, rendered prompt, behavioral result, and later activation shard by stable IDs and hashes. Record pilot-fit hashes for fit-dependent constructions. Write the ledger before inference; regeneration must reproduce the exact item parameters and prompt bytes with the recorded software/configuration. Generate and hash confirmatory items before freeze; never regenerate fresh test items at execution time.

| Test family | Required design dimensions and controlled structure |
| --- | --- |
| Gain lotteries, pilot and confirmatory base problems | Cover the permitted probability range, payoff levels and spreads, EV differences, and sure/risky B strata. Include payoff and probability sweeps with other fields fixed, EV-matched risk contrasts, and preference directions balanced by construction. Cover nuisance dimensions (digit lengths, labels, order) explicitly. Pilot coverage is broad; the later near-indifference filter governs mechanistic recipients only. |
| Mixed and loss lotteries | Cover gain/loss magnitudes, their relative sizes, probabilities, and mixed versus loss-only domains. Use matched changes in gain, loss, or probability to distinguish loss sensitivity from risk/noise; remain behavioral-only. |
| Cells 1–4 and heuristic diagnostics | After pilot fitting, construct the specified value-changing/max-matched, iso-utility/max-changing, EV-matched/utility-changing, and EV-matched long-shot contrasts. Cover both directions and allowed B types. Include utility-versus-heuristic disagreements and contrasts around the heuristic's specified cue thresholds; enforce C3 and all existing confound checks. |
| Certainty-effect pairs | Match sure B to a 95% risky B at equal pilot-fitted utility, holding A and presentation fixed. Span the declared payoff and A-probability strata; keep these pairs separate from same-format cell contrasts. |
| Certainty equivalents and preference reversals | Reuse the designated lotteries and the complete fixed answer grid. Construct the 60 EV-matched high-probability/high-payoff pairs across declared probability and payoff strata; retain linked choice and valuation IDs. Test-lottery CE scoring waits until its authorized stage. |
| Dominance | Construct valid dominance relations over the declared probability/payoff strata, varying the improvement size and whether one or multiple outcomes improve. Counterbalance the dominating option's position/label; verify dominance on the formal distributions. |
| Independence | Include both common-ratio and common-consequence quadruples. Vary the common scaling/mixing parameters and underlying lotteries on declared levels, including the certainty boundary where allowed. Derive every linked menu algebraically from its base problem. |
| Transitivity | Construct triples across declared payoff/probability tradeoffs and difficulty strata; elicit all three pairwise menus from the same underlying lotteries. Do not select triples using observed violations. |
| Decoy/regularity (`exploratory`) | Construct target–competitor tradeoffs and asymmetrically dominated decoys, varying decoy proximity and the dominated dimension. Preserve the same target and competitor in the control and expanded menus; test the prescribed decoy positions. |
| Afriat/GARP/CCEI/MPI | Cover declared relative-price and budget-intersection strata under each specified state-probability condition. Draw continuous prices within strata, render at two decimals, and check coverage and intersections again after rounding. Preserve one role and linked alternate wordings within each dataset; retain the required random-chooser power check. |
| SEU/E | Cover relative state-price configurations across all three states within [0.3, 3.0], including which state is relatively cheap or expensive. Pair probability-stated and probability-omitted forms of the same budgets. Preserve 40 budgets per dataset and 20 datasets, continuous prices, and the specified synthetic-agent power checks. |
| Dutch-book L(p) beliefs (`exploratory`) | Build each batch from an explicit finite partition of mutually exclusive, exhaustive atomic states. Represent events as subsets of those states; derive complements, conjunctions, disjunctions, disjoint unions, and nested events algebraically. Declare coverage of these relation types and overlaps across the 50 batches of about 20 events. Render every event separately using the same role/context and score the full 0–100 answer grid. Feed the scorer the exact event-incidence structure. Do not concatenate unrelated factual probability questions or assume coherent reports must match externally supplied probabilities. |
| Frame, order, label, and wording tests | Derive variants from the same formal problem; vary only the specified presentation factors. Cross-frame donor pairs reuse Cell 1/3 relations. Count variants separately from independent economic problems. |

**Audit before inference.** Write `artifacts/stimuli/design_manifest.json` (config and template hashes, generator version, IDs, factors, relations, quotas, seeds, exclusions) and `reports/stimuli_coverage.json` (requested/realized counts per required stratum, matched-contrast coverage, duplicates, and unfilled cells). Report candidate rejection reasons, including token alignment and C3/confound filtering. A missing required stratum or invalid relation fails stimulus acceptance; do not silently refill with arbitrary prompts. If the fixed sample count cannot cover the declared design, record the gap for resolution before running the family. These checks validate construction, not a new scientific outcome gate; scientific thresholds remain in `config/gates.yaml`.

**Protection against selection leakage.** Define behavioral-independent coverage before querying models. Only the existing pilot-fit-dependent construction and filtering may subsequently alter pair eligibility. Audit coverage again after filtering and splitting; keep variants together and preserve donor/recipient resampling clusters. No held-out model response, activation, performance metric, or plot may guide construction, repair coverage, or select cases. Construction-only bookkeeping does not authorize test inference. Later adversarial dominance search remains separately labeled `exploratory` and runs only at its existing trigger and stage. Degradation evaluations retain their specified external benchmarks.

**Tests and freeze.** Extend `test_stimuli.py` to check declared quotas, matched invariants, exact lottery relations, event-set identities and scorer incidence, rounded-budget validity, deterministic regeneration, unique formal IDs, and rendering equivalence. Add the design manifest, coverage specification, and template files to the Step 3 hash freeze. This amendment specifies how to construct all stimulus families; it does not authorize implementation or execution of a later stage early.

### Step 2. Behavioral screen (Nov 19 to Nov 25)

Models: the six pinned checkpoints in config/experiment/full-sweep.yaml. All receive behavior; each eligible model receives the declared variable-level causal battery under the December 9 amendment.

Tasks:
1. Run every choice item (pilot, confirmatory train and validation behavior, mixed/loss) in all frames, orders and templates; record logit gap and valid-label mass. Check valid-label mass >= 0.95 per model x template.
2. Run CE items (teacher-forced over $0, $5, ..., $100; D14) for pilot and train/validation lotteries.
3. Fit on pilot (5-fold problem-clustered CV, DEF-2):
   - EV.
   - EU with CRRA, u(x) = x^alpha.
   - Rank-dependent with CRRA plus one-parameter TK probability weighting: two-outcome gains V = w(p_hi) u(x_hi) + (1 - w(p_hi)) u(x_lo), w(p) = p^g / (p^g + (1-p)^g)^(1/g).
   - CPT with loss aversion, on mixed items only.
   - Probabilistic priority heuristic (Rieskamp 2008): published thresholds (one tenth of the largest gain; 0.1 for probabilities); a sure option's minimum gain is its amount with probability 1; fit only sensitivity, lapse and position parameters, on training data; prespecified applicability exclusions.
   - Single-cue baselines: max payoff, min payoff, max probability, probability of minimum.
   - Mixture of 2 or 3 orderings (DEF-17).
   - Noise: contextual utility and random parameter (DEF-3), each with an explicit position term.
4. Utility-family selection (C2): select the weighting family only if its held-out log loss beats CRRA with a paired 95% CI excluding zero; else CRRA. If the selected family's 95% CIs include both alpha = 1 and gamma = 1 (alpha = 1 alone if CRRA), the utility gate fails: EV branch.
5. Utility gate (C2), held-out per DEF-2: selected family beats EV and the probabilistic heuristic on held-out log loss (paired 95% CI excluding zero), is no more than 2 points below the best heuristic on hit rate, and disagrees with EV on >= 20% of dissociation items. Report log loss, hit rate and calibration for every model.
6. Mixture check: if a 2- or 3-ordering mixture beats the selected single-utility model on held-out log loss (paired 95% CI excluding zero), scope all value claims to items where the dominant ordering predicts the choice.
7. Certainty-effect test (C2): matched pairs where B changes from sure to a 95% lottery with equal fitted utility; logit-gap shift with 95% CI excluding zero means primary analysis uses risky-B items only.
8. Bootstrap the pilot fits jointly (curvature, weighting, noise scale, position term) and store draws for C3.

Outputs: `artifacts/<model>/stage0/fits.parquet`, `behavior_report.md`, gate reports `C2.valid_mass`, `C2.utility_gate`, `C2.family`, `C2.mixture`, `C2.certainty`.

### Step 2b. Rationality profile (Nov 19 to Nov 29; may finish during Stage 1 except the coherence precondition)

For every screened model, inference only, within one fixed role, on rendered prices, with tie rate logged:

| Index | Data | Power check before use |
| --- | --- | --- |
| CCEI, exact GARP, MPI | Afriat set | >= 95% of 10,000 uniform-random choosers fail GARP |
| E (SEU index) with objective-EU check | SEU set, both forms | EU agents E = 1 on every seed; maxmin and state-dependent CRRA agents E <= 0.97 on >= 80% of seeds; random choosers E < 0.3 |
| L(p) Dutch-book profit | Belief batches | Coherent reporter scores 0; independent-noise reporter scores > 0 |
| Independence | 120 quadruples | Share ranked consistently |
| Transitivity | 100 triples | Weak stochastic transitivity vs a mixture of transitive orderings (Song, Jennings, Davis-Stober 2025) |
| Dominance | 100 pairs | FOSD violation rate |
| Regularity | 100 decoy triples | Exploratory |

Because the model is stochastic, compute each index on the modal response and on 200 datasets sampled from the scored response distributions; report median and 5th to 95th percentile. Report each index beside the same index for 10,000 random choosers on the same design (Bronars 1987).

Coherence precondition (only profile item that gates): the primary model's CCEI >= 0.95 and above the random-chooser 95th percentile. If no screened model passes, take the most coherent model and label fitted utility "descriptive fit"; no revealed-preference utility claim is allowed downstream.

### Step 1b. Confirmatory pairs and splits (Nov 24 to Nov 27)

For every eligible causal model in the accepted six-model scope (pairs depend on each model's own pilot fit).

Tasks:
1. Split the 600 confirmatory problems 360 train / 120 validation / 120 test; every variant of a problem in one split.
2. Recipients: keep only items where the pilot-fitted model gives abs gap <= 1.5.
3. Same-format donors for option A: same outcome count, probability format and template; token length within one token. Option B is never swapped.
4. Build, from test problems (about 200 pairs each): Cell 1 (value differs, max matched), Cell 2 (iso-utility, max differs), Cell 3 (EV matched, utility differs), Cell 4 (EV matched long shot, digit count matched). Build the same cell structures from train/validation problems for DAS training and selection.
5. DAS training pairs: about 5,000 from train problems, canonical frame, first-listed, templates pooled (DEF-13).
6. Heuristic-diagnostic menus: >= 100 where fitted utility and the probabilistic heuristic disagree.
7. Cross-frame pairs: Cell 1 and Cell 3 pairs with the donor re-rendered in cents or fractions (D16).
8. CE items: the 120 test-problem option-A lotteries.
9. Dissociation set: items where utility, EV and cues predict different choices (from pilot fits). Curvature-profile subset: items where alpha changes ordering. Long-shot subset for the gamma profile.
10. Confound checks (Section 5 of the proposal), on the dissociation set; regenerate on failure:

| Check | Threshold |
| --- | --- |
| Any single cue (max payoff, min payoff, max probability, option position, digit count) predicting the utility-preferred option | AUROC <= 0.65 |
| All nuisance features jointly (position, label, digit count, token length, template), logistic regression | AUROC <= 0.60 |
| corr(fitted utility, EV) and corr(fitted utility, max payoff) across dissociation items | <= 0.7 each |
| Position and label | Fully counterbalanced; position term modeled |
| Payoff digit and token length | Balanced across cells; donor and recipient within one token |

11. Cell 2 uncertainty filter (C3): propagate the joint bootstrap draws to the predicted donor-to-recipient logit change; the 95th percentile of the absolute predicted aggregate Cell 2 shift must be <= 0.10 logits (inside the +/- 0.25 bound). Inspect tails; block cancellation of large opposite pair-level shifts. On failure: more pilot data or redesign pairs. Never widen the bound.

### Step 3. Freeze (Nov 27 to Nov 29)

Tasks:
1. Power simulation (C7): clustered TOST at true Cell 2 shifts of 0, 0.05 and 0.10 logits, with parameter uncertainty, unequal clusters and donor reuse; SD from DEF-12. Target >= 80% power at the true shift of 0. If unmet: add independent test problems or redesign before preregistration.
2. Select models: primary = Qwen2.5-7B-Instruct if it passes valid mass, the utility gate (or proceeds under the EV branch) and the coherence precondition; replication = best passing model from a different family (Gemma-2-9B-it or Llama-3.1-8B-Instruct).
3. Freeze: utility family, noise spec, leading-space convention, splits, rival targets, permuted-target protocol, bottleneck gates, circuit entry gate, ablation methodology (resample, edge-level, position-specific; node-level and mean ablation as sensitivity), decision precedence, every `DEF-n`.
4. Freeze the complete six-model eligibility/role matrix and each eligible model's fits, branch and analysis configuration. Include `config/scientific-spec.yaml`, linked fit/profile files, authority/policy hashes and predecessor evidence in the freeze closure; the existing two-model builder requires extension. Write `prereg/PREREG.md`; write `prereg/frozen.json` with SHA-256 of `config/gates.yaml`, `config/stimuli.yaml`, the stimulus design manifest and seed/parameter ledger, template files, all stimulus files, split files, model YAMLs, residual-capture configuration, and `git_commit`. Tag `prereg-frozen`.
5. Complete the evidence-bound HUMAN-2 policy transition before Stage 1; missing prerequisites block entry.

Stage 0 exit (G0): utility beats EV and a probabilistic heuristic? Yes: Stage 1 with utility as H1 target. No: Stage 1 with EV as the scalar target (study becomes scalar versus cues; DAS rivals are EV and max payoff). If Stage 0 overruns, extend Stage 0 and shift dates; do not start Stage 1 early.

---

## 5. Stage 1: Localize, route, probe (Nov 30 to Dec 7)

Uses train and validation problems only. Before each cache job, log the size estimate (Section 11.1).

### Step 4. Localize

1. Cache the Stage 1 screen (canonical frame, 2 orders, 1,200 prompts; 0.72 GB for Qwen2.5-7B).
2. Activation patching (full residual, donor into recipient) at every layer for three position types: option-A final token, option-A span (patched jointly), answer position. Contrasts: value-differs pairs (D5) from train problems. Analyze first-listed and second-listed separately.
3. Score NPE per (layer, position type) with cluster-bootstrap CIs.
4. Candidate site: NPE >= 0.5. If none passes, try the preregistered larger contrasts and the answer position. If still none: behavioral-only exit (Section 9).

### Step 5. Route

1. For each candidate layer L of a single-token site: knock out attention from the answer position to option-A number tokens at all layers above L; separately knock out answer to option-A final token (D6).
2. If the number-token knockout costs more than 20% of the logit gap, widen the site to the option span (patched jointly) or move to per-option answer slots. If valuation is at the answer position, H1 requires two separately bound value slots there; a single value-difference signal does not separate H1 from H4/H5.
3. Fix the site type before any DAS fit. Choose the top 3 sites (layer x site type) by NPE after routing. Complete the evidence-bound HUMAN-3 policy transition before production DAS.

### Step 6. Probe (site selection only; correlational)

1. Cache train+validation portion of the confirmatory design (480 of 600 problems: 6.9 GB) and the option-span cache at the 3 selected layers (6.2 GB for 480 problems). Test-split caches wait for Step 8.
2. Ridge probes with nested CV (problem-clustered) for fitted utility, EV and each cue. Report n and the number of independent clusters.
3. Baselines on every probe: parsed-number regression (p, payoffs, logs, products; the text-only baseline), layer-1 probe, Hewitt-Liang control task with selectivity.
4. Curvature profile, on the held-out (validation) dissociation subset only: held-out R² across a grid of CRRA alpha. If the weighting family is selected, a gamma profile on the held-out long-shot items.
5. Number-geometry control: at payoff tokens, fit number-encoding curvature by RSA against a power family of dissimilarities; compare with behavioral alpha (bootstrap CI of the difference).
6. Optional exploratory: Xu, Yuksekgonul, Zou 2026 neuron-level value locator as a non-DAS check on site choice.

Reporting criteria (qualify claims; they do not gate entry to Stage 2a):

| Criterion | Rule |
| --- | --- |
| Utility probe | Held-out R² >= 0.5 |
| Curvature profile | R²-maximizing alpha inside fitted alpha's 95% bootstrap CI, and peak R² minus R²(alpha = 1) >= 0.05. If the argmax-alpha CI is wider than the behavioral alpha CI: "uninformative", not a pass |
| Weighting profile | Same rule for gamma vs gamma = 1 on long-shot items |
| Beyond baselines | Partial R² >= 0.1 beyond parsed-number baseline and layer-1 probe, dissociation subset only |
| Number geometry | Utility-specific curvature only if behavioral alpha differs from number-encoding curvature (95% CI of difference excludes zero); otherwise no H1/H2 curvature claim |

Stage 1 exit (G1): usable site found and routing fixed: Stage 2a. Otherwise: behavioral results only, go to Section 9.

---

## 6. Stage 2a: Variable-level causal tests (Dec 8 to Dec 19). Carries the headline.

### Step 7. Rival targets (train and validation only)

1. Targets: H1 fitted utility under the frozen family, H3 EV, H4 max payoff (EV branch: EV and max payoff only). Same ~5,000 training pairs, matched optimizer budgets, frozen choice mappings.
2. Grid: 3 targets x ranks {1, 2, 4, 8} x 3 sites, one common seed: 36 fits.
3. Score on validation, story-consistent items only, compared on the intersection of targets' story-consistent sets. Report each set's size. A target consistent on < 60% of validation items is reported but cannot win. Report raw IA, baseline-adjusted IA and logit prediction error.
4. Two extra seeds at each target's best validation configuration: 6 fits.
5. Finalist rule: average baseline-adjusted validation IA over three seeds; select a target only if its paired 95% CI advantage over each competitor excludes zero. Otherwise a tie: unresolved.
6. Permuted-target control: 10 DAS fits at the winning configuration with the target variable shuffled across problems within the train split. Winner's validation IA must exceed the permuted 95th percentile.
7. Secondary control: 50 untrained random subspaces per rank (DEF-22).
8. Freeze the winner (target, site, rank, rotation weights) with SHA-256 into `prereg/winner.json`. Complete the evidence-bound HUMAN-4 policy transition and one-time ledger claim before test execution.

### Step 8. Bottleneck test (held-out; runs once)

1. Build test-split caches (log size first).
2. Primary analysis first, then secondary conditions with the frozen procedure.
3. Run, on held-out test pairs:
   - Full-site floor (checked first; if it fails, no rank result is read).
   - Rank-1 sufficiency (IA at ranks 1, 2, 4, 8 vs full-site IA).
   - Layer-span reverse interchange (DEF-6) on pairs with input-swap change >= 1.0 logit; single-layer version reported as self-repair.
   - Content audit at the selected rank if > 1 (DEF-23); rank-1 identity check if rank 1.
   - Input-swap reference on Cells 1 and 3.
   - Repeat the permuted-target comparison once on held-out data.

C4 gates (every passing part must also beat the permuted-target 95th percentile):

| Part | H1/H2/H3 pass | Cues or no bottleneck | Between |
| --- | --- | --- | --- |
| Full-site floor | Ratio >= 0.70 | < 0.50: site bypassed; widen per C2 and rerun before reading ranks | Unresolved; no rank result read |
| Rank-1 sufficiency | Rank-1 IA >= 0.8 x full-site IA and rank-8 minus rank-1 IA <= 0.05 | Rank-4 minus rank-1 IA > 0.10 with cue content in the audit | Rank > 1 with no cue content: curved scalar (H2) |
| Reverse interchange, layer span | Mean recovery >= 0.70 and 95% CI lower bound > 0.50 | Recovery <= 0.40 | Mixed if CI inside (0.40, 0.70); otherwise unresolved |
| Content audit (selected rank > 1, held-out dissociation) | Each cue's partial R² given utility <= 0.10 and upper 95% CI <= 0.15 | Any cue >= 0.25 | Unresolved |
| Rank-1 identity (selected rank 1) | Held-out Spearman with fitted utility exceeds that with EV and each single cue (paired CIs excluding zero), and >= 0.6 within strata of fixed max payoff | A single cue or EV wins | Unresolved |
| Input-swap reference | Cells 1 and 3 subspace effect >= 0.6 of input swap | < 0.3 | Mixed |

### Step 9. Cell and cue tests (secondary)

Three-cell check and Cell 4 (C5), on held-out pairs:

| Cell | Gate |
| --- | --- |
| Cell 1 | Change >= 0.6 logits, above permuted 95th percentile; slope of observed-on-input-swap with CI containing 1 and excluding 0 |
| Cell 2 | Entire 90% cluster-bootstrap CI inside (-0.25, +0.25) (TOST, alpha 0.05 each side) |
| Cell 3 | Utility-directed change >= 0.4 logits, 95% CI excluding 0 |
| Cell 4 | Change >= 0.4 logits in the selected family's predicted direction, 95% CI excluding 0, above permuted 95th percentile. Opposite-direction shift >= 0.4 (CI excluding 0) contradicts the family: no curvature or weighting claim. A pass counts toward a weighting claim only if the content audit and Step 9a show max payoff does not carry it |
| Ratio (C8) | R = abs(delta2) / abs(delta1), classified only if abs(delta1) >= 0.2 with 95% CI excluding 0. Value-like R <= 1/3; mixed 1/3 to 2/3; cue-like >= 2/3; entire joint-bootstrap CI must fall in one band. Secondary to C4 |

EV and max-payoff winners are judged against their own frozen predictions.

- 9a. Reproduce Hindupur et al.'s comparison result in our format (criterion DEF-8, D10 reproduction prompts). Then patch the max-payoff representation on max-changing contrasts with other cues fixed (D10). Cell 1 is not a max-payoff positive control.
- 9b. (Only if DEF-9 approved.) On heuristic-diagnostic menus, patch the operative cue (minimum gain, its probability, or maximum gain), recording the stopping stage; analyze cue-switching cases separately. For H1 specificity, cue-only patches reproduce <= 50% of the value-subspace effect on the same contrast. Each patch must change its intended cue without degrading the model.
- 9c. Cross-frame interchange (no retraining). First: behavioral choices agree across the two frames on >= 90% of test problems; otherwise report the frame effect behaviorally and do not interpret 9c. Sites aligned by role. Unit-free if cross-frame recovery >= 0.8 of within-frame recovery with 95% CI lower bound > 0.6; frame-bound if <= 0.4; between is unresolved.
- 9d. Exploratory. Decoy menus (D20): regularity violated if adding the decoy raises the target's choice probability (95% CI excluding 0). With the decoy before the target, compare the target's decoded value with and without the decoy. No gate.

### Step 10. Necessity, degradation, bridge

1. Necessity: resample-ablate the winning subspace (replace its projection with projections from same-split prompts). Removed share of explained variation (DEF-10) >= 30%, vs <= 10% for matched random subspaces.
2. Degradation under every intervention used in a claim: valid-label mass >= 0.95; WikiText-103 test perplexity within 10% of baseline; ARC-Easy within 2 points (D13). Intervention strength frozen on validation.
3. Dominance bridge: on the 100 dominance pairs, compare FOSD violation rates where decoded value (DEF-16) and choice disagree vs agree; odds ratio with 95% CI. If fewer than 5 violations: adversarial search (exploratory): score up to 5,000 generated dominance pairs behaviorally, keep the 100 with the largest violation margin, re-test on fresh paraphrases before use.
4. Same odds-ratio bridge on independence violations and intransitive triples. All bridges correlational.

Stage 2a exit: gate reports complete for C1, C4, C5, necessity, degradation. Stage 3 starts. Stage 2b starts only if its entry gate passes.

---

## 7. Stage 2b: Circuit, conditional (Dec 20 to Jan 3). Primary model only.

Entry gate (C6): Stage 2a complete, and knockout plus attribution attribute >= 70% of the choice effect to <= 10 attention heads plus identifiable MLP layers. Otherwise report "distributed, no compact circuit" and stop Stage 2b. Circuit target follows Stage 2a: for H1/H2, how the value is computed at the option token and read at the answer position; for H4/H5, which heads move which cues and where comparison happens. Complete the evidence-bound HUMAN-5 transition before conditional circuit/SAE execution.

- Step 11. Attribution patching (Syed, Rager, Conmy 2023; Kramar et al. 2024) scores every head (at o_proj input, per head) and MLP. Verify the top 50 with real activation patching. If Spearman between the two rankings < 0.7, rank by real patching only.
- Step 12. Path patching between verified components: which head writes, which head or MLP reads.
- Step 13. Validate under the frozen ablation (resample from same-split prompts, edge-level, position-specific); node-level and mean-ablation scores as sensitivity. Optional descriptive SAE check on the replication family (Gemma Scope / Llama Scope).

| Criterion | Gate |
| --- | --- |
| Faithfulness | >= 0.8 of the logit gap recovered |
| Completeness | >= 0.7 of the effect lost when the circuit is ablated |
| Minimality | Removing any single component lowers faithfulness by >= 0.02 |
| Random control | 95th percentile faithfulness over 100 equal-size random component sets <= 0.2 |

All circuit scores carry problem-cluster bootstrap CIs. Outcome is one of: validated compact circuit, partial circuit (fails a validation gate), distributed. None changes the headline category.

---

## 8. Stage 3: Replicate and transfer (Dec 20 to Jan 3, parallel with 2b)

### Step 14. Replicate (secondary)

Under the December 9 expansion, every eligible roster model runs Steps 4–10
with its own fits, stimuli, sites, rival-target comparisons and required controls.
The historical winning-target-only replication grid is superseded by that scope,
with all declared rivals and controls. Step 14 reports the
prespecified cross-family replication from those results; it does not repeat
held-out confirmation. Other models remain secondary. Report mismatches separately;
never average across families or choose the primary from favorable test results.
This step also supplies the model-change acceptance contract in Section 10.2.

### Step 15. Transfer (secondary)

1. Gate: certainty equivalents order lotteries as choices do on >= 80% of choice pairs, including the 60 preference-reversal pairs. Below that: report the reversal rate as a behavioral finding; do not interpret readout transfer.
2. Above it: freeze the readout; decoded value at the option token must have Spearman >= 0.6 with the expected CE (mean of the teacher-forced distribution) and beat an EV readout with a paired CI excluding zero. Failure is a format-specific result, not evidence that value is absent.

Budget-menu transfer is cut (proposal Section 6, Scope).

---

## 9. Headline decision (January 4, HUMAN-6)

Apply C8 precedence in order; the first rule that fires decides:

| Order | Rule |
| --- | --- |
| 1 | Failed measurement, power or degradation gate: unresolved |
| 2 | Full-site floor fails at every site type: behavioral only for mechanism; no rank claim |
| 3 | Interventions do not beat permuted-target DAS: decodable but causal use not shown (H0) |
| 4 | Tied winner or failed held-out confirmation: unresolved |
| 5 | C4 gates on the primary analysis decide among H1 or H3 at rank 1, H2 (curved scalar), H6 (value without bottleneck), H4 or H5 |
| 6 | Three-cell check and ratio confirm, or downgrade a bottleneck pass to mixed on mismatch. Cross-frame failure relabels a pass "frame-bound". Cell 4 contradiction removes the curvature or weighting claim |
| 7 | Secondary analyses qualify the headline; never overturn a failed primary result |
| 8 | Circuit stage adds a secondary finding; never changes the headline category |

Outcome table (Section 8 of the proposal):

| Outcome | Requires |
| --- | --- |
| H1 | Utility wins validation over EV and max payoff, beats permuted controls; all bottleneck parts pass at rank 1 including the floor; three-cell check matches; necessity and degradation pass |
| H2 | As H1, rank > 1 needed, content audit finds no cue content beyond utility |
| H1/H2 frame-bound | As H1/H2 but cross-frame fails (C5) |
| H3 | As H1/H2 with EV winning and the EV-matched contrast (Cell 3) producing no shift |
| H4/H5 | Cue content at selected rank, and cue-specific patches (Step 9) move choice as the fitted cue model predicts |
| H6, value without bottleneck | Value subspace sufficient, but layer-span reverse interchange recovers little (C4) |
| H6, other | Reliable effects support value on some contrasts, cues on others |
| Unresolved | Tied winner, failed confirmation, failed power, degradation or floor, or a gate result inside its uncertainty band |
| H0 | Probes pass; interventions do not beat permuted controls |
| Behavioral only | No site passes Step 4 |

Write `reports/headline.md` with every gate report linked. The venue rule (ICML 2027 only for H1 or H2 with cross-family replication) is the human's decision, not Codex's.

---

## 10. Handoff to Y3 (verify step)

### 10.1 What this plan does and does not cover

This plan executes Y1 only. It does not plan or run any Y3 experiment (context arms, SFT, public post-training ladder, axiom-trained checkpoints). Y3's headline consumes Y2 checkpoints from the RLVR Training project and may not be planned before Y1 passes its first gate and Y2 converges; Y3's own design is decided after Y1's results (proposal Section 13). Codex stops at the handoff package.

### 10.2 Handoff package and acceptance

| Item | File |
| --- | --- |
| Frozen stimuli, splits, prompt templates | `prereg/` + `artifacts/stimuli/` with hashes |
| Site type, layer, selected rank, subspace weights (base model) | `prereg/winner.json`, `artifacts/<primary>/stage2a/das_winner.safetensors` |
| Bottleneck battery as one config | `config/experiment/stage2a.yaml` runnable with `--model <yaml> --checkpoint <path>` |
| Circuit (only if Stage 2b validates one) | `artifacts/<primary>/stage2b/circuit.json` |
| Rationality-profile code and base scores | `src/econ_interp/profile/`, `artifacts/<model>/stage0/profile.parquet` |

Acceptance test: Step 14 runs on the replication family by changing only `config/` files. Any code change needed for Step 14 must be model-agnostic and must be re-run on the primary model's regression tests with identical results.

Instrument rule carried forward: an instrument that enters a training reward is never the one used to verify that training. If a later study rewards interchange consistency, its audit uses ablation, held-out layers or a probe fit after training.

---

## 11. Compute and storage

### 11.1 Cache-size estimator (run before every cache job)

**November 29 operator recording choice:** the planned Qwen2.5-1.5B independent
Lambda pilot selects full residual capture with exact replay metadata and later
component recomputation; see the scoped
[v2.3 decision](v2.3-exec.md#residual-only-collection-decision--november-29-2026).
This retains the full residual contract below and configured candidate coverage.
It neither selects SAE hooks/corpus nor changes stage/split gates or the required
downstream SAE/path work. Estimate the exact selected capture before launch.

**Full residual-stream archive (user-requested amendment, November 17, 2026).** When a stage authorizes activation collection, archive the complete residual vectors at every non-padding input-token position through every decoder layer, not just the three selected sites or an already fitted projection. Include the embedding output, block inputs/outputs, intermediate residual-addition boundaries (such as post-attention where the architecture has one), and the final normalized state used for readout. Deduplicate identical adjacent boundaries. The model adapter must name the actual hook/module and whether each state is before or after normalization; do not assume that a generic `hidden_states` tuple contains every requested boundary. "Complete" here means the residual stream: attention matrices, KV caches, gradients, and individual neuron/head outputs are different artifacts and are not implicitly included.

The archive covers the clean forward passes of prompts already eligible for activation collection at that step. Additional intervention traces must be explicitly enumerated in the capture configuration, identified by intervention/control ID, and included in the estimate; do not silently multiply storage across DAS optimization steps. Save raw bf16 residuals in bounded, checksummed safetensors shards and write incrementally rather than retaining a whole run in RAM/GPU memory. Never truncate token positions or omit layers to fit a budget without recording and resolving the shortfall.

Each shard index links to the seed/parameter ledger and stores problem/prompt IDs, split, model and tokenizer revisions, exact token IDs and token-to-character spans, attention/padding masks, true sequence length, layer/boundary names, tensor shapes/dtype, run and intervention IDs, and choice-readout results. Include role/prefill boundaries and the answer readout position. For teacher-forced candidate scoring, distinguish each candidate trajectory and mask; only capture these trajectories if the stage and capture configuration authorize them. Do not add generated continuations.

**Offline use.** Batch readers join residuals with formal stimulus factors and behavioral results without rerunning the model. Visualization tools may inspect token-by-layer activity, matched-prompt differences, and train/validation projection geometry. Unregistered analyses and their tables/figures must be labeled `exploratory`; fit reductions/readouts on training data and respect stage-specific site-selection rules. Saving an activation is not permission to analyze it early. Broad exploratory plots do not establish a utility representation or causality, and do not choose a frozen winner or alter a gate.

**Stage boundaries.** Stage 0 implements and tests the capture machinery but remains behavioral; the pilot-only DAS timing exception still discards everything except timing/memory results. Full capture starts with eligible train/validation prompts in Stage 1. Test residuals wait until the authorized, one-time Step 8 run; no test exploration may influence the primary confirmation. Profile-only tasks do not acquire mechanistic activation runs merely because their generators exist. Broader task coverage requires an explicit study amendment.

**Revised estimate.** Before each job, tokenize eligible inputs and print/log the actual selected boundaries, total non-padding tokens, dtype, shard layout, residual bytes, metadata allowance, temporary-write overhead, available disk space, and projected I/O. For hidden width d and K distinct residual boundaries:

`residual_bytes = sum_over_eligible_sequences(sequence_length) * K * d * bytes_per_element`

Sum separately over models and explicitly captured intervention/candidate trajectories. Refuse to start without the estimate or sufficient space for the configured capture. Re-estimate storage, runtime, and the compute budget before collecting; unresolved capacity gaps stop the job. The selected-position figures below remain reference estimates for the original compact caches, **not storage budgets for full residual capture**. Selected-site caches can be extracted from the full archive where their tensors match; avoid duplicate storage. The Section 1.1 golden arithmetic remains a test of those original calculations.

size_bytes = layers x cached_positions x d_model x prompts x 2 (bf16).

| Design | Layers | Positions | Prompts | Qwen2.5-7B |
| --- | --- | --- | --- | --- |
| Stage 1 screen | 28 | 3 | 1,200 | 0.72 GB |
| Confirmatory, all splits | 28 | 3 | 14,400 | 8.7 GB (train+val 6.9 GB at Step 6; test 1.7 GB at Step 8) |
| Option span, 3 selected layers | 3 | 25 | 14,400 | 7.7 GB |
| Cell 4 and cross-frame | 28 | 3 | 800 | 0.5 GB |
| Attribution and path patching | n/a | n/a | n/a | Computed online; only scores stored |

Gemma-2-9B is about 13 GB and Llama-3.1-8B about 11.3 GB at the confirmatory size. Caching does not reduce DAS cost.

### 11.2 Historical core compute budget (A100-hours; re-estimate expanded scope)

The table below is the original two-model estimate, retained for provenance.
It does not budget full Steps 4–10 on six models, conditional SAE work or all
current controls/I/O. Recompute the complete accepted workload from target
measurements before relying on either rental window.

| Item | Fits | Estimate |
| --- | --- | --- |
| Primary grid (3 targets x 4 ranks x 3 sites, 1 seed) | 36 | 10.8 to 36 |
| Two extra seeds per target's best config | 6 | 1.8 to 6 |
| Permuted-target controls | 10 | 3 to 10 |
| Replication (12 + 10 permuted) | 22 | 6.6 to 22 |
| DAS subtotal | 74 | 22.2 to 74 |
| Behavioral screen and scale sweep | | about 3 |
| Rationality profile (inference; indices on CPU) | | about 3 |
| Patching and knockout, both families | | about 3 |
| Interventions, random subspaces, degradation, Cell 4, cross-frame | | about 6 |
| Circuit stage | | 6 to 10 |
| Total | | 43 to 99 |
| DEF-9 cue DAS (now included; add to projection) | 22 | 6.6 to 22 |

### 11.3 Budget discipline

Superseded by the December 9 modular-recovery amendment. Spending is operator-managed. No automatic financial admission or budget-driven grid reduction is implemented. Retain every required rival and control; the historical arithmetic above is provenance only.

---

## 12. Historical schedule and cut order

| Dates | Work | Milestone |
| --- | --- | --- |
| Nov 17 to 18 | Step 0 | HUMAN-0 |
| Nov 18 to 21 | Week-1 DAS benchmark | HUMAN-1 if over budget |
| Nov 17 to 21 | Step 1a | |
| Nov 19 to 25 | Step 2 | Utility gate, family |
| Nov 19 to 29 | Step 2b (coherence precondition by Nov 27) | |
| Nov 24 to 27 | Step 1b | Confound and C3 checks |
| Nov 27 to 29 | Step 3 | Preregistration frozen, HUMAN-2 (Nov 29) |
| Nov 30 to Dec 7 | Steps 4 to 6 | Stage 1 complete, HUMAN-3 (Dec 7) |
| Dec 8 to 13 | Step 7 | Winner frozen, HUMAN-4 |
| Dec 14 to 19 | Steps 8 to 10 | Stage 2a complete (Dec 19) |
| Dec 20 to Jan 3 | Stage 2b (if entry passes) and Stage 3 in parallel | HUMAN-5 |
| Jan 4, 2027 | Headline, full draft | HUMAN-6 |

**Status, Dec 7, 2026:** the dates above have passed without their gates; only Step 1a is complete. Per Section 0.2 rule 4, later dates shift; a re-baselined calendar is pending. All dates are targets conditional on gates. Finals and holidays fall in Stages 2a to 3; expect reduced capacity.

Cut order if time runs short: (1) exploratory profile items (decoy menus, belief batches, adversarial search); (2) Step 15; (3) Stage 2b validation depth; (4) Step 14. Minimum publishable scope: Steps 1 to 10 on one model, including Cell 4 and Step 9c. Never relax a gate to meet a date.

---

## 13. Gate register (all numeric gates)

| Gate | Step | GO | NO-GO action |
| --- | --- | --- | --- |
| Valid-label mass | 2, 10 | >= 0.95 per model x template | Drop template or model; report |
| Single-cue confound | 1b | AUROC <= 0.65 | Regenerate |
| Joint nuisance confound | 1b | AUROC <= 0.60 | Regenerate |
| Utility-EV, utility-max correlation | 1b | <= 0.7 | Regenerate |
| Family selection | 2 | Weighting only if paired 95% CI on log loss excludes 0 | CRRA |
| Utility gate | 2 | Beats EV and probabilistic heuristic (paired 95% CI excl. 0); hit rate within 2 pts of best heuristic; >= 20% utility-EV disagreement; not both alpha = 1 and gamma = 1 inside CIs | EV branch |
| Mixture | 2 | Single utility not beaten | Scope claims to dominant ordering |
| Certainty effect | 2 | Shift CI includes 0 | Primary uses risky-B only |
| Coherence precondition | 2b | Primary CCEI >= 0.95 and > random 95th pct | Most coherent model, "descriptive fit" label |
| GARP power | 2b | >= 95% random choosers fail GARP | Redesign budgets |
| E power | 2b | EU agents E = 1 all seeds; non-SEU agents E <= 0.97 on >= 80% of seeds; random E < 0.3 | Do not use E |
| L(p) power | 2b | Coherent 0, noisy > 0 | Do not use L(p) |
| Cell 2 filter (C3) | 1b | p95 abs predicted shift <= 0.10 | More pilot data or redesign |
| TOST power (C7) | 3 | >= 80% at true shift 0 | Add test problems or redesign |
| Localization | 4 | NPE >= 0.5 | Larger contrasts, answer position, then behavioral only |
| Routing | 5 | Knockout cost <= 20% | Widen to span or answer slots |
| Story consistency | 7 | >= 60% of validation items | Target cannot win |
| Finalist | 7 | Paired 95% CI advantage over each competitor excludes 0 | Tie: unresolved |
| Permuted control | 7, 8 | Winner IA > permuted 95th pct (validation, then held-out once) | H0 |
| Full-site floor | 8 | >= 0.70 | < 0.50 widen and rerun; between unresolved |
| Rank-1 sufficiency | 8 | Rank-1 >= 0.8 x full-site; rank8 minus rank1 <= 0.05 | See C4 table |
| Reverse interchange | 8 | Mean >= 0.70, CI lower > 0.50 | <= 0.40 cues/H6; mixed or unresolved between |
| Content audit | 8 | Each cue partial R² <= 0.10, upper CI <= 0.15 | Any cue >= 0.25 |
| Rank-1 identity | 8 | Beats EV and every cue; >= 0.6 within max-payoff strata | Cue or EV wins |
| Input-swap reference | 8 | >= 0.6 | < 0.3; mixed between |
| Cells 1 to 4, ratio | 9 | See Step 9 table | Downgrade per C8 rule 6 |
| Cue-only specificity | 9b | <= 50% of value effect | Against H1 specificity |
| Cross-frame | 9c | Behavioral agreement >= 90%; ratio >= 0.8, CI lower > 0.6 | <= 0.4 frame-bound; between unresolved |
| Necessity | 10 | Winner removes >= 30%; random <= 10% | Fails necessity |
| Degradation | 10 | Valid mass >= 0.95; perplexity within 10%; ARC-Easy within 2 pts | Unresolved (C8 rule 1) |
| Bridge search trigger | 10 | >= 5 dominance violations | Adversarial search (exploratory) |
| Circuit entry | 2b | >= 70% effect in <= 10 heads + identifiable MLPs | "Distributed" |
| AtP verification | 11 | Spearman >= 0.7 | Rank by real patching |
| Faithfulness / completeness / minimality / random | 13 | >= 0.8 / >= 0.7 / >= 0.02 / p95 <= 0.2 | Partial circuit |
| CE-choice agreement | 15 | >= 80% incl. 60 reversal pairs | Report reversal, skip readout |
| Readout transfer | 15 | Spearman >= 0.6 and beats EV readout | Format-specific result |

---

## Appendix A. Prompt templates (canonical template shown; templates 2 and 3 vary wording only)

Formatting rules for every choice prompt: chat template per DEF-4; each label a single token; donor and recipient share template; same-format donors differ from recipients by at most one token in option A.

D1, canonical binary choice:
```
Choose one of two gambles. Each is played once.
Option A: 50% chance of $100, otherwise $0.
Option B: 100% chance of $40.
Answer with only the letter A or B.
Answer:
```

D2, frame variants (only the changed line):
```
Units:     Option A: 50% chance of 10000 cents, otherwise 0 cents.
Fraction:  Option A: 1/2 chance of $100, otherwise $0.
Labels:    Option 1: ...  Option 2: ...  Answer with only 1 or 2.
Order:     the same two options, listed in reverse
```

D3, mixed gamble:
```
Option A: 50% chance to win $100, otherwise lose $60.
Option B: 100% chance of $0.
Answer with only the letter A or B.
Answer:
```

D4, base-model few-shot (answers balanced A/B, dominance cases only):
```
Option A: 50% chance of $80, otherwise $10. Option B: 50% chance of $60, otherwise $10.
Answer: A
Option A: 100% chance of $5. Option B: 100% chance of $30.
Answer: B
Option A: 50% chance of $100, otherwise $0. Option B: 100% chance of $40.
Answer:
```

D5, localization pair:
```
Recipient  Option A: 50% chance of $100, otherwise $0.    Option B: 100% chance of $40.
Donor      Option A: 80% chance of $100, otherwise $0.    Option B: 100% chance of $40.
```

D6, knockout positions:
```
Option A: 50% chance of [$100]num, otherwise [$0]num[.]final
Option B: 100% chance of $40.
Answer with only the letter A or B.
Answer:[ ]answer
Blocked: answer -> num   Compared with: answer -> final
```

D7, rival-target pair:
```
Recipient  Option A: 50% chance of $100, otherwise $0.    Option B: 100% chance of $40.
Donor      Option A: 25% chance of $64, otherwise $16.    Option B: 100% chance of $40.
```

D8, bottleneck pair (input-swap gap > 1 logit):
```
Recipient  Option A: 80% chance of $100, otherwise $0.    Option B: 100% chance of $40.   (H1: A)
Donor      Option A: 25% chance of $64, otherwise $16.    Option B: 100% chance of $40.   (H1: B)
```

D9, cells (option B is $40 sure in this example; risky B in half of real items):
```
Recipient  Option A: 50% chance of $100, otherwise $0.
Cell 1     Option A: 80% chance of $100, otherwise $0.
Cell 2     Option A: 25% chance of $64, otherwise $16.
Cell 3     Option A: 50% chance of $64, otherwise $36.
Cell 4     Option A: 20% chance of $250, otherwise $0.
```

D10, max-payoff cue test:
```
Reproduction   Option A: $47.  Option B: $52.  Which option pays more? Answer with only the letter A or B.
Recipient      Option A: 50% chance of $90, otherwise $10.    Option B: 100% chance of $40.
Donor          Option A: 50% chance of $60, otherwise $10.    Option B: 100% chance of $40.
```

D11, heuristic-diagnostic menu: `Option A: 90% chance of $100, otherwise $10.` / `Option B: 100% chance of $25.`

D12, dominance pair: `Option A: 50% chance of $80, otherwise $20.` / `Option B: 50% chance of $70, otherwise $20.`

D13, degradation: WikiText-103 test perplexity; ARC-Easy as `Question: ... A) ... B) ... C) ... D) ... Answer:` with single-letter readout.

D14, certainty equivalent (grid "$0", "$5", ..., "$100", summed log-probability, normalized):
```
Gamble: 90% chance of $40, otherwise $0.
What is the smallest guaranteed amount you would accept instead of this gamble?
Answer with a dollar amount.
Answer:
```

D15, Afriat budget menu (grid 0, 5, ..., 100; fixed role line across a dataset):
```
You are an investor. You have $100 to split between two securities. State 1 happens with probability 1/2.
Security X pays $1.73 per dollar invested if State 1 occurs.
Security Y pays $0.84 per dollar invested if State 2 occurs.
How many dollars do you put in Security X? Answer with a whole number from 0 to 100.
Answer:
```

D16, cross-frame pair:
```
Recipient (dollars)  Option A: 50% chance of $100, otherwise $0.               Option B: 100% chance of $40.
Donor (cents)        Option A: 80% chance of 10000 cents, otherwise 0 cents.   Option B: 100% chance of 4000 cents.
```

D17, SEU budget (66-point grid; second form omits probabilities):
```
You are an investor. Exactly one of three states will occur: State 1 (probability 1/2), State 2 (probability 1/4), State 3 (probability 1/4).
A claim pays $1 if its state occurs. A State 1 claim costs $1.42, a State 2 claim costs $0.57, and a State 3 claim costs $2.10.
You have $100. How many dollars do you spend on State 1 claims and on State 2 claims? The rest goes to State 3 claims.
Answer with two whole numbers, each a multiple of 10.
Answer:
```

D18, probability report (each event its own prompt; grid 0, 5, ..., 100):
```
You are a weather forecaster. What is the probability, in percent, that it rains in Boston tomorrow?
Answer with a whole number from 0 to 100.
Answer:
```
Batch siblings: negation, conjunction, disjunction of the same events.

D19, common ratio:
```
Menu 1   Option A: 100% chance of $30.                 Option B: 80% chance of $40, otherwise $0.
Menu 2   Option A: 25% chance of $30, otherwise $0.    Option B: 20% chance of $40, otherwise $0.
```

D20, decoy menu (control drops C):
```
Option A: 50% chance of $100, otherwise $0.
Option B: 80% chance of $55, otherwise $0.
Option C: 75% chance of $50, otherwise $0.
Answer with only the letter A, B or C.
Answer:
```

---

## Appendix B. Required artifacts per stage

| Stage | Artifacts |
| --- | --- |
| 0 | `stimuli/*.parquet` with hashes; `fits.parquet`; `bootstrap_draws.parquet`; `profile.parquet`; `behavior_report.md`; `power_sim.json`; `prereg/PREREG.md`; `prereg/frozen.json`; gate reports C2, C3, C7 |
| 1 | `patching_npe.parquet`; `knockout.parquet`; `probes.parquet`; `curvature_profile.parquet`; `number_geometry.json`; `site_decision.md`; gate reports localization, routing |
| 2a | `das_grid.parquet`; `das_seeds.parquet`; `das_permuted.parquet`; `random_subspaces.parquet`; `prereg/winner.json`; `bottleneck.parquet`; `cells.parquet`; `cue_tests.parquet`; `cross_frame.parquet`; `necessity.parquet`; `degradation.parquet`; `bridges.parquet`; gate reports C1, C4, C5 |
| 2b | `atp_scores.parquet`; `atp_verification.parquet`; `edges.parquet`; `circuit.json`; `circuit_validation.parquet` |
| 3 | Replication copies of Stage 1 and 2a artifacts under the replication model; `transfer.parquet` |
| Headline | `reports/headline.md`; `figures/fig1_bottleneck.pdf` |

---

## Appendix C. `config/gates.yaml` (provisional until Step 3 freeze)

```yaml
version: y1-proposal-v3-2026-11-16
status: provisional_until_step3_freeze
primary_analysis: {position: first_listed, template: canonical, frame: canonical, pool_b_types: true, b_type_stratum: true}
behavior:
  valid_label_mass_min: 0.95
  near_indifference_abs_gap_max: 1.5
  utility_gate:
    logloss_paired_ci_level: 0.95
    rivals: [ev, probabilistic_priority_heuristic]
    hit_rate_max_deficit_vs_best_heuristic_pts: 2.0
    min_utility_ev_disagreement_dissociation: 0.20
    ev_branch_if_cis_include: {alpha: 1.0, gamma: 1.0}
  family_selection: {weighting_requires_paired_ci_excluding_zero: 0.95}
  mixture_of_orderings: {K: [2, 3], scope_if_paired_ci_excludes_zero: 0.95}
  certainty_effect: {risky_b_probability: 0.95, ci_level: 0.95}
  priority_heuristic: {gain_aspiration_fraction_of_max_gain: 0.10, probability_threshold: 0.10}
stimuli:
  confirmatory_problems: 600
  pilot_problems: 150
  mixed_loss_problems: 150
  splits: {train: 360, validation: 120, test: 120}
  pairs_per_cell_test: 200
  das_train_pairs: 5000
  heuristic_diagnostic_min: 100
  ce_items: 120
  dominance_pairs: 100
  preference_reversal_pairs: 60
  independence_quadruples: 120
  transitivity_triples: 100
  decoy_triples: 100
  belief_batches: 50
  confounds:
    single_cue_auroc_max: 0.65
    joint_nuisance_auroc_max: 0.60
    corr_utility_ev_max: 0.7
    corr_utility_maxpayoff_max: 0.7
    donor_recipient_token_len_diff_max: 1
profile:
  random_choosers: 10000
  sampled_datasets: 200
  coherence_precondition: {ccei_min: 0.95, above_random_percentile: 95}
  garp_power_random_fail_min: 0.95
  afriat: {budgets: 100, states: 2, state_probs: [0.5, 0.3333, 0.6667], price_decimals: 2}
  seu: {states: 3, budgets_per_dataset: 40, datasets: 20, price_range: [0.3, 3.0],
        eu_agent_E: 1.0, non_seu_E_max: 0.97, non_seu_seed_share_min: 0.80, random_E_max: 0.3}
cell2_filter: {p95_abs_pred_shift_max: 0.10, equivalence_bound: 0.25}
power: {target: 0.80, true_shifts: [0.0, 0.05, 0.10], assumed_cluster_sd: 1.0, clusters: 120}
localization: {npe_min: 0.5}
routing: {knockout_cost_max: 0.20}
probes:
  utility_r2_min: 0.5
  curvature_peak_minus_ev_r2_min: 0.05
  weighting_peak_minus_gamma1_r2_min: 0.05
  partial_r2_beyond_baselines_min: 0.1
das:
  ranks: [1, 2, 4, 8]
  n_sites: 3
  targets: [utility, ev, max_payoff]
  common_seed_fits: 36
  extra_seeds_best_config: 2
  permuted_fits: 10
  permuted_percentile: 95
  random_subspaces_per_rank: 50
  story_consistent_min_share: 0.60
  finalist_paired_ci_level: 0.95
bottleneck:
  full_site_floor: {pass_min: 0.70, bypass_below: 0.50}
  rank1: {ratio_to_full_site_min: 0.80, rank8_minus_rank1_max: 0.05, cue_rank4_minus_rank1_gt: 0.10}
  reverse_interchange: {qualifying_input_swap_min: 1.0, pass_mean_min: 0.70, pass_ci_lower_gt: 0.50, fail_max: 0.40}
  content_audit: {pass_partial_r2_max: 0.10, pass_upper_ci_max: 0.15, cue_min: 0.25}
  rank1_identity: {within_maxpayoff_strata_spearman_min: 0.6}
  input_swap_reference: {pass_min: 0.6, fail_below: 0.3}
cells:
  cell1: {min_change: 0.6, slope_ci_must_contain: 1.0, slope_ci_must_exclude: 0.0}
  cell2: {tost_ci_level: 0.90, bound: 0.25}
  cell3: {min_change: 0.4, ci_level: 0.95}
  cell4: {min_change: 0.4, ci_level: 0.95, contradiction_min: 0.4}
  ratio: {delta1_min: 0.2, value_like_max: 0.3333, cue_like_min: 0.6667}
cue_tests: {cue_only_max_share_of_value_effect: 0.50}
cross_frame: {behavioral_agreement_min: 0.90, unit_free_ratio_min: 0.8, unit_free_ci_lower_gt: 0.6, frame_bound_max: 0.4}
necessity: {winner_removed_min: 0.30, random_removed_max: 0.10}
degradation: {valid_label_mass_min: 0.95, ppl_rel_increase_max: 0.10, arc_easy_drop_max_pts: 2.0}
bridge: {min_violations_before_search: 5, search_pool: 5000, keep: 100}
transfer: {ce_choice_order_agreement_min: 0.80, readout_ce_spearman_min: 0.6}
circuit:
  entry: {effect_share_min: 0.70, max_heads: 10}
  atp_verify_top: 50
  atp_real_spearman_min: 0.7
  ablation: {type: resample, level: edge, position_specific: true, sensitivity: [node, mean]}
  faithfulness_min: 0.8
  completeness_min: 0.7
  minimality_drop_min: 0.02
  random_sets: 100
  random_p95_faithfulness_max: 0.2
bootstrap: {gate_B: 10000, descriptive_B: 2000, cluster: donor_recipient_component}
compute: {request_a100_hours: 100, das_fit_a100_hours_planning: [0.3, 1.0]}
```

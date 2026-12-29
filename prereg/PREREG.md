# Y1 preregistration: Utility or Comparison?

**This text binds only when `prereg/frozen.json` lists its SHA-256.** Until then it is a draft.

- **Numbers:** every threshold is in `config/gates.yaml`. This text names the entry and does not repeat the value.
- **Methods:** `config/scientific-spec.yaml`. **Full design:** `config/contracts/proposal.md`, Appendix C.
- **Gaps in the design:** DEF-1 to DEF-24, resolved in `job1-config/cohort-freeze.yaml`.
- **Order of authority:** recorded user decisions in `decisions/` within their scope, then this freeze, then the
  proposal, then `PLAN.md`.

## 1. Question

When a language model chooses between two gambles, does a single internal value for an option carry the
choice, or do separate cues or direct comparisons carry it?

| Label | Account |
| --- | --- |
| H1 | One value for the option: fitted utility |
| H2 | A curved value that needs more than one dimension |
| H3 | One value for the option: expected value (EV) |
| H4 | The maximum payoff |
| H5 | Several cues, as in the priority heuristic |
| H6 | Value is present, but cues also reach the choice around it |
| H0 | Causal use not shown |

## 2. Models

| Role | Models |
| --- | --- |
| Primary | Qwen2.5 72B Instruct |
| Secondary | Qwen3 32B |
| Designated cross-family replication | Gemma 2 9B IT |
| Separate screen and freeze | Gemma 3 27B IT, with replication eligibility governed by D38 |

D27–D31 and D48 replaced the previous primary and selected the initial Job 2 roster after all Job 1
results available at selection. These included both pilot halves, coherence reports and pilot fits for all
14 screened models, and train/validation choices for 13. Qwen2.5 7B keeps its behavioral results and
its coherence failure. This change removes the Qwen2.5 7B number-comparison reproduction (D53).
Every screened checkpoint is reported separately. The original six finish Job 1, and the three initial Job 2
models freeze together under D39. The Gemma 3 results enter through a separate freeze.

If 72B misses only the utility gate it continues on the EV branch. If 72B is ineligible, other eligible models
may continue as secondary under D60. 72B remains the designated primary. Each model clears its own gates.

## 3. Data

| Split | Problems | Use |
| --- | --- | --- |
| Pilot | 150 gain, 150 mixed or loss | Family and noise selection, pair construction, C7 noise estimate |
| Train | 360 | Final fits, localization, probes, DAS |
| Validation | 120 | Utility gate, mixture check, choice of site, rank, seed and target |
| Test | 120 | One confirmation run at Step 8 |

- **Test problems have no scores, activations, metrics or plots before Step 8.** Their formal designs are used to
  build pairs from pilot fits.
- Each two-option problem appears in both listing orders with both letter assignments.
- A choice is the logits of single label tokens at the answer position. Nothing is generated or sampled.
- Independent prompts are primary. Prompts with a history of earlier answers are secondary.

**Seen before this freeze:** pilot, profile, train and validation choices. D54 and its validation
acceptance rule followed those development results. If certainty fires in either direction, D68
adds two-gamble versions for that model's 60 sure-B test problems, retaining the 120 problem IDs
and the sure-B originals for secondary analysis. This departs from the proposal's half-sure design
for that model. D68 was approved after train and validation answers were seen and before test
readouts. Calibration and titration use development readouts and the formal test designs.

## 4. Primary analysis

First-listed option, canonical wording, canonical frame, Qwen2.5 72B, pooled over the two option-B types with type as
a stratum (`primary_analysis`). If the certainty contrast excludes zero, only risky-B items are used.

Every gate is judged here first. Other positions, wordings, frames and models are secondary. They can qualify a
primary result. **They can never rescue a failed one.**

Effects are changes in the choice logit gap. Intervals resample clusters of connected problems (`bootstrap`).

## 5. Behavior gates

| Gate | Rule | Thresholds |
| --- | --- | --- |
| C2 label mass | Mean probability on the permitted labels, per wording | `behavior.valid_label_mass_min` |
| C2 family | CRRA unless rank-dependent utility has a pilot log-loss advantage whose interval excludes zero | `behavior.family_selection` |
| C2 utility | Fitted utility beats EV and the priority heuristic on validation log loss, stays close to the best heuristic on hit rate, and disagrees with EV on enough dissociation items | `behavior.utility_gate` |
| C2 mixture | If a mixture of orderings wins on validation, value claims cover only items its dominant ordering predicts | `behavior.mixture_of_orderings` |
| C2 certainty | Same fitted utility, sure option B against 95% option B | `behavior.certainty_effect` |
| C2 coherence | CCEI on the prespecified arm-N budget dataset, above the floor and above random choosers | `profile.coherence_precondition` |
| C3 | Cell 2 pairs stay matched in utility across the joint pilot bootstrap, in aggregate and pair by pair | `cell2_filter` |
| C3 confounds | No single cue, and no joint nuisance model, predicts the preferred option in the dissociation set | `stimuli.confounds` |
| C7 | Simulated power of the Cell 2 equivalence test at a true shift of zero | `power` |

- **Utility gate (D64):** a certainty effect triggers risky-B-only final fits. The probability-of-minimum
  cue favors the lower probability of the worst outcome. Utility–EV disagreement compares option values
  before presentation terms. All three fixes were approved after train and validation answers were seen.
  Report the old rule beside the corrected rule, which decides the branch using the recorded thresholds.
- **EV continuation (D55, D60, D65):** report the failed conditions and continue with EV as the scalar target.
  Report risk neutrality only when every fitted preference parameter interval includes 1.
- **Coherence:** a model that always gives the same split can score 1.0 without responding to prices. Such a model is
  flagged as `constant_split` in the report.
- **Close-call supply (D70):** report each model's development-calibrated expected close-call count after
  repair. A count below the recorded planning reference produces a warning and pair assembly continues.
  C3 and C7 govern eligibility. This amendment followed the first repaired-design supply reports and
  preceded any held-out answers or activations.
- **Pair supply (D72):** each recipient has up to four option A replacements. The first two are used first; the others only
  fill a label that is still short. Validation gets the same close-call repair as test. Repaired validation menus feed pairs
  only. Adopted after pilot, train and validation answers and the pair counts were seen, before any held-out answer.
- **C3 fails:** collect more pilot data or redesign pairs.
- **C7 fails (D73):** the failure is reported and the model may continue. Its causal headline is unresolved whatever the
  later steps find. Adopted after one model's C7 failure was seen. The bound is never widened.
- **Dissociation set:** built from pilot predictions only. The utility branch balances utility against EV.
  On the EV branch, evaluate EV against maximum payoff, with the recorded cue and nuisance limits.
- **Gate and cue tables (D66, D67):** report each model's results gate by gate and describe agreement with
  simple cues separately for sure-B and two-gamble problems using train and validation.
- All other profile indices are descriptive.

## 6. Locating the site (Steps 4 to 6)

1. **Localize** on train pairs. Patch the full residual stream at each layer and position (`localization`). If no site
   passes, try the prespecified larger contrasts, then the answer position. If none passes, report behavior only.
2. **Route** by attention knockout (`routing`). If it costs too much, widen the site before any DAS fit.
3. **Probe** with ridge regression against the listed baselines (`probes`). Probes are correlational. They support no
   causal claim.

## 7. Choosing the target (Step 7)

- Targets: fitted utility, EV and maximum payoff, at every rank and site in `das`, with equal training budgets.
- Each target is scored only on items where its own choice model predicts the unpatched choice. Targets are compared
  on the items they share.
- A target wins only if its paired validation advantage over **each** rival excludes zero across three seeds.
  Otherwise the result is a tie, which is unresolved.
- The winner must beat the 95th percentile of DAS fits to permuted targets. Random subspaces are a second control.

## 8. Confirmation (Steps 8 to 10)

The test split is run once, with the site, rank, seed and target already fixed.

| Test | Role | Thresholds |
| --- | --- | --- |
| Full-site floor | Read first. Below it, no rank result is read | `bottleneck.full_site_floor` |
| Rank-1 sufficiency, reverse interchange, content audit, rank-1 identity, input-swap reference | Decide the headline | `bottleneck` |
| Cells 1 to 3 | Confirm, or downgrade to mixed | `cells`, with C7 equivalence for Cell 2 |
| Cell 4, cross-frame swap | Can remove a curvature or unit-free claim | `cells.cell4`, `cross_frame` |
| Cue patches, necessity | Specificity and size of the effect | `cue_tests`, `necessity` |
| Bridge, certainty-equivalent transfer | Secondary and correlational | `bridge`, `transfer` |

**Every causal result reports:** the change in the logit gap with its 95% interval, its standing against the
permuted-target 95th percentile, a matched random subspace, the degradation check, and its share of the input-swap
effect.

Activations never move between models. Replication repeats the full test inside the second model.

## 9. Headline rule (C8), applied in order

1. A failed measurement, power or degradation gate: unresolved.
2. The full-site floor fails at every site type: behavioral only, no rank claim.
3. Interventions do not beat permuted-target DAS: decodable, but causal use not shown.
4. A tied winner or a failed confirmation: unresolved.
5. The bottleneck gates choose among H1 or H3 at rank 1, H2, H6, and H4 or H5.
6. The three-cell check and ratio confirm the choice or downgrade it to mixed. A cross-frame failure relabels it
   frame-bound. A Cell 4 contradiction removes the curvature or weighting claim.
7. Secondary analyses qualify the headline. They never overturn a failed primary result.
8. The circuit stage adds a secondary finding only.

"Between" and "unresolved" are reported as such, not as support.

## 10. Circuit stage

After Stage 2a and a model's own C6 entry pass (`circuit`). Qwen3 32B and Gemma 2 9B circuit analyses
are secondary under D36. Ablation resamples same-split
prompts at edge level and by position. Node-level and mean ablation are sensitivity checks. Sparse-autoencoder features
support a causal claim only after live interventions and the fidelity check (`sae_fidelity`).

## 11. Exploratory work

Decoy menus, the adversarial dominance search, the neuron-level locator, bounded MPI and all expansion-model results
are exploratory or secondary, except the designated roles in section 2. D69 adds exploratory pairs
changing the minimum payoff while holding the maximum payoff and chance of winning fixed, and an
exploratory chance-of-winning rival for each Job 2 model in Job 3. D69 followed train and validation
answers and preceded test readouts. Exploratory files, tables and figures carry `exploratory` in their names.

## 12. Limits

- Results describe these checkpoints. They do not estimate a population of models.
- Fitted utility describes choices. It is a revealed-preference utility only if the coherence gate passes.
- Model revisions, seeds, fits, pairs, splits and evidence hashes are fixed by `prereg/frozen.json`.

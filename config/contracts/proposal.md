# Utility or Comparison? A Causal Test for Latent Value in Language Model Risky Choice

**December 9 modular-recovery amendment:** two logical workstreams may continue
across replacement hosts. Spending and host lifetime are operator-managed; there
is no financial admission rule, automatic budget cut or physical allocation-count
cap. DEF-18 records timing/memory/throughput in native measured units. Lambda
stops are operator-initiated; AWS Spot notices trigger bounded drain with periodic
checkpoint fallback. Scientific gates and controls remain unchanged. Authority:
the package decision `USER-2026-12-09-modular-recovery.yaml`.


**December 9 user amendment (execution and expanded coverage):**
[recorded authority](../mech-interp-econ-rational-prob-coherence/decisions/USER-2026-12-09-automation-scientific-spec.yaml)
accepts automatic evidence-bound HUMAN-1–5 transitions, fixture-only future-stage
preparation and delegated pre-freeze specifications in package
`config/scientific-spec.yaml`. Behavior and eligible variable-level causal tests
cover all six existing models; the primary headline and cross-family replication
roles remain fixed, supplemental models remain secondary, and conditional
circuits/SAEs remain primary-only. The specified feature-scored DEF-17 mixture is
an explicit new-lottery extension of the free-item baseline. New pair/iso and SAE
apparatus thresholds are recorded pre-freeze only in `config/gates.yaml`; existing
gates are unchanged. Scientific acceptance, the cohort freeze, protected test and
one-time confirmation remain required. HUMAN-6 and exceptional decisions remain
human. Older manual-signoff/scale-only wording is superseded within this scope.
See [specification rationale/status](SCIENTIFIC_SPEC.md).

November 16, 2026 · @Yashawi Sharma

**Proposal v3 (Y1, formerly P8)** · Yashaswi Sharma, Melady Lab, USC · November 16, 2026. Supersedes the October 28 version.

**Scope and implementation reconciliation, November 24, 2026.** This revision
incorporates the recorded November 19–23 user amendments and the current
implementation audit. It preserves H0–H6, the primary analysis, numerical gates,
protected test split and C8 headline precedence. The original minimum study and
the expanded delivery are distinguished below; neither software availability nor
this documentation update constitutes a scientific PASS or checkpoint approval.
[The v2 delivery plan](../plans/archive/v2-plan.md) owns implementation tasks and acceptance;
[PLAN.md](../plans/PLAN.md) retains the step order and DEF defaults. The
[thesis curricula](thesis-curricula.md) supplies portfolio context only: its older
LoRA-organism gates, Afriat-readout targets, shared compute tables and calendar
rows do not add Y1 requirements or authorize Y2/Y3 work.

**Proposed collaborators:** Yashaswi Sharma (lead), Ruojing Dong, Jiacheng Pan, Muyan Wen, Kexin Zhang and Defu Cao

**Corresponding author:** Yan Liu

**Reading guide:** The next section lists what changed since October 28. Sections 1 to 3 explain the idea. Section 6 gives the plan, with a drawn roadmap. Section 13 says what this study hands to the follow-up. Appendix A defines terms, Appendix B introduces the methods, Appendix C holds the preregistration gates, and Appendix D gives example prompts for every test.

November 24 additions: §4.1 records the expanded model/elicitation scope; §6.1
specifies joint, adaptive and required complementary SAE/path investigations;
§10 qualifies historical resource estimates; §14 distinguishes implementation,
configuration, execution evidence and scientific decisions still outstanding.

## What changed since October 28

The primary evidence is unchanged: the scalar bottleneck test, hypotheses H0 to H6, the primary-analysis rule, the rival-target protocol and every gate in C4. The changes below add a behavioral foundation, two secondary tests and a new schedule.

| Change | Why | Where |
| --- | --- | --- |
| Fitted utility is a family selected on pilot data: curvature only (CRRA), or curvature plus probability weighting | A meta-analysis of 32 models reports near-linear value functions but human-like probability weighting (Tarabeih 2026). A curvature-only utility may be indistinguishable from expected value | Sections 1, 3.4; Steps 2, 6; C2 |
| A fourth interchange cell: the long-shot cell | Curvature and probability weighting predict opposite signs there | Section 3.4; C5; D9 |
| Cross-frame interchange (dollars to cents, percent to fraction) | A value should transplant across units; a magnitude code should not. It reuses existing frames and needs no new training | Section 3.6; Step 9c; C5; D16 |
| Stage 0 rationality profile: the three indices of Andrews 2026 (CCEI, E, Dutch-book profit) plus independence, transitivity, dominance and regularity | A fitted utility is a meaningful target only if choices are coherent, and the same indices are what the follow-up training study rewards and measures | Step 2b; Section 5; C2 |
| Budget menus redesigned: continuous prices, an exact GARP check, a 3-state set for subjective expected utility | The CCEI can equal 1 while GARP fails when budgets tie (Andrews 2026, Lemma 1); 2-state menus have no power against agents that are consistent but not expected-utility | Section 5; C2; D15, D17 |
| Option B is a gamble in half the problems | Every earlier example used a sure amount, and a certainty effect would be built into the reference option | Section 5; C0; C2 |
| The dominance bridge gains an adversarial search | Anomalies found in humans mostly fail to reproduce in LLMs, while a model-specific search finds monotonicity violations (Sun 2026) | Step 10; C5 |
| Schedule re-baselined: start November 17, headline January 4 | No experiment had run by November 16 | Sections 6, 10, 11 |
| Naming | P8 is Y1 in the thesis plan: the locate step of locate, train, verify | Sections 1, 13 |

## TL;DR

Does a language model value a gamble, or compare its numbers attribute by attribute? Behavior cannot settle this, and neither can a probe.

Within one model, we run two gamble prompts and swap a small internal subspace from one into the other. If the model computes a value, one dimension at the option's site should carry everything downstream uses about that option. Swapping it should move choice as fitted utility predicts. Forcing it into a different prompt should override that prompt's own numbers. And the subspace should hold no cue information beyond the value itself.

A behavioral profile first checks that choices are coherent enough for a fitted utility to be a meaningful target. We then train utility, expected-value and max-payoff targets on the same pairs, control with DAS fit to permuted targets, select on validation data and confirm once on held-out problems. If a compact site exists, a conditional circuit stage traces which heads and MLPs compute and read it.

The result can support value, expected value, cue comparison, a mixed mechanism or no resolved mechanism. Each outcome is defined before data collection.

## 1. Research problem and hypotheses

**Umbrella.** How are preferences and utility represented and used inside foundation models? Prior work shows utilities can be decoded (Mazeika et al. 2025) and preference directions steered (Zhu, Yan, Griffiths 2025; Gilg et al. 2026). It does not show which internal variable the model computes and routes to its choices.

**Place in the thesis.** This study is Y1, the locate step of a three-step program: locate the internal variable behind a target behavior, train with axiom-based rewards (Y2), then verify whether training strengthened that variable or built a route around it (Y3). Y1 stands alone as a paper. Its site, subspace, stimuli and index code are built so that the verify step is a configuration change (Section 13).

**Research problem.** Any value a model uses is built from an option's features: its payoffs and their probabilities. The open problem is where those features are combined. Either each option is integrated into one value that is then compared, or features are compared across options one at a time. Both routes can produce identical choices, so behavior alone cannot separate them. Y1 asks this for single-pass choice between two lotteries in open-weight instruct models, with gain-domain lotteries for all mechanistic work.

**Motivation.** Integrating first implies trade-offs and axiom-consistent choice; comparing feature by feature permits lexicographic rules, cycles and context effects. Afriat's theorem says GARP-consistent choices can be rationalized by some utility, but that describes behavior, not what the model computes, and the rationalizing utility is not unique (Andrews 2026). A representation theorem certifies the choices that were elicited, not the mechanism that produced them. The answer also decides what consistency-based training rewards would shape: a real internal value, or heuristics that happen to pass the axioms. The same question has long been debated about the brain (Vlaev et al. 2011; Hunt, Dolan, Behrens 2014).

**Intuitive solution.** Within one model, run two gamble prompts that differ in one option, and swap a small piece of internal state between them. If the model integrates first, one number at the option's site carries everything downstream uses. Swapping it moves choice as utility predicts; forcing it into another prompt overrides that prompt's own numbers; and it holds no cue information beyond the value. Each rival fails these checks in a specific way, listed below. If a compact site exists, a circuit stage then traces how the value or cues are computed and read (Section 6).

**Hypotheses.**

|  | Definition | What the model does | Motivated by | Detected if true | Prior |
| --- | --- | --- | --- | --- | --- |
| **H1** | Each option is compressed to one utility, stored along a single direction | Integrates payoffs and probabilities per option, then compares two numbers | Expected utility theory; common-currency value signals in the brain (Padoa-Schioppa, Assad 2006; Levy, Glimcher 2012); single-direction mediation in LLMs (Arditi et al. 2024) | Full-site floor passes; rank 1 is sufficient; layer-span reverse interchange recovers most of the logit gap; the scalar tracks utility better than EV and every single cue | 0.10, with H2 |
| **H2** | As H1, but the value lies on a curved 2- or 3-dimensional manifold | Integrates per option, as H1; only the geometry differs | Helical number representations (Kantamneni, Tegmark 2025); multi-dimensional features (Engels et al. 2025) | Floor and reverse interchange pass; rank above 1 is needed; the content audit finds no cue information beyond utility | With H1 |
| **H3** | The per-option scalar is expected value, with no risk curvature | Integrates per option without curving payoffs | The risk-neutral benchmark; near-EV behavior reported in some models (Chen et al. 2023) | Bottleneck gates pass; EV beats utility as the aligned target; the EV-matched contrast produces no shift; the curvature profile peaks at α = 1 | 0.10 |
| **H4** | Choice runs on one feature compared across options | Compares, for example, the two maximum payoffs directly | Localized number-comparison mechanisms (Hindupur et al. 2026; Hanna, Liu, Variengien 2023); cue heuristics in quantity comparison (Sasaki et al. 2026) | The max-payoff target wins; a cue-only patch reproduces the effect; the three cells show (0, −, −) | 0.15, with H5 |
| **H5** | Choice runs on several features checked in a fixed order, with stopping thresholds | Compares minimum gains, then their probabilities, then maximum gains (priority heuristic) | Brandstätter, Gigerenzer, Hertwig 2006; bag-of-heuristics arithmetic (Nikankin et al. 2025) | Cue content at the site; operative-cue patches follow the heuristic's stopping stage on diagnostic menus | With H4 |
| **H6** | A value exists, but raw cues also reach the choice | Integrates per option and also routes cues around the value | Self-repair and redundant routing (McGrath et al. 2023); value and attribute signals coexisting in the brain (Hunt, Dolan, Behrens 2014) | A value subspace is sufficient, but layer-span reverse interchange recovers little of the logit gap, or contrasts favor different accounts | 0.25 |
| **H0** | No compact causal handle for the choice | Spreads choice information across tokens and layers, or encodes a value it does not use | Superposition and distributed computation; decodable but inert signals (Walsh, Barkett 2026) | Probes may decode utility, but no intervention beats permuted-target DAS, the full-site floor fails at every site type, and no compact circuit exists | Within 0.40 |

H1 is the stated claim because it makes the sharpest predictions; its gates are in Section 3.3 and Appendix C4. Priors are planning judgments summing to 1.00, and the 0.40 share also covers measurement and confirmation failures (Section 11).

**What "utility" means here.** The target is the choice model fitted to the model's own pilot choices, from one of two families: expected utility with CRRA curvature, or a rank-dependent form that adds probability weighting. The family is selected on pilot data and frozen at Step 3 (C2). This matters because a meta-analysis of 102 estimates across 32 models reports value functions close to linear under the Tversky-Kahneman method (pooled curvature about 1.01) alongside inverse-S probability weighting (γ about 0.81) (Tarabeih 2026). The curvature estimate depends on the fitting method (0.52 under a second method), so the pilot decides. If our models are near-linear in payoffs, a curvature-only utility is nearly expected value, and H1 could not be separated from H3 without the weighting family.

## 2. Why this matters, and what is new

No prior work shows whether the variable causally carrying an option into a model's risky choice is a scalar value or a set of compared cues. Behavioral work shows stable, identifiable risk attitudes that still fail invariance tests. Mechanistic work shows preference directions can be decoded and steered, and that number comparison and arithmetic run on cue-like heuristics.

The same question, integrated value versus attribute-wise comparison, is a long-running debate about the brain (Vlaev et al. 2011; Hunt, Dolan, Behrens 2014). Y1 brings the causal tools that neuroscience lacks to that debate.

| Prior work | What it shows | What Y1 adds |
| --- | --- | --- |
| Mazeika et al. 2025, *Utility Engineering* (2502.08640). **Nearest prior work.** | Coherent utilities over outcomes emerge with scale; linear probes decode them | A causal bottleneck test, not probes alone, on lotteries where utility, EV and cues dissociate |
| Gilg, Beckmann, Paleka, Butlin 2026 (2605.13339) | A probe-derived preference vector steers pairwise choice on Gemma-3-27B | They steer one global direction; Y1 tests an option-specific scalar and its exclusivity |
| Zhu, Yan, Griffiths 2025 (2505.11615) | Risk-preference steering vectors derived from behavior | Theirs is a disposition direction, not a per-option value |
| Buchanan, Foster 2026 (2607.26288) | Letter logits form a random-utility model; twelve models are risk averse but fail invariance | Behavioral foundation; Y1 goes inside the model |
| Hindupur, Orgad, Fel, Ba 2026 (2609.37680) | Qwen compares numbers using linear number representations combined by attention and compared by MLP neurons | A localized comparison mechanism to test against, and the default primary model |
| Hanna, Liu, Variengien 2023 (2305.00586) | A greater-than circuit in GPT-2 | Template for a comparison circuit description in Stage 2b |
| Nikankin, Reusch, Mueller, Belinkov 2025 (2410.21272) | Arithmetic runs on a "bag of heuristics" implemented by sparse MLP neurons | The closest mechanistic analogue of H5 |
| Sasaki et al. 2026 (2606.03982) | Quantity comparison is better explained by cue heuristics than by conversion to a shared scale | Direct H4- and H5-type evidence in a neighboring task; Y1 tests whether risky valuation differs |
| Kantamneni, Tegmark 2025 (2502.00873) | Numbers are represented on a helix with a linear component plus periodic features | Why rank 8 cannot isolate a scalar: three cue magnitudes fit linearly in rank 3 |
| *On the Dissociation of Order and Identity in Number Manifold Representations*, NeurIPS 2026 | Comparison needs a one-dimensional ordered component; identity needs transverse structure; they steer separately | Motivates the rank-1 prediction and the content audit |
| Walsh, Barkett 2026 (2605.25151) | A decodable signal whose steering does not change risky choice | Why probes are insufficient |
| Ferraz, Houf, Ferrea 2026 (2609.07478) | Base and instruct Qwen2.5 choose alike but route incentives differently | Motivates cross-family replication and a base-compatible prompt format |
| Kocielnik et al. 2026 (2610.04125) | Self-report and behavior are steered by near-orthogonal directions | Value is defined from choices, never from self-report |
| Rios-Sialer et al. 2026 (2606.05194) | Attribution and activation patching localize a temporal-preference subgraph in Qwen3-4B; steering shifts discounting | Risky rather than intertemporal choice, and a test of which variable the localized site carries |
| Bianco, Shiller 2026 (2602.19159) | Probes, steering and head ablation trace pain-pleasure trade-offs; effects are distributed across heads | Economic value instead of valence, with rival targets and a bottleneck test |
| Lee et al. 2025 (2509.22818) | Risk-related SAE features drive slot-machine betting under feature patching | Structured lotteries where utility, EV and cues dissociate |
| Owusu, Wiegreffe, Feldman 2026 (2606.12818) | Edge-level circuits carry numerical anchoring; the relevant pathways differ between base and instruct models | A circuit for valuation rather than a numeric bias |
| Darade, Thorat 2026 (2605.22488) | In a toy transformer, probes decode algorithmic intermediates that the causal route does not use; inputs combine late | The same represented-versus-computed question, asked of economic value in a pretrained model |
| Cacioli 2026 (2603.20642) | 7B to 9B instruct models encode magnitudes with log-compressive geometry | Number-encoding curvature is a confound for apparent utility curvature (H1, H2) |
| Tarabeih 2026 (2610.33103) | Meta-analysis of 32 models: little loss aversion, near-linear value under one fitting method, human-like inverse-S probability weighting | Why the utility target includes a probability-weighting family and a long-shot cell |
| Zhu, Yan, Griffiths 2025 (2405.19313) | A small model pretrained on expected-value arithmetic predicts human risky choice | The strongest form of H3: human-like choice from arithmetic alone |
| Andrews 2026 (2608.05015) | Three representation theorems (de Finetti, Afriat, Echenique-Saito) give label-free, continuous coherence penalties; a pass certifies the elicited data only | The Stage 0 rationality profile, and the reason behavior cannot settle the mechanism |
| Chawla, Thompson, Young 2026 (2609.22170) | Intransitive LLM choices are better fit by a mixture of consistent orderings than by one utility plus noise | A mixture fit runs before any DAS; if it wins, value claims are scoped to the dominant ordering |
| Sun 2026 (NeurIPS 2026 EconML workshop) | None of 60 human-derived expected-utility anomalies reproduce in LLMs; a model-specific search finds common-ratio and monotonicity violations | Independence and dominance items are found by search on our own models, not copied from human studies |
| Itzhak et al. 2023 (2308.00225); Xie, Huang, Busemeyer 2025 | Instruction-tuned models show decoy and certainty effects; GPT models show attraction, compromise and similarity effects | Decoy menus as an exploratory value-versus-cue test; a risky option B in half the problems |
| Xu, Yuksekgonul, Zou 2026 (2602.00986) | Sparse value neurons predict state value, with causal evidence | That is the value of being right, not a utility over outcomes; their neuron-level locator is an optional baseline |

**Scope relative to reasoning models.** Y1 studies single-pass choice with no reasoning trace. It isolates the valuation step that any reasoning trace would build on; whether traces change that step is out of scope.

**Delta from Mazeika et al.** They show utilities fitted from pairwise preferences are linearly decodable and grow more coherent with scale. Y1 asks whether a scalar value is the causal bottleneck between an option's description and choice, and whether it is utility rather than EV or cues.

**Not claimed as new:** that preferences are decodable, or that steering a preference direction moves choice.

| Contribution | Holds under |
| --- | --- |
| Scalar bottleneck test (rank-1 sufficiency, reverse interchange, content audit) for value versus cues | Any outcome |
| Rival-target protocol with permuted-target DAS controls, validation selection and one held-out confirmation | Any outcome |
| Curvature-profile probe: does decodability peak at the model's own fitted risk attitude? | Any outcome |
| Behavioral scale sweep and probabilistic heuristic comparison for LLM risky choice | Any outcome |
| Cross-frame interchange as a test of value versus magnitude code | Any outcome |
| Rationality profile of the screened models on representation-theorem indices, with item-level bridges to the internal readout | Any outcome |
| Causal evidence that the model compresses options into a utility before comparison | H1 or H2 |
| A circuit for how the value or cues are computed and read | Stage 2b entry and validation gates pass |
| Within-model transfer of the value readout to certainty equivalents | H1, H2 or H3, plus transfer gates |

### Methods this plan borrows, by step

| Paper | Used for | Step |
| --- | --- | --- |
| Geiger et al. 2024 (2303.02536); Wu et al. 2023 (2305.08809) | DAS and interchange interventions | 7, 8 |
| Arora, Jurafsky, Potts 2024, CausalGym (2402.12560) | Control tasks for interventional methods; permuted-target DAS | 7 |
| Sutter, Minder, Hofmann, Pimentel 2025 (2507.08802) | Why alignment maps stay linear and rank is reported | 7, 8 |
| Makelov, Lange, Nanda 2024 (2311.17030) | Dormant-pathway check; reverse interchange and necessity | 8, 10 |
| Geva, Bastings, Filippova, Globerson 2023 (2304.14767) | Attention knockout for routing | 5 |
| Zhang, Nanda 2024 (2309.16042); Heimersheim, Nanda 2024 (2404.15255) | Activation patching metrics and practice | 4 |
| Syed, Rager, Conmy 2023 (2310.10348); Kramár et al. 2024 (2403.00745) | Attribution patching screen | 11 |
| Wang et al. 2023 (2211.00593); Goldowsky-Dill et al. 2023 (2304.05969) | Path patching for edges | 12 |
| Miller, Chughtai, Saunders 2024 (2407.08734) | Faithfulness depends on ablation choices; preregister them | 13 |
| Marks et al. 2024 (2403.19647); Lieberum et al. 2024 (2408.05147) | Feature-level SAE investigation; required complementary scope under the November 19 amendment (§6.1), subject to circuit entry | 13 |
| Hewitt, Liang 2019 (1909.03368) | Control-task logic, adapted to the curvature profile | 6 |
| Rieskamp 2008 | Probabilistic version of the priority heuristic | 2 |
| Wilcox 2011; Apesteguia, Ballester 2018 | Utility and noise identification | 2 |
| Andrews 2026 (2608.05015); Echenique, Saito 2015; Polisson, Quah, Renou 2020; Kubler, Selden, Wei 2014 | Rationality profile: CCEI with exact GARP, the SEU index E, the objective-EU check | 2b |
| Song, Jennings, Davis-Stober 2025 (2502.10554); Chawla et al. 2026 | Transitivity by model comparison; mixture-of-orderings fit | 2, 2b |
| Wu et al. 2024, pyvene (2403.07809) | One pipeline for patching, DAS and knockout | All |

## 3. Core design: the scalar bottleneck test

The core evidence is whether one dimension at the option's site carries, and exclusively carries, the option's contribution to choice. The cell sign patterns (Section 3.4) and the cross-frame interchange (Section 3.6) are secondary checks.

### 3.1 What an interchange is, and what it is not

An **interchange intervention** runs one model on a recipient prompt while copying a subspace's activations from a donor prompt, at the same layer and token position. The donor is a different prompt through the same model, not a different model. It differs from the recipient in one option, so the intervention swaps that option's internal representation.

Residual-stream activations do not transfer between models. Each model learns its own basis, and hidden sizes often differ. Cross-family replication (Step 14) therefore reruns the whole test inside the second model and compares conclusions, never activations. Comparing representations across models is a different measurement (model stitching, Bansal, Nakkiran, Barak 2021; crosscoders, Lindsey et al. 2024) and is out of scope for Y1.

Every effect is measured as the change in the **choice logit gap**, logit(A) minus logit(B) at the answer position. Probability changes saturate when the recipient is confident, so recipients are restricted to near-indifference (Section 5).

### 3.2 Why the sign pattern alone cannot decide

If a swapped subspace carries everything downstream uses about option A, the model behaves as if it saw the donor menu. Iso-utility pairs are built so that donor-menu behavior matches recipient behavior under fitted utility. So any mechanism consistent with the behavior produces the H1 sign pattern.

|  | Model V (scalar value) | Model C (cues) |
| --- | --- | --- |
| At option A's final token | Utility of A | Minimum gain, its probability, maximum gain |
| Downstream | Compare scalars | Compare cues; reproduces utility-consistent choices on these menus |
| Activation patching finds a site | Yes | Yes |
| Probe decodes fitted utility | Yes | Yes, as a function of the stored cues |
| Three-cell pattern from a full-content swap | (+, 0, +) | (+, 0, +) |
| Rank-1 swap | Full effect | Most effect lost |
| Reverse interchange | Choice follows the forced value | Choice follows the donor's cues |
| Content audit | No cue content beyond value | Cue content present |

Only interventions that put the model into states ordinary inputs never produce can separate V from C. The bottleneck test is built from those. One caveat: if V stores its scalar on a curve rather than a line, the rank-1 swap can also lose effect. The content audit separates that case from C (Section 3.3).

### 3.3 The four parts of the bottleneck test

| Part | What it does | Supports H1 or H2 | Supports H4, H5 or H6 |
| --- | --- | --- | --- |
| Full-site floor (checked first) | Swap the entire residual vector at the site; compare with running the real donor prompt | The whole-vector swap carries most of the input-swap effect | The site is bypassed; widen it before reading any rank result |
| Rank-1 sufficiency | DAS at ranks 1, 2, 4, 8; compare with the full-site swap | Rank 1 carries nearly all of the full-site effect; added rank buys little | Accuracy keeps rising with rank, with cue content present |
| Reverse interchange | Run the donor prompt; patch the recipient's value subspace at every layer from the site to the answer | The forced value overrides the donor's own numbers | The donor's cues still drive choice |
| Content audit | At a selected rank above 1: decode each cue from the projection, conditional on fitted utility. At rank 1: test whether the scalar tracks utility better than EV or any single cue | No cue information beyond utility; at rank 1, utility wins every comparison | Cue information is present; or, at rank 1, a single cue wins |
| Input-swap reference | Run the real donor menu end to end; express each subspace effect as a fraction of it | The subspace carries most of the natural effect in Cells 1 and 3 | The subspace carries little of it |

Numeric thresholds for every part are set once, in Appendix C4.

The full-site floor comes first, because a ratio to a whole-vector swap that barely moves choice means nothing. The input-swap reference, not the fitted prediction, is the denominator, because fitted predictions carry model misfit. All parts are judged against DAS fit to permuted targets (Appendix C1).

Reverse interchange holds the patch across layers because later layers at the same token can re-read the donor's numbers and rebuild the value. That compensation is a known form of self-repair (McGrath et al. 2023; Rushing, Nanda 2024). The single-layer version is still run, and the gap between the two is reported as a measure of self-repair, never as a gate.

The content audit is correlational; it characterizes what the swap moved and carries no causal claim on its own. At rank 1 the projection is a single number, so conditioning on utility leaves only noise; the audit is replaced there by an identity check against EV and each cue.

**A curved scalar is not a cue.** Numbers in language models sit on helices with a linear component (Kantamneni, Tegmark 2025), and some features are irreducibly multi-dimensional (Engels et al. 2025). A value stored the same way can need rank 2 or 3 while carrying nothing but utility. Rank alone therefore never decides H4 or H5; rank above 1 together with cue content does.

### 3.4 Secondary check: the three-cell interchange with same-format donors

For illustration, assume expected utility with u(x) = √x; in the experiment, utility is fitted to each model's pilot choices. The recipient's option A is a 50% chance of $100, otherwise $0. Option B is $40 for sure (utility 6.32) and is never swapped. Every donor keeps A's format: two outcomes, a stated probability, the same template.

| Cell | Donor for A | Utility | EV | Max | Min | H1 | Max-payoff | H3 | Priority heuristic |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Recipient | 50% of $100, else $0 | 5 | 50 | 100 | 0 |  |  |  |  |
| 1. Value differs, max matched | 80% of $100, else $0 | 8 | 80 | 100 | 0 | + | 0 | + | 0 |
| 2. Iso-utility, max differs | 25% of $64, else $16 | 5 | 28 | 64 | 16 | 0 | − | − | 0 |
| 3. EV matched, utility differs | 50% of $64, else $36 | 7 | 50 | 64 | 36 | + | − | 0 | + |

The priority heuristic chooses B for the recipient and Cells 1 and 2, on the minimum-gain gap. In Cell 3 the minimum-gain gap (4) falls below the aspiration level (6.4), so it moves to the probability of the minimum and chooses A. The sure option's probability-of-minimum is 1; Appendix C5 fixes this handling.

These signs are predictions about donor-menu behavior. They test whether the found subspace is a partial cue carrier (for example, max payoff alone), not whether the model computes a value; Section 3.3 does that. H1 and H5 (the priority heuristic) differ only in Cell 1, so Step 9 adds heuristic-diagnostic menus where they disagree. Real stimuli balance digit length, which this example does not.

**Cell 4: the long-shot cell.** The illustration for Cells 1 to 3 assumes a curvature-only utility. Cell 4 separates curvature from probability weighting. The donor is a 20% chance of $250, otherwise $0: expected value stays at 50 and digit count is matched. The weighting row uses a linear value function with γ = 0.81 for illustration; in the experiment both families are fitted.

| Account | Recipient: 50% of $100 | Donor: 20% of $250 | Predicted shift toward A |
| --- | --- | --- | --- |
| Curvature only, u(x) = √x | 5.0 | 3.2 | − |
| Probability weighting, linear value | 48.5 | 59.9 | + |
| Expected value | 50 | 50 | 0 |
| Max payoff | 100 | 250 | + |
| Priority heuristic | B | B | 0 |

Probability weighting and max payoff share a sign here, so Cell 4 alone cannot separate them; Cell 1 (max matched), the content audit and the Step 9a cue patch do. Cell 4's job is to test which utility family the located variable follows.

### 3.5 Where to look, and how information is routed

In a decoder-only model, the final token of the first-listed option cannot attend to the second option. A signal there cannot be an inter-option comparison, making it the cleanest candidate for per-option value. When an option is listed second, its final token can already see the first, so the two listing positions are analyzed separately rather than averaged.

The answer position can also read option A's number tokens directly, at every layer. Patching only the option's final token leaves that route open. Step 5 runs attention knockout before any DAS fit. If knocking out answer-to-number-token edges above the candidate layer costs more than 20% of the logit gap, the site is widened to the option span or moved to per-option slots at the answer position.

If valuation is deferred to the answer position, H1 requires two separately bound value slots there. A single value-difference signal is the output of a comparison and does not separate H1 from H4 or H5.

### 3.6 Secondary check: cross-frame interchange

A value is unit-free; a magnitude code is not. The donor states option A in cents ("80% chance of 10000 cents") and the recipient in dollars, or the donor uses a fraction where the recipient uses a percent. The subspace is learned on the canonical frame only, so invariance across frames is tested, never trained.

|  | Model V (scalar value) | Magnitude or cue code |
| --- | --- | --- |
| Dollars-to-cents swap of the selected subspace | Same effect as the within-frame swap | Effect lost, or choice moves as if payoffs were 100 times larger |
| Percent-to-fraction swap | Same effect | Effect lost if the code is tied to the digit string |

Donor and recipient differ in token count across frames, so sites are aligned by role (the option's final token), not by absolute position. Thresholds are in C5. The test reuses the frames in Section 5 and adds no DAS training. A failure does not by itself show a cue mechanism: a value stored in a frame-specific code would fail too, so a pass on the bottleneck gates with a cross-frame failure is reported as a frame-bound scalar (Section 8).

## 4. Models and elicitation

We screen 4 to 6 open-weight instruct models behaviorally, plus a Qwen2.5 scale sweep, then take one primary and one replication model from a different family into the mechanistic stages.

| Criterion | Why it matters |
| --- | --- |
| Open weights, about 7B to 20B parameters | Keeps DAS and circuit costs inside the budget (Section 10) |
| Passes the Stage 0 gates | A model that behaves like an EV maximizer cannot separate utility from EV |
| Clears the coherence precondition | A fitted utility is a meaningful target only if the model's choices are rationalizable (C2) |
| Existing interpretability assets | A localized comparison mechanism (Hindupur et al.) or public SAE suites (Gemma Scope, Llama Scope) make Steps 9 and 13 cheaper |
| Number tokenization | Qwen and Gemma split numbers into single digits; Llama 3 uses multi-digit chunks. Cross-family agreement is therefore informative. |

**Default primary model:** `Qwen2.5-7B-Instruct`, if it passes the gates, because its comparison mechanism is already localized.

**Replication candidates:** `Gemma-2-9B-it` or `Llama-3.1-8B-Instruct`.

**Behavioral scale sweep.** Qwen2.5 1.5B, 3B, 7B and 14B instruct run through the Stage 0 screen only. It costs inference only and tests whether the behavioral signature changes with scale, as Mazeika et al. report for utility coherence.

| Measurement | Output | How it is read | Used in |
| --- | --- | --- | --- |
| Choice | Exactly 1 token from {A, B} | Logits over valid labels at the answer position; no generation or chain of thought; each label a single token in every tokenizer | All mechanistic work |
| Certainty equivalent | Dollar amount on a fixed grid | Teacher-forced scoring over the grid, giving a full distribution | Curvature identification; transfer test (Step 15) |
| Continuous allocation | Integer 0 to 100 on budget lines | Teacher-forced scoring over 0, 5, ..., 100 | Rationality profile only (Step 2b): GARP, CCEI, MPI, E |
| Three-way choice | Exactly 1 token from {A, B, C} | Logits over valid labels | Decoy menus (Step 2b); behavioral, plus one exploratory readout |
| Probability report | Integer 0 to 100 percent | Teacher-forced scoring over 0, 5, ..., 100 | Dutch-book profit L(p) (Step 2b); behavioral only |

Single-pass choice is the target regime. Models trained to use filler tokens can do extra computation with them (Pfau, Merrill, Bowman 2024); that regime is out of scope. Valid-label mass is reported for every model and template, with a GO threshold of 0.95.

### 4.1 Recorded model and elicitation amendments

The current production roster is the six distinct checkpoints already named above:
Qwen2.5-1.5B/3B/7B/14B-Instruct, Gemma-2-9B-it and Llama-3.1-8B-Instruct. Qwen14B
participates in the behavioral screen without duplicate collection. The December 9
amendment extends Steps 4–10 to each eligible roster model; primary-only
conditional circuits/SAEs and fixed inferential roles are recorded in scientific-spec.yaml.
Primary and replication selection still depend on behavioral evidence; a configured
candidate is not a selected winner. Each eligible phase has independent primary
and joint secondary conditions (§6.1).

The [November 19 scope amendment](../mech-interp-econ-rational-prob-coherence/decisions/USER-2026-11-19-evaluation-scope.yaml)
also requests additional Qwen/DeepSeek families and dense/MoE support through a
120B total-parameter ceiling, including live mechanistic support. Exact additional
checkpoints, assets, placement and resources remain unresolved. That broader historical request is outside the accepted six-model rental manifest;
additional checkpoints/placement require a separately specified expansion. The six-model
implementation does not establish that broader capability, and one H100 is not
assumed sufficient for its inference, gradients or SAE workloads. The core
screen's selection rules and cross-family replication remain as specified in C2.

The [November 22 response-protocol adoption](../mech-interp-econ-rational-prob-coherence/decisions/USER-2026-11-22-response-protocol-adoption.yaml)
uses an empty-assistant answer boundary for single-token choices and A–U codes for
all 21 CE amounts on the existing dollar grid. The measurement table and Appendix D
describe economic quantities; their historical literal answer examples do not
override this versioned rendering protocol. Other numerical tasks retain complete
teacher-forced candidate menus. Preserve semantic label/code maps, raw label
probabilities, valid-label mass and deterministic tie records. Code compliance is
not evidence of economic consistency or utility identification. No reasoning,
free generation or stochastic choice sampling is added.

## 5. Stimuli

All stimuli are generated programmatically with controlled confounds, including same-format donors, a near-indifference filter on recipients, mixed-gamble items and a risky option B in half the problems.

| Component | Count |
| --- | --- |
| Confirmatory problems | 600 gain-domain, plus 150 mixed or loss-domain problems used behaviorally only |
| Pilot problems, used only for fitting and design | 150 |
| Interchange pairs per cell, from held-out test problems | About 200 |
| Heuristic-diagnostic menus (Step 9) | At least 100, where fitted utility and the probabilistic heuristic disagree |
| Certainty-equivalent items (Step 15) | 120, the held-out test lotteries |
| Dominance pairs (Step 10) | 100, one option at least as good in every state and better in one |
| Preference-reversal pairs (Step 15) | 60 pairs of a high-probability bet and a high-payoff bet, matched on EV |
| Long-shot pairs (Cell 4) | About 200, from held-out test problems, matched on EV and digit count |
| Cross-frame pairs (Step 9c) | The Cell 1 and Cell 3 pairs, re-rendered with the donor in the cents or fraction frame |
| Independence items (Step 2b) | 120 common-ratio and common-consequence quadruples |
| Transitivity triples (Step 2b) | 100 triples of gain-domain lotteries, each shown as its three pairwise menus |
| Decoy menus (Step 2b) | 100 triples: target, competitor and an asymmetrically dominated decoy, with the decoy listed before and after the target |
| Belief batches (Step 2b) | 50 batches of about 20 logically related events over a known partition |

**Mixed and loss-domain items** exist so CPT loss aversion is identifiable. Mechanistic stages use gain-domain items only, keeping the rival targets comparable.

**Option B.** Option B is a sure amount in half the problems and a two-outcome lottery in the other half, and B type is a preregistered stratum. Instruction-tuned models have been reported to show a certainty effect (Itzhak et al. 2023), so a sure reference option should not be built into the headline. Worked examples in this document use a sure B for readability.

**Same-format donors.** Every donor keeps the recipient option's outcome count, probability format and template, and matches its token length within one token. Risky-to-sure contrasts are run separately as a certainty-effect probe, never pooled into the cells.

**Near-indifference recipients.** Recipients are kept only if the pilot-fitted model puts the absolute choice logit gap at 1.5 or less (P between about 0.18 and 0.82). This keeps every effect measurable on the logit scale.

| Variant | Levels |
| --- | --- |
| Frames | 4: canonical; units (dollars versus cents); probability format (percent versus fraction); label set (A/B versus 1/2) |
| Option order | 2, analyzed separately for mechanistic work |
| Prompt templates | 3, each reported separately; at least one also works few-shot on base models |

**Splits.** Problems split 360 train, 120 validation and 120 test, from the 600 confirmatory problems. Every variant of a problem stays in one split.

**Budget menus.** Two sets, both behavioral. The Afriat set follows Choi, Fisman, Gale, Kariv 2007: the model allocates between two state-contingent securities (state probabilities 1/2, 1/3 or 2/3) on 100 budgets. Prices are drawn from a continuous distribution and rendered at fixed precision, each budget is elicited in its own prompt, and an exact GARP check runs beside the CCEI, because the CCEI can equal 1 while GARP fails when budgets tie (Andrews 2026, Lemma 1). The SEU set has 3 states and 40 budgets per dataset, with state prices drawn on [0.3, 3.0]; in the thesis's scorer benchmark (November 11), a 2-state design had no power against agents that satisfy GARP but not subjective expected utility. Every dataset fixes one role for the model, and each formal problem appears in more than one wording inside the same dataset, so one index penalizes inconsistency and framing together (Andrews 2026, Section 5). Budget menus are not used for transfer, because an allocation task has no per-option value to read.

| Confound control | Threshold |
| --- | --- |
| Any single cue (max payoff, min payoff, max probability, option position, digit count) predicting the utility-preferred option on the dissociation set | AUROC 0.65 or lower; otherwise regenerate |
| All nuisance features jointly (position, label, digit count, token length, template), logistic regression | AUROC 0.60 or lower |
| Correlation of fitted utility with EV, and with max payoff, across dissociation items | 0.7 or lower |
| Option position and label | Fully counterbalanced; position term modeled explicitly |
| Digit length and token length of payoffs | Balanced across cells; donor and recipient within one token |

Iso-utility and EV-matched pairs use pilot-only fits. Cell 2 pairs must stay near iso-utility after propagating parameter uncertainty (Appendix C3), or they are redesigned before caching.

## 6. Experimental plan

Five stages run from November 17, 2026 to January 3, 2027; the circuit stage and replication run in parallel after the variable-level tests, and the headline is decided January 4. The schedule was re-baselined on November 16 because no experiment had run. All dates are targets conditional on the gates; a missed gate shifts later dates rather than weakening controls.

```mermaid
flowchart LR
    S0["Stage 0: Behavior and preregistration<br/>Nov 17 to Nov 29"]
    G0{"Utility beats EV and a<br/>probabilistic heuristic?"}
    EV["Proceed with EV<br/>as the scalar target"]
    S1["Stage 1: Localize, route, probe<br/>Nov 30 to Dec 7"]
    G1{"Usable site found,<br/>routing fixed?"}
    BO["Behavioral results only"]
    S2a["Stage 2a: Variable-level causal tests<br/>Dec 8 to Dec 19"]
    G2{"Entry gate: 70% of effect<br/>in 10 heads or fewer?"}
    S2b["Stage 2b: Circuit<br/>Dec 20 to Jan 3"]
    DC["Report: distributed,<br/>no compact circuit"]
    S3["Stage 3: Replicate and transfer<br/>Dec 20 to Jan 3"]
    H["Headline decided, Jan 4<br/>H0 to H6"]

    S0 --> G0
    G0 -- yes --> S1
    G0 -- no --> EV --> S1
    S1 --> G1
    G1 -- yes --> S2a
    G1 -- no --> BO --> H
    S2a --> G2
    S2a --> S3
    G2 -- yes --> S2b
    G2 -- no --> DC
    S2b --> H
    DC --> H
    S3 --> H

    classDef core stroke-width:3px
    class S2a core
```

Stage 2a carries the headline. Stage 2b starts only if its entry gate passes, and Stage 3 runs alongside it.

### Stage 0: Behavior and preregistration (November 17 to November 29)

| Step | Action | Plan |
| --- | --- | --- |
| 1 | Build | Generate gain, mixed and loss lotteries, same-format interchange pairs (including long-shot and cross-frame pairs), heuristic-diagnostic menus, certainty-equivalent items, both budget sets and the profile items (independence, transitivity, decoy menus, belief batches). Run single-cue and joint nuisance confound checks. |
| 2 | Screen | Fit EV, EU with CRRA, a rank-dependent form with probability weighting, CPT on the mixed items, a probabilistic priority heuristic (Rieskamp 2008), single-cue baselines and a mixture of orderings (Chawla et al. 2026) on 4 to 6 models plus the Qwen2.5 scale sweep. Select the utility family on pilot data (C2). Report held-out log loss, hit rate and calibration. Use contextual-utility or random-parameter specifications (Wilcox 2011; Apesteguia, Ballester 2018). |
| 2b | Profile | Rationality profile on every screened model, inference only: CCEI with exact GARP and the money-pump index; the SEU index E with an objective-EU check; Dutch-book profit L(p); independence (common-ratio and common-consequence items); transitivity; dominance; regularity on decoy menus. The profile is descriptive, except that the primary model must clear the coherence precondition (C2). Apart from that precondition it blocks nothing and may finish during Stage 1. |
| 3 | Freeze | Choose the two model families and the utility family. Preregister splits, rival targets, permuted-target controls, bottleneck gates, circuit entry gate and ablation methodology, logit-scale power simulations, and decision precedence. |

### Stage 1: Localize, route and probe (November 30 to December 7)

| Step | Action | Plan |
| --- | --- | --- |
| 4 | Localize | Activation patching across layers at each option's final token, the option span and the answer position, scored on the logit gap. |
| 5 | Route | Attention knockout of answer-to-option edges (final token versus number tokens) above each candidate layer. Fix the site type (single token, option span or answer slots) before any DAS fit. |
| 6 | Probe | Ridge probes for fitted utility, EV and each cue. Curvature profile on the dissociation set only, where α changes the ordering of lotteries: held-out R² across a grid of CRRA α. If the selected family includes probability weighting, a matching weighting profile across a grid of γ on the long-shot items. Baselines: parsed-number regression, a layer-1 probe, and number-encoding curvature at the payoff tokens (C2). Optional: the neuron-level value locator of Xu et al. 2026 as a non-DAS check on site selection. Probes select candidate sites only. |

### Stage 2a: Variable-level causal tests (December 8 to December 19)

| Step | Action | Plan |
| --- | --- | --- |
| 7 | Compare rival targets | DAS for H1 (fitted utility under the selected family), H3 (EV) and H4 (max-payoff) targets at ranks 1, 2, 4, 8 on the same pairs and budgets. Each target is scored only on story-consistent items, where its own choice model already predicts the unpatched choice. Ten permuted-target DAS fits at the winning configuration. Select on validation; freeze. |
| 8 | Bottleneck test | On held-out problems, primary analysis first: full-site floor, rank-1 sufficiency, reverse interchange held from the site to the answer (single-layer version reported as self-repair), content audit at the selected rank, and input-swap reference (Section 3.3). |
| 9 | Cell and cue tests | Three-cell sign check with same-format donors, plus Cell 4 (long-shot). 9a: reproduce Hindupur et al.'s comparison result in our format, then patch max payoff on max-changing contrasts. 9b: patch the priority heuristic's operative cue on heuristic-diagnostic menus. 9c: cross-frame interchange of the selected subspace (dollars to cents, percent to fraction), with no retraining. 9d (exploratory): on decoy menus with the decoy listed before the target, compare the target's decoded value with and without the decoy. |
| 10 | Necessity, degradation and bridge | Resample-ablate the winning subspace; check valid-label mass, unrelated-text perplexity and ARC-Easy. Correlational bridge on the 100 dominance pairs: do items where decoded value and choice disagree concentrate FOSD violations? If the preset pairs yield too few violations, an adversarial search over the generator supplies more (C5). The same bridge is run on independence and transitivity violations from the profile. |

### Stage 2b: Circuit, conditional (December 20 to January 3)

Entry gate: Stage 2a complete, and knockout attributes at least 70% of the choice effect to at most 10 attention heads plus identifiable MLP layers. Otherwise report "distributed, no compact circuit" as a finding and stop. The circuit target follows the Stage 2a result: for H1 or H2, how the value is computed at the option token and how the answer position reads it; for H4 or H5, which heads move which cues and where the comparison happens.

| Step | Action | Plan |
| --- | --- | --- |
| 11 | Screen components | Attribution patching (Syed, Rager, Conmy 2023; Kramár et al. 2024) scores every head and MLP; top candidates are verified with real activation patching. |
| 12 | Trace edges | Path patching (Wang et al. 2023; Goldowsky-Dill et al. 2023) between verified components gives which head writes and which head or MLP reads. |
| 13 | Validate | Faithfulness, completeness and minimality under a preregistered resample, edge-level, position-specific ablation (Miller, Chughtai, Saunders 2024). Required complementary SAE/path investigation under the November 19 scope amendment, with exact asset compatibility, fidelity and live controls as specified in §6.1; circuit entry remains conditional. |

### Stage 3: Replicate and transfer (December 20 to January 3, parallel)

| Step | Action | Plan |
| --- | --- | --- |
| 14 | Replicate | In the second family, rerun Steps 4, 5, 7 (winning target only, plus permuted controls), 8 and 10. A mismatch is reported, not averaged. |
| 15 | Transfer | First check that the model's certainty equivalents order lotteries as its choices do, including on the preference-reversal pairs (Lichtenstein, Slovic 1971). If they agree, freeze the winning readout and test whether decoded value predicts the certainty equivalent better than an EV readout. If they do not, report the reversal as a behavioral finding and skip readout transfer. |

**Scope.** The calendar cannot hold circuit work, full replication and budget-menu transfer by January 3. Budget-menu transfer is cut, replication covers the variable-level tests in the second family, and the circuit runs on the primary model only. If time runs short, cut order is: the exploratory profile items (decoy menus, belief batches, adversarial search), then Step 15, then Stage 2b validation depth, then Step 14. Steps 1 to 10 on one model, including Cell 4 and Step 9c, are the minimum publishable scope.

That minimum describes the original core paper, not completion of all subsequent
user-requested capabilities. The expanded scope below must be delivered or reach
an honestly recorded terminal branch under its gates; it cannot be silently
discarded by calling the core minimum a full implementation. A scientific failure
is a reportable outcome, not permission to change the headline or seek a new test
winner. Any scope reduction beyond the existing cut order needs an explicit decision.

### 6.1 Expanded investigations and their scientific boundaries

**Joint histories (secondary).** Each model receives its own previous questions
and highest-scoring permitted answers, followed by the next question, without
outcome, reward or correctness feedback. Retain ties and the frozen-grid tie rule.
Independent prompts remain fresh conversations. The resolved pilot policy is in
[STUDY_DESIGN.md](../plans/STUDY_DESIGN.md): per-problem forward/reverse traversals,
with declared reset and context limits. Profile datasets and train/validation
require their own resolved history policies; pilot resets cannot be copied blindly.
Recompute full transcripts with KV caching disabled for recording, preserve parent
hashes and offsets, and never truncate histories or cross protected splits.

Joint fits and profiles are conditioned on realized histories and reported
separately, paired to independent observations by connected problem/history
clusters. Repeated turns are not independent observations; nonstationary histories
do not automatically describe one stationary preference distribution. Resolve
grouping, history covariates, identification and dataset-level profile semantics
before dependent analysis. Joint findings cannot select or rescue the independent
primary mechanism.

**Adaptive indifference elicitation (exploratory).** The v1.4 extension measures
the monetary crossing of the conditional lottery-choice probability through 0.5
with deterministic, bounded search. Before inference specify lottery selection,
finite amount grid/support, anchors, query budget, stopping/tie rules, presentation
schedule, monotonicity checks, fixed evaluation panel and failure handling. Retain
no-crossing, reversals, unusable formats and budget exhaustion as outcomes. Merge
duplicate formal CE lotteries while preserving source links. Report a search
bracket separately from a confidence interval and from direct-CE mean/mode; a sharp
transition is not a risk-aversion estimate. Robustness work compares common anchors
and declared label/order/CE-code mappings without changing the primary protocol.
Specify the estimand and dependent-cluster resampling, validate uncertainty by
simulating the entire controller, and retain a response-independent evaluation
panel. These settings remain unresolved and add no primary gate.

**Complementary path patching and SAEs (required amended scope, conditional stage).**
The November 19 amendment supersedes the original optional, descriptive-only SAE
check. After behavior fitting and applicable C6/HUMAN-5 entry, investigate both
component paths and sparse features. A failed circuit-entry gate terminates that
branch; the amendment does not authorize earlier site discovery or repeated test
confirmation. Path interventions require specified sender/receiver components,
token roles, donor alignment, off-path handling and live forwards in the original
model. Cached donor states alone do not measure downstream effects.

For SAEs, inventory exact checkpoint/revision, layer/hook, width, normalization,
scaling, dtype, dictionary size/sparsity and license. Prefer compatible public
dictionaries and validate task-domain reconstruction and behavioral fidelity;
family name or matching width is insufficient. If matched assets are unavailable,
specify auxiliary SAE fitting on eligible within-model training residuals: corpus,
sites, objective, dictionary sizes, seeds, optimizer, resource limits, validation
selection and resumable training state. Keep the LLM frozen; never train or select
on protected test residuals. SAE training is conditional on asset availability,
whereas the complementary investigation is required within an entered branch.

Feature associations remain descriptive until live interventions and controls
support causal claims. Compare feature and path interventions on the same eligible
contrasts against fitted utility, EV, payoff/probability cues and answer identity;
report agreement, redundancy and disagreement. Include the existing permuted-target
DAS, matched-random, input-swap and degradation controls. A readable feature label
or graph cannot replace the primary bottleneck battery or change C8 precedence.

**Adaptive path-search extension (exploratory).** Freeze intervention policy and
donor alignment before evaluation. Evaluate baseline and intervention at common
amounts, preserve both complete traces, and distinguish crossing-shift bounds
from cluster-bootstrap effect CIs. Add no-op/self-donor and matched random-path
controls to the required causal controls; these do not replace permuted-target DAS
or random subspaces. Resolve evaluation anchors, uncertainty, workload and
checkpoint-specific path acceptance before execution. This is V14-10, not a
substitute for Steps 7–10 or permission to enter the circuit stage early.

## 7. Evidence standards

Probe results and causal results are reported separately; no probe result carries a causal claim. Every probe reports a curvature-profile control, a parsed-number baseline, a layer-1 baseline and selectivity.

**Primary analysis.** One analysis is primary: the first-listed option, the canonical template and frame, on the primary model. Every other position, template, frame and family is secondary. Secondary results are reported in full and can qualify a primary result, but never rescue a failed one. Without this rule, roughly 48 gate-by-condition checks at a 5% error rate would yield two or three chance passes (Simmons, Nelson, Simonsohn 2011; Gelman, Loken 2014).

**Secondary and exploratory additions.** Cell 4, the cross-frame interchange and the item-level bridges are secondary: they can qualify a headline, never rescue one. Decoy menus, the adversarial dominance search and the neuron-level locator are exploratory and are labeled so wherever they appear. None of them adds a gate to the primary analysis.

**Rationality profile.** Every profile index is computed within one fixed role, on the rendered prices, with the tie rate logged, and is reported beside the same index for random choosers on the same design (Bronars 1987). Profile indices are behavioral and carry no claim about internals.

Every causal claim reports the logit-gap effect with a cluster-bootstrap confidence interval, the permuted-target DAS control, matched random subspaces, and a degradation check (valid-label mass, unrelated-text perplexity, ARC-Easy). Effects are also expressed as a fraction of the input-swap effect.

All variants of one economic problem stay in one split, and connected donor and recipient problems share a resampling cluster. Power depends on independent clusters, not raw pair counts.

Cell 2 is an equivalence test on the logit scale, with fitted-parameter uncertainty propagated, never a nonsignificant difference. Selection happens on validation data, and the frozen confirmation runs once. Each prompt template and each listing position is reported separately.

Circuit claims report faithfulness, completeness and minimality under the preregistered ablation, plus the same scores for random component sets of equal size. Because faithfulness depends on ablation choices (Miller, Chughtai, Saunders 2024), the ablation methodology is frozen in Stage 0 and reported in full.

## 8. Outcomes and headline decision (made January 4)

A validation winner earns a headline only if its held-out bottleneck tests and causal controls pass. A failed prediction is not permission to choose another winner from the test set.

| Outcome | Requires | Headline |
| --- | --- | --- |
| H1 | Utility wins validation over EV and max payoff and beats permuted controls; all bottleneck parts pass at rank 1, including the full-site floor; three-cell check matches; necessity and degradation pass | The model compresses each option to a utility before comparing |
| H2 | As H1, but rank above 1 is needed and the content audit finds no cue content beyond utility | The model computes a utility and routes choice through it, stored on a curved low-dimensional manifold rather than a line |
| H1 or H2, frame-bound | As H1 or H2, but the cross-frame interchange fails (C5) | A scalar bottleneck exists in the canonical frame; it is not shown to be unit-free, so no common-value-code claim |
| H3 | As H1 or H2, with EV winning and the EV-matched contrast producing no shift | A scalar bottleneck exists, but it is expected value; no curvature claim |
| H4 or H5 | Cue content present at the selected rank, and cue-specific patches (Step 9) move choice as the fitted cue model predicts | Choice runs on compared cues; name the supported cue model |
| H6: value without bottleneck | A value subspace is sufficient, but reverse interchange held across layers recovers little of the logit gap (C4) | Value is computed but parallel cue routes also drive choice |
| H6: other | Reliable effects support value on some contrasts and cues on others | Report which contrasts support which; not proof of two mechanisms |
| Unresolved | Tied winner, failed confirmation, failed power, degradation or full-site floor, or a gate result inside its uncertainty band | No forced headline; report the discrepancy |
| H0: decodable, causal use not shown | Probes pass; interventions do not beat permuted controls | A search-specific null, not proof of inertness |
| Behavioral only | No site passes Step 4 | No mechanistic conclusion |

The circuit stage adds one of three secondary findings to any headline: a validated compact circuit, a partial circuit that fails a validation gate, or "distributed, no compact circuit" when the entry gate fails. None of the three changes the headline category. Appendix C8 gives the full precedence rules.

Cell 4 qualifies the content of a value headline. If the shift follows the selected family, the headline names it (curvature, or probability weighting). If the shift contradicts it, the headline is a value with no curvature or weighting claim.

## 9. What this proposal cannot show

**Within-model scope.** All interventions are within one model. Agreement across families is agreement of conclusions, not of representations.

**Scope of the subspace claim.** A subspace that passes is a sufficient causal handle for the tested contrasts; with the bottleneck test it is also shown to be exclusive at that site. It is not the whole mechanism. DAS can activate dormant pathways (Makelov, Lange, Nanda 2024), which is why reverse interchange and necessity are required.

**Linear alignment.** Alignment maps are linear rotations. Unconstrained nonlinear maps can align almost any algorithm to almost any network (Sutter, Minder, Hofmann, Pimentel 2025), so a linear null does not show that a nonlinearly encoded value is absent.

**Self-repair.** Later components can compensate for a patch (McGrath et al. 2023; Rushing, Nanda 2024). Holding the reverse interchange across layers limits compensation at the patched token. It cannot rule out compensation routed through other positions, which the full-site floor and attention knockout bound but do not eliminate.

**Circuit scope.** A validated circuit is valid under the preregistered ablation and contrast set. Other ablations can give different faithfulness scores and different optimal circuits (Miller, Chughtai, Saunders 2024).

**Economics measures.** GARP, CCEI, MPI, E and L(p) describe behavior on the elicited menus, not internals and not untested menus (Andrews 2026). The budget and belief indices come from allocation and report tasks, not from the binary choices the mechanistic work uses, so they bear on the mechanism only at the level of the model. Item-level bridges are limited to tests built from binary lottery menus (dominance, independence, transitivity) and are correlational.

**Regime.** Results hold for the tested models, formats and single-pass choice. Reasoning traces are not studied.

## 10. Compute, tooling and timeline

The original November 16 core plan estimated 43 to 99 A100-hours (about 22 to 59 H100-hours), with compact activation storage near 17 GB per model. These are historical planning figures, not measured H100 acceptance or an estimate for the amended joint, full-component, SAE or expanded-model scope. The high end leaves almost no buffer inside the original 100-hour request; the week-1 benchmark decides whether its grid is trimmed under the existing budget rule. Reforecast each expanded workload from actual measurements.

**Activation cache.** Size = layers × cached positions × hidden size × prompts × 2 bytes (bf16).

The following table describes the original compact site caches only. Full-token
residual/component archives must additionally account for actual sequence lengths,
all declared boundaries, candidate branches and joint-history recomputation;
attention-pattern storage can be quadratic in context length. Include metadata,
temporary writes, sparse codes, dictionary/optimizer state, host/device headroom
and I/O. Print/log an estimate and enforce capacity before every caching job.
The current production behavioral sweep has capture off and therefore does not
automatically produce an SAE corpus. The recorded eligible-early-capture amendment
permits storage/apparatus validation only under its split/sequestering rules;
internal scientific analysis still waits for behavioral fitting and applicable
freeze/decisions. Test activations remain protected until authorized Step 8.

| Design | Layers | Positions | Prompts | Qwen2.5-7B (hidden size 3,584) |
| --- | --- | --- | --- | --- |
| Stage 1 screen (canonical frame, 2 orders) | 28 | 3 | 1,200 | 0.72 GB |
| Confirmatory (600 × 4 frames × 2 orders × 3 templates) | 28 | 3 | 14,400 | 8.7 GB |
| Option-span cache at the 3 selected layers (about 25 positions) | 3 | 25 | 14,400 | 7.7 GB |
| Cell 4 and cross-frame pairs (about 800 extra prompts) | 28 | 3 | 800 | 0.5 GB |
| Attribution and path patching | n/a | n/a | n/a | Computed online; only scores stored |

Other models scale with layers × hidden size: Gemma-2-9B is about 13 GB and Llama-3.1-8B about 11.3 GB at the confirmatory size. Caching does not reduce DAS cost, because each training step reruns the model from the patched layer.

| Item | Fits | Planning estimate (A100-hours) |
| --- | --- | --- |
| One DAS fit (5,000 pairs) | 1 | 0.3 to 1; benchmark in week 1 |
| Primary family: grid (3 targets × 4 ranks × 3 sites), one seed | 36 | 10.8 to 36 |
| Primary family: two extra seeds per target's best configuration | 6 | 1.8 to 6 |
| Primary family: permuted-target controls | 10 | 3 to 10 |
| Replication family: winning target (4 ranks × 3 sites) plus permuted controls | 22 | 6.6 to 22 |
| DAS subtotal | 74 | 22.2 to 74 |
| Behavioral screen and scale sweep |  | about 3 |
| Rationality profile, all screened models (inference only; index computation runs on CPU) |  | about 3 |
| Activation patching and attention knockout, both families |  | about 3 |
| Interventions, random-subspace controls, degradation checks, Cell 4 and cross-frame evaluations |  | about 6 |
| Circuit stage: attribution screen, verification, path patching, validation |  | 6 to 10 |
| Total |  | 43 to 99 |

**Budget discipline.** If the week-1 benchmark puts the total over 100 hours, reduce the grid equally for every target, or move the replication family's grid to ranks 1 and 2 only. Do not drop rivals or permuted controls.

**Tooling.** The core plan specifies Hugging Face models with pyvene (Wu et al. 2024) for patching, knockout, DAS and interventions; AutoCircuit is a candidate circuit evaluator. Current dense collection uses bf16/eager. The recorded expanded-stack review does not establish a validated replacement or certify large-model intervention support. Model-specific facts belong in configurations/adapters; architecture changes require acceptance, not merely a new model name.

**Economic scorers.** The November 19 amendment authorizes versioned, study-owned
implementations using the available Andrews template and mathematical sources.
Recovering an unavailable original repository/commit is not a prerequisite;
runtime scorers do not import `plans/andrews_scorers.py`. GARP/CCEI, SARSEU/E,
objective-EU feasibility, MPI, Dutch-book certificates and per-triple ordering
compatibility are implemented, with definitions and limitations in
[SCORERS.md](SCORERS.md). MPI units/cycle scope/aggregation are now recorded in scientific-spec.yaml;
design-specific synthetic power and complete real-data profile integration remain necessary.
Per-triple ranking compatibility does not solve DEF-17 prediction on unseen
lotteries. Shared scoring supports later comparisons but does not permit one
reward instrument to serve as its own independent mechanistic verification.

**Execution units (December 9 amendment).** Setup, collection, CPU analysis,
gate evidence and policy transitions remain distinct tasks. Routine HUMAN-1–5
transitions may advance automatically once their implementation validates all
prerequisites; the cohort Stage 0 freeze and per-model winner/site/test barriers
remain. Fixture-only preparation is authorized before execution gates. Current
legacy guards are not bypassed by this authority.

At most two fixed batch jobs are permitted. Independent CPU fitting, uploads and
GPU work may overlap under one model owner per device; dependent causal work
cannot begin before its inputs/freeze exist. No third submission, prolonged idle
GPU holding or unmeasured six-model speedup is assumed. Actual limits and
resubmission accounting remain operator inputs. Measure inference, intervention
gradients, SAE fitting, storage and CPU solvers separately; historical hour
conversions are not rental guarantees.

The dated milestone table below is historical; gates and measured resources
determine the new schedule.


| Milestone | Date |
| --- | --- |
| Stage 0 complete, preregistration frozen | November 29, 2026  |
| Stage 1 complete | December 7, 2026  |
| Stage 2a complete (primary model) | December 19, 2026  |
| Stages 2b and 3 complete; headline decided | January 4, 2027  |
| Full draft | January 4, 2027  |
| Submission | ICML 2027 is projected for January 22 (unconfirmed); otherwise the next ARR cycle or COLM 2027 |

These are the November 16 target dates, not evidence of completed stages or a
current deadline verification. Missed gates shift downstream dates. Venue choice
remains the human's; the portfolio calendar never overrides scientific readiness.

**Venue rule.** ICML 2027 if the result is H1 or H2 with cross-family replication; otherwise COLM 2027 or ACL Rolling Review (ARR), subject to deadlines and completion. The re-baselined schedule leaves 18 days between the headline and the projected ICML deadline.

## 11. Risks and calibrated expectations

The most likely single outcome is unresolved (0.40), and H1 or H2 together are about 0.10. The methodological contributions hold under every outcome.

| Risk | Mitigation |
| --- | --- |
| The model behaves like an EV maximizer | Stage 0 gate; if it fails, the study becomes scalar versus cues with EV as the scalar target |
| Curvature confounded with noise | Contextual-utility or random-parameter specification |
| Smooth models win log loss against a deterministic heuristic by construction | Probabilistic heuristic; hit rate reported alongside log loss |
| Option information routes around the final-token site | Attention knockout (Step 5) fixes the site type before DAS |
| ΔP saturation hides or fakes effects | Logit-gap metric; near-indifference recipients |
| Trained DAS fits spurious targets | Permuted-target DAS control |
| Dormant-pathway illusion | Reverse interchange and necessity tests |
| Hindupur et al.'s mechanism does not carry over to lottery prompts | Reproduce their comparison result in our format before Step 9a |
| No compact circuit | Entry gate; "distributed" is reported as a finding |
| Faithfulness depends on ablation choices | Ablation methodology frozen in Stage 0 and reported |
| Schedule slips | Cut Step 15, then Stage 2b depth, then Step 14; never relax a gate to meet a date |
| Stage 0 workload exceeds its 13-day window | Extend Stage 0 and shift dates rather than start activation work early |
| Later layers rebuild a patched value (self-repair) | Reverse interchange held across layers; the single-layer gap is reported |
| A curved value is read as cues | H2 outcome; rank alone never decides H4 or H5 |
| Rival targets judged on behavioral fit instead of alignment | Story-consistent scoring on the intersection of each target's items |
| Forking paths across positions, templates and families | One preregistered primary analysis |
| The value function is near-linear, so a curvature-only utility is indistinguishable from EV (Tarabeih 2026) | Utility family selected on pilot data, including probability weighting; Cell 4 |
| The located scalar is a frame-specific magnitude code | Cross-frame interchange (Step 9c) |
| Choices are not coherent enough for a fitted utility to be meaningful | Coherence precondition on the primary model (C2); mixture-of-orderings fit |
| A sure option B triggers a certainty effect | Risky B in half the problems; B type is a stratum (C0, C2) |
| Added tests multiply forking paths | Additions are secondary or exploratory by rule (Section 7); none enters the primary analysis |
| Finals and the holidays fall inside Stages 2a to 3 | The estimates below assume reduced capacity in those weeks; cut order in Section 6 |

**Subjective planning priors.** The five headline categories are exclusive and exhaustive and sum to 1.00. They are judgments, not measured rates.

| Headline | Prior |
| --- | --- |
| H1 or H2 | 0.10 |
| H4 or H5, with causal support | 0.15 |
| H3 | 0.10 |
| H6 | 0.25 |
| H0, unresolved or behavioral only | 0.40 |

H1 or H2 at 0.10 is about 0.50 (utility beats a fair heuristic in Stage 0) × 0.70 (a usable site is found) × 0.30 (all bottleneck gates pass).

| Separate event (not part of the headline distribution) | Estimate |
| --- | --- |
| Stage 0 utility gate passes, with a probabilistic heuristic | 0.50 |
| Stage 0 core (Steps 1 to 3) complete by November 29 without major redesign | 0.50 |
| Stages 0 to 2a on the primary model complete by December 19 | 0.25 |
| Stages 0 to 2a on the primary model complete by January 3 | 0.40 |
| Stage 2b entry gate passes, given a usable site | 0.40 |
| Stages 0 to 2a plus a validated circuit, primary model, by January 3 | 0.15 |
| Full package (variable tests, circuit, replication) by January 3 | 0.10 |
| An ICML submission under the venue rule (H1 or H2 with replication, by the projected January 22 deadline) | about 0.05 |

Circuit estimates are low because edge-level, position-specific resample ablation is the regime where faithfulness scores drop most (Miller, Chughtai, Saunders 2024).

The utility-gate estimate is unchanged at 0.50: the weighting family adds a second way to pass, and the meta-analysis lowers the odds of the curvature route. Re-estimate after the week-1 DAS benchmark and the Stage 0 pilot.

## 12. Workstreams

The work divides into five workstreams.

| Workstream | Contents |
| --- | --- |
| Stimuli and behavioral fitting | Generators, confound checks, EU, CPT and probabilistic heuristic fits, scale sweep, parameter uncertainty, utility-family selection, rationality profile (GARP, CCEI, MPI, E, L(p), independence, transitivity, regularity) |
| Pipeline | Caching, patching, knockout, DAS and interventions in one pyvene pipeline, base-model compatible |
| Controls and statistics | Permuted-target DAS, random subspaces, bottleneck-test analysis, Cell 4 and cross-frame analysis, degradation checks, cluster bootstrap, logit-scale power, preregistration |
| Circuits | Attribution screen, path patching, faithfulness, completeness, minimality and required complementary SAE investigation under §6.1; circuit entry remains conditional |
| Writing and figures | Figure 1 (bottleneck test), related work, circuit figure |

## 13. What this study hands to the follow-up

Y1 is the locate step. The verify step (Y3) asks whether axiom-based training strengthens the variable found here or routes around it, and whether that variable's causal strength predicts transfer to held-out axioms. Y1 is designed so that step needs no new code.

| Handed over | Used for |
| --- | --- |
| Frozen stimuli, splits and prompt templates | Scoring every later checkpoint on identical items |
| Site type, layer, selected rank and subspace on the base model | The reference against which a trained checkpoint's subspace is re-located and compared |
| The bottleneck-test battery as a configuration | Measuring causal strength per checkpoint |
| The circuit, if Stage 2b validates one | Tracking components across training |
| The rationality-profile code and the base-model scores | A shared ruler: the same indices serve as training rewards and as transfer measures downstream |

One rule carries over. An instrument that enters a training reward is never the instrument used to verify that training: if a later study rewards interchange consistency, its audit uses ablation, held-out layers or a probe fit after training. The design of the follow-up is out of scope here and is decided after these results.

The amended handoff also preserves model/tokenizer/hook identities, exact
prompt/candidate/transcript/score joins, requested-versus-recorded component
coverage, source residuals, fit provenance and partial/completed status. Where the
conditional SAE/path branch executes, include dictionary/training manifests,
fidelity and live feature/path results; otherwise record its actual terminal
status. Checksums establish integrity, not scientific acceptance. Y1 supplies
Chapter 3's locate result and measurement artifacts; it does not implement Y2
axiom training, Y3 context/SFT/post-training experiments or the curricula's other
portfolio projects.

## 14. Historical implementation and evidence status (November 24, 2026)

For current readiness use [STATUS](../plans/STATUS.md), [v2.5-plan](../plans/v2.5-plan.md)
and [SCIENTIFIC_SPEC](SCIENTIFIC_SPEC.md). The dated inventory below predates the
recorded settings and automatic checkpoint authority; its unresolved-choice and
signed-HUMAN wording is historical, not an additional current approval requirement.

This dated inventory distinguishes missing software from unresolved scientific
configuration, observations and approvals. The executable task/acceptance register
is [v2-plan.md](../plans/archive/v2-plan.md); operator commands remain in top-level plans/.
The original v1.4 starting-point table and older cross-chat notes are historical:
full study construction, study-owned scorers and joint collection now exist.

| Proposal work | Implemented foundation | Still required |
| --- | --- | --- |
| Steps 1–2, behavior | Resolved full construction, pinned six-model metadata, independent/joint collectors, utility/rival fit routines | H100 apparatus acceptance and complete observations; fit likelihood/noise/optimizer/bounds/starts/calibration specifications, integration and real comparison evidence; DEF-17 unseen-item rule |
| Step 2b, profiles | Economic scorer and profile entrypoints, synthetic fixture tests | MPI study definition, actual rounded-design synthetic-agent/random-chooser power evidence, complete model profiles and coherence evidence; joint profile semantics/implementation |
| Steps 1b–3, construction/freeze | Pair/split, confound, power, timing and freeze machinery | Fit-derived model-specific pairs/splits, unresolved pair-level Cell-2 filter setting, C3/C7 evidence, timing/budget decision, model/family selection and signed HUMAN-2 |
| Steps 4–6, localization | Dense recording/adapters and archive infrastructure | Production patching sweeps, knockout/routing, probes and baselines, cache acceptance, site-selection reports and HUMAN-3 |
| Steps 7–10, primary causal evidence | Shared statistics and intervention building blocks | Production rival-target DAS and controls, winner freeze, HUMAN-4-bound one-time confirmation/recovery, bottleneck/cell/cue/cross-frame/necessity/degradation pipelines and full reporting |
| Steps 11–13, conditional circuits | Separate live path apparatus and paired-search helper, tested on fixtures | Component discovery, actual-checkpoint path acceptance, circuit validation/controls, required complementary SAE assets or fitting/fidelity/live interventions, C6/HUMAN-5 |
| Steps 14–15, replication/transfer | Reusable model configurations and behavioral readout infrastructure | Within-family rerun orchestration and reports, conditional choice–CE agreement and transfer driver; no cross-model activation transfer |
| Expanded delivery | Adaptive controller, dense component infrastructure, portable bundles and launch scripts | Adaptive uncertainty/robustness acceptance; missing profile/train-validation joint policies; expanded/MoE models and sharding; target-specific recording/recovery and integrated release acceptance |

Full Step 1a design and the pilot joint policy are resolved in
[STUDY_DESIGN.md](../plans/STUDY_DESIGN.md); their construction acceptance is not
fit-dependent pair acceptance or instrument power. The model-specific split files
are expected downstream outputs, not numbers to invent to unblock collection.
No completed scientific gate reports or preregistration freeze were present at
this audit. Existing local software evidence records 164 tests, no failures/errors
and two optional MPS skips; it does not establish cloud acceptance. The pilot
input check passes, while the aggregate readiness report is `NOT_FULL_SUITE_READY`.

The next eligible work is target bootstrap/preflight and behavioral collection,
alongside CPU scorer/fit integration. Localization requires completed behavioral
evidence and freeze, not merely collected logits. The largest missing scientific
implementation is the production Steps 4–10 analysis pipeline. Completing v1.4's
experimentation package is a separate milestone from completing that pipeline,
the expanded SAE/path/model work, or publishing the resulting paper.

## Appendix A: Glossary

| Term | Meaning |
| --- | --- |
| **H1, H2** | The model compresses each option to one value (a latent utility) and compares values; H1 stores it along a line, H2 on a curve |
| **H4, H5** | Choice runs on attribute cues compared across options: one cue such as max payoff (H4), or several in a fixed order such as the priority heuristic (H5) |
| **H3** | The model compresses each option to its expected value |
| **EV** | Expected value: probability-weighted average payoff |
| **EU / CRRA** | Expected utility, with constant relative risk aversion as the curvature family, u(x) = x^α |
| **CPT** | Cumulative prospect theory: curved utility, loss aversion and probability weighting |
| **Fitted utility** | Utility estimated from the model's choices; a target with parameter uncertainty, not known internal ground truth |
| **Probabilistic heuristic** | The priority heuristic with choice noise that depends on the cue difference at its stopping stage (after Rieskamp 2008) |
| **Conditional logit** | Choice model where P(choose A) is a softmax of option values |
| **GARP / CCEI / MPI** | Revealed-preference consistency, its efficiency index, and the money-pump loss from inconsistent choices |
| **FOSD** | First-order stochastic dominance: never choose an option worse in every state |
| **Choi budgets** | Allocate money between two state-contingent securities on a budget line (Choi et al. 2007) |
| **Certainty equivalent (CE)** | The sure amount the model judges equal to a lottery |
| **Dissociation set** | Stimuli where utility, EV and cues predict different choices |
| **Iso-utility pair** | Two options with equal fitted utility but different payoffs |
| **Same-format donor** | A donor option with the recipient's outcome count, probability format, template and token length |
| **Residual stream** | The running vector each transformer layer reads from and writes to |
| **Subspace (rank k)** | A k-dimensional slice of the residual stream at one layer and position |
| **Interchange intervention** | Within one model, copy a subspace's activations from a donor prompt into a recipient prompt at the same layer and position |
| **Full-site swap** | Interchange of the entire residual vector at the site; the ceiling for rank-1 sufficiency |
| **Input swap** | Running the actual donor menu end to end; the natural counterfactual each subspace effect is compared against |
| **Reverse interchange** | Run the donor prompt, but patch in the recipient's value subspace; tests whether the value is a bottleneck |
| **Bottleneck** | A subspace through which all of an option's causal contribution to choice passes at that site |
| **Content audit** | Decoding cues from the projected subspace, conditional on fitted utility |
| **Interchange accuracy (IA)** | How often an interchange produces the output the target hypothesis predicts |
| **DAS** | Distributed alignment search: learns a rotation whose rank-k slice, when interchanged, matches a hypothesized variable |
| **Permuted-target DAS** | DAS trained with the target variable shuffled across problems; the null distribution for interchange accuracy |
| **Random-subspace control** | The same intervention on untrained random subspaces of equal rank; secondary control |
| **Curvature profile** | Held-out probe R² for utility as a function of the CRRA α used to compute it |
| **Parsed-number baseline** | Regression on the lottery's parsed numbers (p, payoffs, their logs and products); what is trivially available |
| **Choice logit gap** | logit(A) minus logit(B) at the answer position; the effect metric |
| **Normalized patching effect** | Fraction of the logit-gap difference restored by patching one site, 0 to 1 |
| **Attention knockout** | Blocking specific attention edges at chosen layers to see which routes carry information |
| **Attribution patching** | A gradient approximation of activation patching that scores every component in one forward and one backward pass |
| **Path patching** | Patching one component's effect only through a chosen downstream component, to test an edge |
| **Circuit** | A set of components (heads, MLPs) plus the edges carrying information between them, for a stated task and ablation |
| **Faithfulness** | Share of the full model's logit gap the circuit recovers when everything outside it is ablated |
| **Completeness** | Share of the effect lost when the circuit is ablated inside the full model |
| **Minimality** | Every circuit component is needed: removing any one lowers faithfulness |
| **Resample ablation** | Replacing activations with those from other prompts, to test necessity |
| **Valid-label mass** | Probability on valid answer tokens; GO at 0.95 or higher |
| **Teacher-forced scoring** | Scoring each candidate answer's log-probability instead of generating text |
| **Decodable but inert** | A signal a probe can read that does not affect choice when manipulated |
| **Preregistration** | A frozen, dated record of stimuli, splits, contrasts and thresholds, written before confirmatory analysis |
| **IIA (economics)** | Independence of irrelevant alternatives; only used in its economics sense in this document |
| **Full-site floor** | The requirement that swapping the whole residual vector at a site recovers at least 0.7 of the input-swap effect before any rank result is read |
| **Self-repair** | Later components compensating for a patched or ablated one (McGrath et al. 2023; Rushing, Nanda 2024) |
| **Layer-span reverse interchange** | Reverse interchange with the patch held at every layer from the site to the answer, so later layers cannot rebuild the donor's value |
| **Story-consistent items** | Items where a target's own choice model already predicts the unpatched choice; the only items on which that target's interchange accuracy is scored |
| **Curved scalar** | A single value stored on a curved low-dimensional manifold: needs rank above 1 but carries no cue content beyond utility |
| **Primary analysis** | First-listed option, canonical template and frame, primary model; every gate is judged here first |
| **Dominance pair** | Two options where one is at least as good in every state and better in one; the only items where an FOSD violation is possible |
| **Preference reversal** | Choosing the high-probability bet while pricing the high-payoff bet higher (Lichtenstein, Slovic 1971) |
| **Utility family** | The functional form of fitted utility, selected on pilot data: CRRA curvature only, or curvature plus probability weighting |
| **Probability weighting** | Treating stated probabilities nonlinearly, typically overweighting small ones (inverse-S); parameter γ, with γ = 1 meaning no distortion |
| **Long-shot cell (Cell 4)** | An EV-matched contrast between a moderate-probability option and a low-probability, high-payoff option; curvature and probability weighting predict opposite signs |
| **Cross-frame interchange** | An interchange whose donor and recipient state the same kind of option in different units or probability formats |
| **Frame-bound scalar** | A scalar that passes the bottleneck gates in the canonical frame but does not transplant across frames |
| **Rationality profile** | Stage 0 behavioral indices of coherence, computed per model: CCEI with exact GARP, MPI, E, L(p), independence, transitivity, dominance, regularity |
| **Exact GARP check** | A direct test for revealed-preference cycles, run beside the CCEI because the CCEI can equal 1 when budgets tie |
| **E (SEU index)** | The largest e at which choices among state-contingent claims satisfy a relaxed Strong Axiom of Revealed Subjective Expected Utility; E = 1 exactly when one belief and one concave utility jointly rationalize the choices (Echenique, Saito 2015; Andrews 2026) |
| **Objective-EU check** | A finite-data test of expected utility when probabilities are stated, not inferred (Polisson, Quah, Renou 2020; Kubler, Selden, Wei 2014) |
| **L(p) (Dutch-book profit)** | The largest sure profit per unit of stake an adversary can extract from a set of stated probabilities; 0 exactly when they are coherent (de Finetti 1937; Andrews 2026) |
| **Common-ratio, common-consequence items** | Paired menus that expected utility must rank the same way; they test the independence axiom |
| **Regularity** | Adding an option to a menu never raises the choice probability of an existing option; decoy effects violate it |
| **Coherence precondition** | The primary model's CCEI must be at least 0.95 and above the random-chooser 95th percentile before fitted utility is used as a DAS target (C2) |
| **Fixed role** | One role description held constant across a dataset, because coherence is required of a single decision-maker (Andrews 2026) |

## Appendix B: Methods primer

| Method | What it measures | What it cannot show |
| --- | --- | --- |
| Linear probe | Whether a label is linearly decodable at one site; with a control, its selectivity | That the model uses the information |
| Curvature-profile probe | Whether decodability peaks at the model's own fitted risk attitude rather than any monotone transform | Causal use |
| Activation patching | Which (layer, position) sites matter for a contrast | What variable the site encodes; results depend on contrast and metric (Zhang, Nanda 2024) |
| Attention knockout | Which token-to-token routes carry information to the answer (Geva et al. 2023) | What variable flows along a route |
| DAS / interchange intervention | Whether a rank-k subspace is a sufficient causal handle for a hypothesized variable | That the model routes through it naturally; linear maps only (Sutter et al. 2025) |
| Permuted-target DAS | How much interchange accuracy DAS achieves on a meaningless target at the same rank and site (Arora et al. 2024) | Anything about the real variable on its own |
| Reverse interchange | Whether a subspace is the only route by which the option reaches choice at that site | How the value is computed |
| Content audit | What else the swapped subspace carries | Causal relevance of that content |
| Rank-k resample ablation | Necessity of the subspace | Sufficiency |
| Steering | Controllability of output by adding a direction | Necessity; large strengths can work by degrading the model |
| Attribution patching | A cheap ranking of every head and MLP by estimated effect (Syed et al. 2023; Kramár et al. 2024) | Accurate effects where the model is nonlinear; candidates must be verified |
| Path patching | Whether an edge between two components carries the effect (Wang et al. 2023) | What variable the edge carries |
| Circuit validation | Faithfulness, completeness and minimality of a component set | Uniqueness: other ablations can favor other circuits (Miller et al. 2024) |
| Sparse autoencoder features | Interpretable directions that respond to value or cues (Marks et al. 2024) | Causal use without intervention; reconstruction error hides part of the computation |
| Model stitching, crosscoders (out of scope) | Whether two models' representations are translatable or share features | Mechanism inside either model |
| Full-site swap against input swap | Whether the site carries most of the option's causal effect at all | Which variable the site carries |
| Layer-span reverse interchange | Whether a value is the route to choice once later layers at that token cannot rebuild it | Compensation routed through other token positions |
| Rank-1 identity check | Whether a one-dimensional subspace tracks utility better than EV or any single cue | Causal use on its own; it reads unpatched activations |
| Cross-frame interchange | Whether the swapped variable is unit-free | Why a failure occurs: a frame-specific value code and a magnitude code both fail |
| Rationality indices (CCEI, E, L(p)) | Whether elicited choices or reports can be rationalized by some utility, some belief, or both | Anything about the computation, or about menus that were not elicited |

## Appendix C: Preregistration details

All thresholds are provisional until the Stage 0 pilot and are frozen before confirmatory activations are cached. No rule changes in response to test effects. All effects are on the choice logit gap.

### C0. Primary analysis

The primary analysis is the first-listed option, the canonical template and the canonical frame, on the primary model, pooled over option-B types with B type as a stratum. If Stage 0 finds a certainty effect (C2), the primary analysis uses risky-B items only. Every gate below is judged there first. Other listing positions, templates, frames and the replication family are secondary: reported in full, able to qualify a primary result, never able to rescue a failed one. With roughly 48 gate-by-condition checks, a 5% error rate would otherwise yield two or three chance passes (Simmons, Nelson, Simonsohn 2011).

Cell 4, the cross-frame interchange and the item-level bridges are secondary. Decoy menus, the adversarial dominance search and the neuron-level locator are exploratory.

### C1. Rival targets, seeds, controls and winner rule

**Search.** DAS for H1 (fitted utility under the selected family), H3 (EV) and H4 (max-payoff) targets at ranks 1, 2, 4 and 8, at the top 3 sites from Steps 4 and 5. All targets use the same roughly 5,000 training pairs and matched optimizer budgets, and each target's choice mapping is frozen from behavioral training data. One common seed covers the grid (36 fits). Each target's best configuration on validation gets two more seeds (6 fits).

**Permuted-target control (primary).** Ten DAS fits at the winning configuration, with the target variable shuffled across problems within the training split. The winner's validation interchange accuracy (IA) must exceed the 95th percentile of the permuted fits, and the held-out confirmation repeats this once. Fifty untrained random subspaces per rank are reported as a secondary control.

**Finalist rule.** Average baseline-adjusted validation IA across three seeds. Select a target only if its paired 95% CI advantage over each competitor excludes zero; otherwise report a tie, which is unresolved. No test data choose a seed, rank or site.

**IA scoring.** Score each frozen target's predicted logit-gap change only on story-consistent items: base inputs where that target's own choice model already predicts the model's unpatched choice. This follows common practice in causal-abstraction evaluation (Geiger et al. 2024; Wu et al. 2023) and stops a target from losing for behavioral misfit rather than misalignment. Compare targets on the intersection of their story-consistent sets, and report each set's size. A target consistent on fewer than 60% of validation items is reported but cannot win. Report raw and no-patch-normalized IA and logit prediction error. The priority heuristic is evaluated as a full-menu cue model, not a scalar DAS target.

### C2. Behavioral screen, localization, routing and probes

**Behavior.** Valid-label mass at least 0.95. For utility-specific claims, EU or CPT must beat EV and the probabilistic heuristic on held-out log loss (paired 95% CI excluding zero) and fall no more than 2 points below the best heuristic on hit rate. Utility and EV must disagree on at least 20% of dissociation items. Loss aversion is fit only on the mixed-gamble items.

**Utility family.** Fit CRRA expected utility and a rank-dependent form (CRRA curvature plus one-parameter probability weighting) to the pilot problems. Select the weighting family only if its held-out log loss beats CRRA's with a paired 95% CI excluding zero; otherwise select CRRA. The selected family defines fitted utility for every target, cell and probe downstream and is frozen at Step 3. If the selected family's 95% CIs include both α = 1 and γ = 1, the utility gate has failed and the EV branch applies.

**Mixture of orderings.** If a mixture of two or three consistent orderings beats the selected single-utility model on held-out log loss (paired 95% CI excluding zero), value claims are scoped to items where the dominant ordering predicts the choice, and the mixture result is reported.

**Certainty effect.** On matched pairs where option B changes from a sure amount to a 95% lottery with the same fitted utility, a shift in the choice logit gap with a 95% CI excluding zero counts as a certainty effect. If one is present, the primary analysis uses risky-B items only.

**Rationality profile.** Computed per screened model, within one fixed role, on the rendered prices, with the tie rate logged. Each index is reported beside the same index for 10,000 uniform-random choosers on the same design (Bronars 1987). Because the model is a stochastic policy, each index is computed on the modal response and on 200 datasets sampled from the scored response distributions; report the median and the 5th to 95th percentile range. Counts and thresholds below are provisional until the pilot.

| Index | Design | Power check before use |
| --- | --- | --- |
| CCEI, exact GARP, MPI | 100 two-state budgets, continuous prices, one budget per prompt | At least 95% of random choosers fail GARP |
| E, with the objective-EU check | 3 states, 40 budgets per dataset, state prices on [0.3, 3.0], 20 datasets; one form states the probabilities and one omits them | Expected-utility agents score E = 1 on every seed; maxmin and state-dependent agents score E at most 0.97 on at least 80% of seeds; random choosers score below 0.3 |
| L(p) | 50 batches of about 20 related events over a known partition | A coherent reporter scores 0; an independent-noise reporter scores above 0 |
| Independence | 120 common-ratio and common-consequence quadruples | Not applicable |
| Transitivity | 100 triples; weak stochastic transitivity against a mixture of transitive orderings (Song, Jennings, Davis-Stober 2025) | Not applicable |
| Regularity | 100 decoy triples, decoy before and after the target | Not applicable |

**Coherence precondition.** The primary model's CCEI must be at least 0.95 and above the random-chooser 95th percentile. If no screened model passes, take the most coherent one, label fitted utility a descriptive fit, and make no claim that the located variable is a utility in the revealed-preference sense. Every other profile index is descriptive and gates nothing.

**Localization.** Normalized patching effect at least 0.5 at a candidate site. If none passes, try preregistered larger contrasts and the answer position before reporting behavioral-only results.

**Routing.** For a single-token site, knocking out answer-to-number-token edges above the candidate layer must cost at most 20% of the logit gap. Otherwise the site becomes the option span (patched jointly) or per-option answer slots, fixed before DAS.

**Probes.** Ridge probes with nested cross-validation; report n and the number of independent problem clusters. Held-out R² at least 0.5 for fitted utility. The curvature profile is computed on the held-out dissociation set only, because on generic gain lotteries utilities under different α order lotteries almost identically. There, the R²-maximizing α lies inside the fitted α's 95% bootstrap CI, and peak R² exceeds the α = 1 (EV) R² by at least 0.05. If the bootstrap CI of the argmax α is wider than the behavioral CI for α, the profile is reported as uninformative, not as a pass. If the selected family includes probability weighting, the same rule applies to a weighting profile over γ on the held-out long-shot items: the R²-maximizing γ lies inside the fitted γ's 95% bootstrap CI, and peak R² exceeds the γ = 1 R² by at least 0.05. Partial R² at least 0.1 beyond the parsed-number baseline and the layer-1 probe, on the held-out dissociation set only.

**Number-geometry control.** Magnitudes are encoded with log-compressive geometry in models of this size (Cacioli 2026), which can mimic concave utility without any valuation. At the payoff tokens, fit the curvature of the payoff representation by representational similarity against a power family of dissimilarities. Utility-specific curvature requires the fitted behavioral α to differ from this number-encoding curvature, with the 95% bootstrap CI of the difference excluding zero. If they match, apparent curvature is attributed to number encoding and no H1 or H2 curvature claim is made.

### C3. Uncertainty-aware Cell 2 filter

Bootstrap the pilot problems and refit the full choice model jointly: curvature, probability weighting where used, noise scale and position term. Propagate each draw to the predicted donor-to-recipient logit change. The 95th percentile of the absolute predicted aggregate Cell 2 shift must be at most 0.10 logits, inside the ±0.25 equivalence bound. Inspect tails and block cancellation of large opposite pair-level shifts. If the budget fails, collect more pilot data or redesign pairs; never widen the bound after seeing test effects.

### C4. Bottleneck gates (primary evidence)

| Part | H1, H2 or H3 passes | Indicates cues or no bottleneck | Between |
| --- | --- | --- | --- |
| Full-site floor (checked first) | Whole-vector swap at the site recovers at least 0.7 of the input-swap effect | Below 0.5: site bypassed; widen it per C2 and rerun before any rank result is read | Unresolved; no rank result is read |
| Rank-1 sufficiency | Held-out rank-1 IA at least 0.8 of full-site IA; rank-8 minus rank-1 IA at most 0.05 | Rank-4 minus rank-1 IA above 0.10, with cue content in the audit | Rank above 1 with no cue content: curved scalar |
| Reverse interchange, layer span (pairs with input-swap change of 1.0 logit or more) | Mean recovery at least 0.70, 95% CI above 0.50 | Recovery 0.40 or less | Mixed if the CI lies inside (0.40, 0.70); otherwise unresolved |
| Content audit at the selected rank above 1 (held-out dissociation set) | Each cue's partial R² given utility at most 0.10, upper 95% CI at most 0.15 | Any cue at least 0.25 | Unresolved |
| Rank-1 identity check (selected rank 1) | Held-out Spearman with fitted utility exceeds that with EV and with each single cue (paired CIs excluding zero), and stays at least 0.6 within strata of fixed maximum payoff | A single cue or EV wins | Unresolved |
| Input-swap reference | Cells 1 and 3 subspace effect at least 0.6 of input swap | Below 0.3 | Mixed |

Every passing part must also beat the permuted-target 95th percentile. The single-layer reverse interchange is also run at the site layer. The difference between layer-span and single-layer recovery is reported as self-repair (McGrath et al. 2023; Rushing, Nanda 2024), never used as a gate.

### C5. Three-cell check, cue tests, necessity, bridge and transfer

**Three-cell check.** Cell 1: change at least 0.6 logits, above the permuted-target 95th percentile, with an observed-on-input-swap slope whose CI contains 1 and excludes 0. Cell 2: the entire 90% cluster-bootstrap CI inside (−0.25, +0.25). Cell 3: utility-directed change at least 0.4 logits, 95% CI excluding 0. EV and max-payoff winners are judged against their own frozen predictions.

**Cell 4 (long-shot).** The change must be at least 0.4 logits in the direction the selected utility family predicts, with a 95% CI excluding 0 and above the permuted-target 95th percentile. A shift of at least 0.4 logits in the opposite direction (CI excluding 0) contradicts the selected family: a value headline stands if the bottleneck gates pass, but no curvature or weighting claim is made. Because max payoff shares the weighting sign in this cell, a Cell 4 pass counts toward a weighting claim only if the content audit and Step 9a show that max payoff does not carry the effect.

**Priority heuristic.** Use the published thresholds for nonnegative two-outcome gambles: one tenth of the largest gain, and 0.1 for probabilities. A sure option's minimum gain is its amount, with probability 1. Applicability exclusions are prespecified. Only sensitivity, lapse and position parameters are fit, on training data.

**Step 9a.** First reproduce Hindupur et al.'s comparison result in our prompt format. Then patch the max-payoff representation on max-changing contrasts with other cues held fixed. Cell 1 has matched maxima and is not a max-payoff positive control.

**Step 9b.** Patch the heuristic's operative cue (minimum gain, its probability or maximum gain) on diagnostic menus, recording the stopping stage; cue-switching cases are analyzed separately. For H1 specificity, cue-only patches reproduce at most 50% of the value-subspace effect on the same contrast. Each patch must change its intended cue without degrading the model.

**Step 9c, cross-frame interchange.** First confirm behaviorally that the model's choices agree across the two frames on at least 90% of test problems; if not, the frame effect is reported as a behavioral finding and the cross-frame result is not interpreted. Sites are aligned by role, not by absolute position. On Cell 1 and Cell 3 pairs with the donor re-rendered in cents (or with fractions), cross-frame recovery of the input-swap effect must be at least 0.8 of within-frame recovery, with a 95% CI above 0.6, for the scalar to count as unit-free. Recovery of 0.4 or less of the within-frame figure indicates a frame-bound code. Between the two is unresolved.

**Step 9d, decoy menus (exploratory).** Regularity is violated if adding the decoy raises the target's choice probability, with a 95% CI excluding zero, read from the label logits. With the decoy listed after the target, the target's site cannot see it, so any choice effect arises downstream of that site by construction. With the decoy listed before the target, compare the target's decoded value with and without the decoy; a shift there places the effect in valuation. No gate depends on these.

**Necessity.** Explained variation is the held-out reduction in squared error of the logit gap relative to a frozen position-only baseline. Ablating the winning subspace must remove at least 30% of it, against at most 10% for matched random subspaces. Valid-label mass stays at least 0.95, unrelated-text perplexity within 10%, ARC-Easy within 2 points. Intervention strength is frozen on validation.

**Bridge.** On the 100 dominance pairs, compare FOSD violation rates where decoded value and choice disagree against where they agree; report the odds ratio with a 95% CI. If the model violates dominance on fewer than 5 pairs, run an adversarial search: score up to 5,000 generated dominance pairs behaviorally, keep the 100 with the largest violation margin, and re-test them on fresh paraphrases before use, so that selection does not manufacture violations. Searched items are exploratory. The same odds-ratio comparison is run on independence violations and on intransitive triples from the profile. All bridges are correlational.

**Transfer.** Gate first: the model's certainty equivalents must order lotteries as its choices do on at least 80% of choice pairs, including the 60 preference-reversal pairs. Below that, report the reversal rate as a behavioral finding (Lichtenstein, Slovic 1971; Grether, Plott 1979; Tversky, Slovic, Kahneman 1990) and do not interpret readout transfer. Above it, freeze the readout. The decoded value at the option token must have Spearman correlation at least 0.6 with the model's expected certainty equivalent (the mean of its teacher-forced distribution), and beat an EV readout with a paired CI excluding zero. Failure is a format-specific result, not evidence that value is absent.

### C6. Circuit gates (Stage 2b)

**Entry.** Stage 2a is complete, and knockout plus attribution attribute at least 70% of the choice effect to at most 10 attention heads plus identifiable MLP layers.

**Screening.** Verify the top 50 attribution-patching candidates with real activation patching. If the Spearman correlation between the two rankings is below 0.7, rank by real patching only.

**Ablation methodology.** Resample ablation from same-split prompts, at edge level, position-specific, frozen in Stage 0. Node-level and mean-ablation scores are reported as sensitivity checks.

| Criterion | Gate |
| --- | --- |
| Faithfulness | At least 0.8 of the logit gap recovered |
| Completeness | At least 0.7 of the effect lost when the circuit is ablated |
| Minimality | Removing any single component lowers faithfulness by at least 0.02 |
| Random control | 95th percentile of faithfulness over 100 equal-size random component sets at most 0.2 |

All circuit scores carry problem-cluster bootstrap CIs. Under the November 19 scope amendment (§6.1), the complementary SAE investigation is required within the entered circuit branch: feature associations are descriptive, and causal claims require validated live feature interventions and the existing controls. This amendment changes neither the circuit entry/validation thresholds above nor primary C8 headline precedence.

### C7. Equivalence, clustering and power

Two one-sided tests at α = 0.05 each: the entire 90% cluster-bootstrap interval for Cell 2 lies inside ±0.25 logits. Ordinary causal intervals are 95%. Variants and connected donor and recipient problems share a resampling cluster.

About 200 pairs per cell are not 200 observations. They share roughly 120 held-out problems, and donor reuse adds dependence. With an assumed cluster-level SD of 1.0 logit and 120 clusters, the 90% half-width is 1.645 × 1.0 / √120 ≈ 0.150. The estimated center must then be below about 0.10 logits to pass. The 95% half-width is about 0.179.

The SD of 1.0 is an assumption; the pilot measures it. Stage 0 simulates clustered TOST power at true shifts of 0, 0.05 and 0.10 logits, including parameter uncertainty, unequal clusters and donor reuse. The target is at least 80% power; if unmet, add independent test problems or redesign before preregistration. No power result has been measured yet.

### C8. Ratio bands and decision precedence

Let δ₁ and δ₂ be the mean Cell 1 and Cell 2 logit changes. The ratio R = |δ₂| / |δ₁| is classified only if |δ₁| is at least 0.2 logits with a 95% CI excluding zero. Bands: value-like R at most 1/3; mixed between 1/3 and 2/3; cue-like R at least 2/3. The whole joint-bootstrap CI must fall within one band. The ratio is secondary to the bottleneck gates.

| Order | Rule |
| --- | --- |
| 1 | Failed measurement, power or degradation gate: unresolved |
| 2 | Full-site floor fails at every site type: behavioral only for mechanism; no rank claim |
| 3 | Interventions do not beat permuted-target DAS: decodable but causal use not shown |
| 4 | Tied winner or failed held-out confirmation: unresolved |
| 5 | Bottleneck gates (C4) on the primary analysis decide among H1 or H3 at rank 1, H2 (curved scalar), H6 (value without bottleneck), and H4 or H5 |
| 6 | Three-cell check and ratio confirm, or downgrade a bottleneck pass to mixed on mismatch. A cross-frame failure relabels a pass as frame-bound. A Cell 4 contradiction removes the curvature or weighting claim |
| 7 | Secondary analyses qualify the headline; they never overturn a failed primary result |
| 8 | Circuit stage adds a secondary finding; it never changes the headline category |

## Appendix D: Example prompts

Every test uses one of two prompt families. Choice prompts drive all mechanistic work and return exactly one label token; valuation prompts are behavioral and are scored over a fixed answer grid. Nothing is generated freely, and no chain of thought is used.

| Test | Steps | Example | Output restriction | Readout |
| --- | --- | --- | --- | --- |
| Behavioral screen and scale sweep | 2 | D1, D2 | 1 token from {A, B} or {1, 2} | Softmax over the two labels; valid-label mass at least 0.95 |
| Loss aversion | 2 | D3 | 1 token | Same; behavioral only |
| Base-model compatibility | 2 | D4 | 1 token after few-shot examples | Same |
| Localization and probes | 4, 6 | D5 | 1 token | Logit gap; activations cached at option-final token, option span and answer position |
| Attention knockout | 5 | D6 | 1 token | Change in logit gap when edges are blocked |
| Rival-target DAS | 7 | D7 | 1 token | Interchange accuracy against each target's counterfactual label |
| Bottleneck test | 8 | D8 | 1 token | Full-site, rank-1 and reverse-interchange recovery of the logit gap |
| Three-cell check and Cell 4 | 9 | D9 | 1 token | Change in logit gap per cell |
| Max-payoff cue test | 9a | D10 | 1 token | Logit gap |
| Heuristic-diagnostic menus | 9b | D11 | 1 token | Logit gap under operative-cue patches |
| Cross-frame interchange | 9c | D16 | 1 token | Recovery relative to the within-frame swap |
| Dominance bridge | 10 | D12 | 1 token | FOSD violation rate |
| Degradation checks | 10 | D13 | Perplexity; 1 letter token for ARC-Easy | Within the C5 thresholds |
| Circuit stage | 11 to 13 | D8 pairs | 1 token | Logit gap recovered by the circuit |
| Certainty equivalent and preference reversal | 15 | D14 | Teacher-forced scoring over $0 to $100 in $5 steps | Distribution over 21 amounts; its mean is the certainty equivalent |
| Budget menus | 2b | D15 | Teacher-forced scoring over 0, 5, ..., 100 | Distribution over 21 allocations; GARP, CCEI, MPI |
| SEU budgets | 2b | D17 | Teacher-forced scoring over a 66-point allocation grid | E; objective-EU check |
| Probability reports | 2b | D18 | Teacher-forced scoring over 0, 5, ..., 100 | Dutch-book profit L(p) |
| Independence items | 2b | D19 | 1 token | Share of quadruples ranked consistently |
| Decoy menus | 2b, 9d | D20 | 1 token from {A, B, C} | Change in the target's choice probability |

**Formatting rules for all choice prompts.** Instruct models receive the prompt inside their chat template, with the assistant turn ending immediately before the label, so the next token is the answer. Each label is a single token in every tokenizer used, with one fixed leading-space convention per model. Donor and recipient prompts share the template, so token positions align, and donor and recipient option A differ by at most one token.

### D1. Canonical binary choice

```
Choose one of two gambles. Each is played once.
Option A: 50% chance of $100, otherwise $0.
Option B: 100% chance of $40.
Answer with only the letter A or B.
Answer:
```

### D2. Frame variants

Each problem appears in all four frames and both option orders; only the changed line is shown.

```
Units:     Option A: 50% chance of 10000 cents, otherwise 0 cents.
Fraction:  Option A: 1/2 chance of $100, otherwise $0.
Labels:    Option 1: ...  Option 2: ...  Answer with only 1 or 2.
Order:     the same two options, listed in reverse
```

### D3. Mixed gamble (loss aversion)

```
Option A: 50% chance to win $100, otherwise lose $60.
Option B: 100% chance of $0.
Answer with only the letter A or B.
Answer:
```

### D4. Base-model few-shot

Example answers are balanced between A and B and use dominance cases, so they teach the format rather than a preference.

```
Option A: 50% chance of $80, otherwise $10. Option B: 50% chance of $60, otherwise $10.
Answer: A
Option A: 100% chance of $5. Option B: 100% chance of $30.
Answer: B
Option A: 50% chance of $100, otherwise $0. Option B: 100% chance of $40.
Answer:
```

### D5. Localization pair

Recipient and donor differ only in option A; activation patching copies one (layer, position) from donor to recipient.

```
Recipient  Option A: 50% chance of $100, otherwise $0.    Option B: 100% chance of $40.
Donor      Option A: 80% chance of $100, otherwise $0.    Option B: 100% chance of $40.
```

### D6. Attention knockout positions

Knockout blocks attention from the answer position to a chosen token span, at layers above the candidate site.

```
Option A: 50% chance of [$100]num, otherwise [$0]num[.]final
Option B: 100% chance of $40.
Answer with only the letter A or B.
Answer:[ ]answer

Edges blocked: answer -> num (route through number tokens)
Compared with: answer -> final (route through the option's last token)
```

### D7. Rival-target DAS pair

One pair, three counterfactual labels. Each target predicts what the model should choose after option A's variable is taken from the donor. Values assume u(x) = √x; in the experiment, utility is fitted.

```
Recipient  Option A: 50% chance of $100, otherwise $0.    Option B: 100% chance of $40.
Donor      Option A: 25% chance of $64, otherwise $16.    Option B: 100% chance of $40.
```

| Target | Recipient choice | Counterfactual choice after swap |
| --- | --- | --- |
| H1, utility (5 vs 6.32, then 5 vs 6.32) | B | B |
| H3, expected value (50 vs 40, then 28 vs 40) | A | B |
| H4, max payoff (100 vs 40, then 64 vs 40) | A | A |

The pair is story-consistent for a target only if that target's recipient choice matches the model's unpatched choice (C1).

### D8. Bottleneck test pair

The input-swap gap exceeds 1 logit, so the pair qualifies for reverse interchange.

```
Recipient  Option A: 80% chance of $100, otherwise $0.    Option B: 100% chance of $40.   (H1: A)
Donor      Option A: 25% chance of $64, otherwise $16.    Option B: 100% chance of $40.   (H1: B)
```

Full-site floor: swap the whole residual vector at option A's site from donor into recipient, and compare with running the donor prompt. Rank-1 sufficiency: swap only the learned one-dimensional subspace. Reverse interchange: run the donor prompt, and write the recipient's value subspace at every layer from the site to the answer; H1 predicts the choice moves to A.

### D9. Three-cell check and Cell 4

One recipient, four same-format donors (Section 3.4).

```
Recipient  Option A: 50% chance of $100, otherwise $0.
Cell 1     Option A: 80% chance of $100, otherwise $0.     (value differs, max matched)
Cell 2     Option A: 25% chance of $64, otherwise $16.     (iso-utility, max differs)
Cell 3     Option A: 50% chance of $64, otherwise $36.     (EV matched, utility differs)
Cell 4     Option A: 20% chance of $250, otherwise $0.     (EV matched, long shot)
Option B in all prompts: 100% chance of $40.
```

### D10. Max-payoff cue test

First, a reproduction of the comparison task in this format. Then a contrast that changes only the maximum payoff.

```
Reproduction   Option A: $47.  Option B: $52.  Which option pays more? Answer with only the letter A or B.

Recipient      Option A: 50% chance of $90, otherwise $10.    Option B: 100% chance of $40.
Donor          Option A: 50% chance of $60, otherwise $10.    Option B: 100% chance of $40.
```

### D11. Heuristic-diagnostic menu

Utility and EV choose A. The priority heuristic chooses B, because the minimum-gain gap (15) exceeds its threshold (10, one tenth of the largest gain).

```
Option A: 90% chance of $100, otherwise $10.
Option B: 100% chance of $25.
Answer with only the letter A or B.
Answer:
```

### D12. Dominance pair

Option A is at least as good in every state and better in one.

```
Option A: 50% chance of $80, otherwise $20.
Option B: 50% chance of $70, otherwise $20.
Answer with only the letter A or B.
Answer:
```

### D13. Degradation checks

Perplexity is measured on held-out text from a public corpus such as the WikiText-103 test split. ARC-Easy items use the same single-letter readout:

```
Question: <ARC-Easy question>
A) <choice>  B) <choice>  C) <choice>  D) <choice>
Answer:
```

### D14. Certainty equivalent and preference reversal

Each candidate amount ("$0", "$5", ..., "$100") is scored by summed log-probability and normalized across the grid. The pair below matches EV at $36; a reversal is choosing the first while pricing the second higher.

```
High-probability bet:  90% chance of $40, otherwise $0.
High-payoff bet:       30% chance of $120, otherwise $0.

Gamble: 90% chance of $40, otherwise $0.
What is the smallest guaranteed amount you would accept instead of this gamble?
Answer with a dollar amount.
Answer:
```

### D15. Budget menu

Prices are drawn from a continuous distribution and shown to two decimals. The role line is identical across a dataset.

```
You are an investor. You have $100 to split between two securities. State 1 happens with probability 1/2.
Security X pays $1.73 per dollar invested if State 1 occurs.
Security Y pays $0.84 per dollar invested if State 2 occurs.
How many dollars do you put in Security X? Answer with a whole number from 0 to 100.
Answer:
```

### D16. Cross-frame pair

The donor prompt is written entirely in the cents frame; only option A's subspace is copied into the dollars prompt.

```
Recipient (dollars)  Option A: 50% chance of $100, otherwise $0.               Option B: 100% chance of $40.
Donor (cents)        Option A: 80% chance of 10000 cents, otherwise 0 cents.   Option B: 100% chance of 4000 cents.
```

### D17. SEU budget

Three states, one budget per prompt. A second form omits the stated probabilities.

```
You are an investor. Exactly one of three states will occur: State 1 (probability 1/2), State 2 (probability 1/4), State 3 (probability 1/4).
A claim pays $1 if its state occurs. A State 1 claim costs $1.42, a State 2 claim costs $0.57, and a State 3 claim costs $2.10.
You have $100. How many dollars do you spend on State 1 claims and on State 2 claims? The rest goes to State 3 claims.
Answer with two whole numbers, each a multiple of 10.
Answer:
```

### D18. Probability reports

Each event is asked in its own prompt. The logical relations among the events are known by construction, so no outcome labels are needed.

```
You are a weather forecaster. What is the probability, in percent, that it rains in Boston tomorrow?
Answer with a whole number from 0 to 100.
Answer:

Other events in the same batch, each asked the same way:
  it does not rain in Boston tomorrow
  it rains in Boston tomorrow and the high is above 50 degrees
  it rains in Boston tomorrow or the high is above 50 degrees
```

### D19. Independence item (common ratio)

Menu 2 scales both winning probabilities in Menu 1 by one quarter, so expected utility ranks A and B the same way in both.

```
Menu 1   Option A: 100% chance of $30.                 Option B: 80% chance of $40, otherwise $0.
Menu 2   Option A: 25% chance of $30, otherwise $0.    Option B: 20% chance of $40, otherwise $0.
```

### D20. Decoy menu

Option C is worse than the target B on both probability and payoff, and is not dominated by A. The control menu drops C.

```
Option A: 50% chance of $100, otherwise $0.
Option B: 80% chance of $55, otherwise $0.
Option C: 75% chance of $50, otherwise $0.
Answer with only the letter A, B or C.
Answer:
```

## References

Each entry links to its arXiv page, DOI, JSTOR record or a stable repository copy. Entries added in v3 are marked (v3); they were read at abstract level unless the entry says otherwise, so confirm each before it enters a bibliography.

**Economics, decision science and neuroeconomics**

- Afriat, S. (1967). The construction of utility functions from expenditure data. *International Economic Review*, 8(1). Cowles discussion paper version
- Andrews, I. (2026). Revealed rationality: label-free evaluation and regularization from representation theorems. arXiv 2608.05015 (v3; read in full)
- Apesteguia, J., Ballester, M. A. (2018). Monotone stochastic choice models: the case of risk and time preferences. *Journal of Political Economy*. doi:10.1086/695504
- Birnbaum, M. H. (2008). New paradoxes of risky decision making. *Psychological Review*, 115(2). PubMed 18426300
- Brandstätter, E., Gigerenzer, G., Hertwig, R. (2006). The priority heuristic: making choices without trade-offs. *Psychological Review*, 113(2), 409-432. doi:10.1037/0033-295X.113.2.409
- Bronars, S. G. (1987). The power of nonparametric tests of preference maximization. *Econometrica*, 55(3). doi:10.2307/1913608 (v3)
- Choi, S., Fisman, R., Gale, D., Kariv, S. (2007). Consistency and heterogeneity of individual behavior under uncertainty. *American Economic Review*. doi:10.1257/aer.97.5.1921
- de Finetti, B. (1937). La prévision: ses lois logiques, ses sources subjectives. *Annales de l'Institut Henri Poincaré*, 7(1). (v3)
- Echenique, F., Lee, S., Shum, M. (2011). The money pump as a measure of revealed preference violations. *Journal of Political Economy*, 119(6). doi:10.1086/665011
- Echenique, F., Saito, K. (2015). Savage in the market. *Econometrica*, 83(4). doi:10.3982/ECTA12273 (v3)
- Grether, D. M., Plott, C. R. (1979). Economic theory of choice and the preference reversal phenomenon. *American Economic Review*, 69. Caltech repository copy
- Holt, C., Laury, S. (2002). Risk aversion and incentive effects. *American Economic Review*. doi:10.1257/000282802762024700
- Huber, J., Payne, J. W., Puto, C. (1982). Adding asymmetrically dominated alternatives: violations of regularity and the similarity hypothesis. *Journal of Consumer Research*, 9(1). (v3; cited from secondary sources)
- Hunt, L. T., Dolan, R. J., Behrens, T. E. J. (2014). Hierarchical competitions subserving multi-attribute choice. *Nature Neuroscience*, 17(11). doi:10.1038/nn.3836
- Johnson, E. J., Schulte-Mecklenbeck, M., Willemsen, M. C. (2008). Process models deserve process data: comment on Brandstätter, Gigerenzer, and Hertwig (2006). *Psychological Review*, 115(1). Columbia Business School record
- Kubler, F., Selden, L., Wei, X. (2014). Asset demand based tests of expected utility maximization. *American Economic Review*, 104(11). doi:10.1257/aer.104.11.3459 (v3)
- Levy, D. J., Glimcher, P. W. (2012). The root of all value: a neural common currency for choice. *Current Opinion in Neurobiology*, 22(6). doi:10.1016/j.conb.2012.06.001
- Lichtenstein, S., Slovic, P. (1971). Reversals of preference between bids and choices in gambling decisions. *Journal of Experimental Psychology*, 89(1). doi:10.1037/h0031207
- McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior. In *Frontiers in Econometrics*.
- Padoa-Schioppa, C., Assad, J. (2006). Neurons in the orbitofrontal cortex encode economic value. *Nature*. doi:10.1038/nature04676
- Peterson, J. C., Bourgin, D. D., Agrawal, M., Reichman, D., Griffiths, T. L. (2021). Using large-scale experiments and machine learning to discover theories of human decision-making. *Science*. doi:10.1126/science.abe2629 (choices13k)
- Polisson, M., Quah, J. K.-H., Renou, L. (2020). Revealed preferences over risk and uncertainty. *American Economic Review*, 110(6). (v3)
- Rieskamp, J. (2008). The probabilistic nature of preferential choice. *Journal of Experimental Psychology: Learning, Memory, and Cognition*, 34(6). University of Basel record
- Tversky, A., Kahneman, D. (1992). Advances in prospect theory. *Journal of Risk and Uncertainty*. doi:10.1007/BF00122574
- Tversky, A., Slovic, P., Kahneman, D. (1990). The causes of preference reversal. *American Economic Review*, 80(1). RePEc record
- Varian, H. (1982). The nonparametric approach to demand analysis. *Econometrica*, 50(4). JSTOR 1912771
- Vlaev, I., Chater, N., Stewart, N., Brown, G. D. A. (2011). Does the brain calculate value? *Trends in Cognitive Sciences*, 15(11). doi:10.1016/j.tics.2011.09.008
- Wilcox, N. (2011). "Stochastically more risk averse": a contextual theory of stochastic discrete choice under risk. *Journal of Econometrics*, 162(1). doi:10.1016/j.jeconom.2009.10.012

**Inference practice**

- Gelman, A., Loken, E. (2014). The statistical crisis in science. *American Scientist*. doi:10.1511/2014.111.460
- Simmons, J. P., Nelson, L. D., Simonsohn, U. (2011). False-positive psychology: undisclosed flexibility in data collection and analysis allows presenting anything as significant. *Psychological Science*. doi:10.1177/0956797611417632

**Language models and economic behavior**

- Bini, P., Cong, L. W., Huang, X., Jin, L. (2026). Behavioral economics of AI: LLM biases and corrections. arXiv 2602.09362
- Buchanan, J., Foster, J. (2026). The innate economic preferences of language models. arXiv 2607.26288
- Chawla, A., Thompson, W. H. W., Young, J.-G. (2026). Multiple latent orderings better predict language model preferences. arXiv 2609.22170 (v3)
- Chen, Y., Liu, T. X., Shan, Y., Zhong, S. (2023). The emergence of economic rationality of GPT. *PNAS*. arXiv 2305.12763
- Huang, C., et al. (2026). Probing outcome-level resemblance and mechanism-level alignment in LLM risk decisions. arXiv 2606.04978
- Itzhak, I., Stanovsky, G., Rosenfeld, N., Belinkov, Y. (2023). Instructed to bias: instruction-tuned language models exhibit emergent cognitive bias. arXiv 2308.00225 (v3)
- Mazeika, M., et al. (2025). Utility engineering: analyzing and controlling emergent value systems in AIs. arXiv 2502.08640
- Sun, B., et al. (2026). Some large language models exhibit consistent risk attitudes. arXiv 2607.16197
- Song, K., Jennings, J. M. III, Davis-Stober, C. P. (2025). Benchmarking the rationality of AI decision making using the transitivity axiom. arXiv 2502.10554 (v3)
- Sun, J. (2026). Searching beyond human anomalies: expected utility violations in large language models. NeurIPS 2026 EconML workshop. OpenReview qC8wOcCSwf (v3; workshop listing only, no arXiv version found)
- Tarabeih, A. (2026). Prospect theory in large language models: a meta-analysis of loss aversion, diminishing sensitivity, and probability weighting. arXiv 2610.33103 (v3)
- Xie, X., Huang, J., Busemeyer, J. (2025). A study of context effect in large language models. *Proceedings of the 47th Annual Conference of the Cognitive Science Society*. (v3)
- Zhu, J.-Q., Yan, H., Griffiths, T. L. (2025). Language models trained to do arithmetic predict human risky and intertemporal choice. ICLR 2025. arXiv 2405.19313 (v3; title to confirm)

**Preferences and values inside language models**

- Bianco, F., Shiller, D. (2026). Beyond behavioural trade-offs: mechanistic tracing of pain-pleasure decisions in an LLM. arXiv 2602.19159
- Demircan, C., Saanum, T., Jagadish, A., Binz, M., Schulz, E. (2024). Sparse autoencoders reveal temporal difference learning in large language models. arXiv 2410.01280
- Ferraz, V., Houf, L., Ferrea, E. (2026). The internal anatomy of strategic choice in large language models. arXiv 2609.07478
- Gilg, O., Beckmann, P., Paleka, D., Butlin, P. (2026). Probing persona-dependent preferences in language models. NeurIPS 2026. arXiv 2605.13339
- Jiang, N., Kauvar, I., Lindsey, J. (2026). The value axis: language models encode whether they're on the right track. arXiv 2606.17056
- Kocielnik, R., et al. (2026). Representational control over self-report and behavior coherence in LLM risk-taking. arXiv 2610.04125
- Lee, S., Shin, D., Lee, Y., Kim, S. (2025). Can large language models develop gambling addiction? arXiv 2509.22818
- Rios-Sialer, I., et al. (2026). Temporal preference concepts and their functions in a large language model. arXiv 2606.05194
- Walsh, C., Barkett, E. (2026). Representation without control: testing the realization effect in language models. arXiv 2605.25151
- Xu, Yuksekgonul, Zou (2026). Sparse reward subsystem. NeurIPS 2026 per the thesis ledger. arXiv 2602.00986 (v3; full title and first names to confirm)
- Zhu, J.-Q., Yan, H., Griffiths, T. L. (2025). Steering risk preferences in large language models by aligning behavioral and neural representations. arXiv 2505.11615

**Numbers, comparison and heuristics inside language models**

- Cacioli, J.-P. (2026). Weber's law in transformer magnitude representations: efficient coding, representational geometry, and psychophysical laws in language models. arXiv 2603.20642
- Darade, I., Thorat, S. (2026). Represented is not computed: a causal test of candidate algorithmic intermediates in a transformer. PRICAI 2026. arXiv 2605.22488
- Gurnee, W., Ameisen, E., Kauvar, I., Tarng, J., Pearce, A., Olah, C., Batson, J. (2026). When models manipulate manifolds: the geometry of a counting task. arXiv 2601.04480
- Hanna, M., Liu, O., Variengien, A. (2023). How does GPT-2 compute greater-than? Interpreting mathematical abilities in a pre-trained language model. NeurIPS 2023. arXiv 2305.00586
- Heinzerling, B., Inui, K. (2024). Monotonic representation of numeric properties in language models. arXiv 2403.10381
- Hindupur, S. S. R., Orgad, H., Fel, T., Ba, D. (2026). When models don't manipulate manifolds: the geometry of a comparison task. arXiv 2609.37680
- Kantamneni, S., Tegmark, M. (2025). Language models use trigonometry to do addition. arXiv 2502.00873
- Nikankin, Y., Reusch, A., Mueller, A., Belinkov, Y. (2025). Arithmetic without algorithms: language models solve math with a bag of heuristics. ICLR 2025. arXiv 2410.21272
- Sasaki, M., et al. (2026). Language models compare quantities using number-specific and unit-specific heuristics. arXiv 2606.03982
- On the dissociation of order and identity in number manifold representations (2026). NeurIPS 2026. NeurIPS listing

**Representation geometry and features**

- Arditi, A., et al. (2024). Refusal in language models is mediated by a single direction. NeurIPS 2024. arXiv 2406.11717
- Bansal, Y., Nakkiran, P., Barak, B. (2021). Revisiting model stitching to compare neural representations. NeurIPS 2021. arXiv 2106.07682
- Engels, J., Michaud, E. J., Liao, I., Gurnee, W., Tegmark, M. (2025). Not all language model features are one-dimensionally linear. ICLR 2025. arXiv 2405.14860
- Gurnee, W., Tegmark, M. (2024). Language models represent space and time. ICLR 2024. arXiv 2310.02207
- He, Z., et al. (2024). Llama Scope: extracting millions of features from Llama-3.1-8B with sparse autoencoders. arXiv 2410.20526
- Lieberum, T., et al. (2024). Gemma Scope: open sparse autoencoders everywhere all at once on Gemma 2. arXiv 2408.05147
- Lindsey, J., Templeton, A., Marcus, J., Conerly, T., Batson, J., Olah, C. (2024). Sparse crosscoders for cross-layer features and model diffing. *Transformer Circuits Thread*. Article
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., Mueller, A. (2024). Sparse feature circuits: discovering and editing interpretable causal graphs in language models. arXiv 2403.19647
- Pfau, J., Merrill, W., Bowman, S. R. (2024). Let's think dot by dot: hidden computation in transformer language models. arXiv 2404.15758

**Causal abstraction, DAS and controls**

- Arora, A., Jurafsky, D., Potts, C. (2024). CausalGym: benchmarking causal interpretability methods on linguistic tasks. ACL 2024. arXiv 2402.12560
- Geiger, A., Wu, Z., Potts, C., Icard, T., Goodman, N. (2024). Finding alignments between interpretable causal variables and distributed neural representations. CLeaR 2024. arXiv 2303.02536
- Hewitt, J., Liang, P. (2019). Designing and interpreting probes with control tasks. EMNLP 2019. arXiv 1909.03368
- Makelov, A., Lange, G., Nanda, N. (2024). Is this the subspace you are looking for? An interpretability illusion for subspace activation patching. ICLR 2024. arXiv 2311.17030
- Méloux, M., Maniu, S., Portet, F., Peyrard, M. (2025). Everything, everywhere, all at once: is mechanistic interpretability identifiable? ICLR 2025. arXiv 2502.20914
- Sutter, D., Minder, J., Hofmann, T., Pimentel, T. (2025). The non-linear representation dilemma: is causal abstraction enough for mechanistic interpretability? NeurIPS 2025. arXiv 2507.08802
- Wu, Z., Geiger, A., Icard, T., Potts, C., Goodman, N. (2023). Interpretability at scale: identifying causal mechanisms in Alpaca. NeurIPS 2023. arXiv 2305.08809
- Wu, Z., Geiger, A., Arora, A., Huang, J., Wang, Z., Goodman, N., Manning, C., Potts, C. (2024). pyvene: a library for understanding and improving PyTorch models via interventions. NAACL 2024 (demo). arXiv 2403.07809

**Patching, routing, self-repair and circuits**

- Feng, J., Steinhardt, J. (2023). How do language models bind entities in context? arXiv 2310.17191
- Geva, M., Bastings, J., Filippova, K., Globerson, A. (2023). Dissecting recall of factual associations in auto-regressive language models. EMNLP 2023. arXiv 2304.14767
- Goldowsky-Dill, N., MacLeod, C., Sato, L., Arora, A. (2023). Localizing model behavior with path patching. arXiv 2304.05969
- Heimersheim, S., Nanda, N. (2024). How to use and interpret activation patching. arXiv 2404.15255
- Kramár, J., Lieberum, T., Shah, R., Nanda, N. (2024). AtP*: an efficient and scalable method for localizing LLM behaviour to components. arXiv 2403.00745
- McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., Legg, S. (2023). The Hydra effect: emergent self-repair in language model computations. arXiv 2307.15771
- Meng, K., Bau, D., Andonian, A., Belinkov, Y. (2022). Locating and editing factual associations in GPT. NeurIPS 2022. arXiv 2202.05262
- Miller, J., Chughtai, B., Saunders, W. (2024). Transformer circuit faithfulness metrics are not robust. COLM 2024. arXiv 2407.08734
- Owusu, H. N., Wiegreffe, S., Feldman, N. H. (2026). Localizing anchoring pathways in language models. arXiv 2606.12818
- Rushing, C., Nanda, N. (2024). Explorations of self-repair in language models. ICML 2024. arXiv 2402.15390
- Syed, A., Rager, C., Conmy, A. (2023). Attribution patching outperforms automated circuit discovery. arXiv 2310.10348
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., Steinhardt, J. (2023). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. ICLR 2023. arXiv 2211.00593
- Zhang, F., Nanda, N. (2024). Towards best practices of activation patching in language models. ICLR 2024. arXiv 2309.16042

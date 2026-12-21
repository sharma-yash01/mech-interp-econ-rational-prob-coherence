# Y1 agent instructions

Y1 ("Utility or Comparison?") is the locate step of Yashaswi Sharma's MS thesis (Melady Lab, USC). Execute the study and its recorded user amendments; do not silently redesign it.

Working spec: `PLAN.md`. Design spec: `config/contracts/proposal.md`. This package is standalone; runtime must not require sibling directories. Editable guides/context live in the authoring workspace; source-manifest origins are provenance only.

Keep operator documentation in top-level `plans/` and study context/contracts in top-level `context/`, outside the publication package. Do not recreate `mech-interp-econ-rational-prob-coherence/docs/` or its duplicate `context/proposal.md`.

This file guides agent behavior. Study details belong in PLAN.md, package `config/scientific-spec.yaml`, `config/gates.yaml`, and frozen `prereg/`. Read the current step and recorded decisions; do not re-derive the study from chat or old drafts.

## Precedence

Explicit user amendments recorded in package `decisions/` govern their stated scope. The December 9 automation/scientific-spec amendment delegates missing pre-freeze specifications and authorizes evidence-bound automatic HUMAN-1–5 transitions. It is not a scientific PASS or launch authorization.

1. `prereg/` after the Step 3 freeze, for everything it freezes.
2. The proposal, especially Appendix C, when it and PLAN disagree.
3. `PLAN.md`: task order, engineering, and every `DEF-n` default.
4. The curricula, for portfolio context only. Its Y1 gate rows, success metrics, and compute table are stale.

On a PLAN-versus-proposal conflict, the proposal wins. Open an issue labeled `SPEC-CONFLICT` and stop that task.

Do not implement `claude/P8_lab_design_doc.md`, `claude/v2-proposal.md`, the October 28 proposal, or the curricula's Y1 gate numbers.

Retain DEF defaults unless a recorded amendment overrides them. Under the delegated authority, resolve unspecified pre-freeze methods using primary sources, record exact values and rationale in configuration, and validate before use. Distinguish study choices from published requirements. Do not ask the user to choose data-selected winners or routine implementation details. Escalate actual redesigns, resource exceptions and unresolved specification conflicts.

## Behaviour

- Execution follows scientific dependencies. Fixture-only preparation of future-stage drivers is authorized; study-data caching/scoring still waits for its gate. Overlap only independent eligible tasks, preserving cohort Stage 0 closure.
- The 120-problem test split is untouched until Step 8: no activations, metrics, or plots. Held-out confirmation runs once. Test data never chooses a seed, rank, site, target, template, prompt, or threshold.
- Thresholds live only in `config/gates.yaml`. After the freeze, leave that file unchanged. Never relax a gate to hit a date. A missed gate shifts later dates.
- Judge the primary analysis first (PLAN §3.1). Secondary analyses may qualify a primary result. They never rescue a failed one. Put `exploratory` in the filename, table, and figure of every exploratory analysis.
- Probes are correlational. Do not write that a probe drives, uses, or causes a choice.
- Every causal result reports the change in the choice logit gap, a cluster-bootstrap 95% CI, its standing against the permuted-target DAS 95th percentile, a matched random-subspace control, the degradation check, and the effect as a fraction of the input-swap effect.
- Choice readout is the logits of single label tokens at the answer position. No generation, chain of thought, or sampling for choice.
- Fit utility to behavior before any internal analysis. A result about expected value stays a result about expected value.
- Activations never move between models. Cross-family work reruns the full test inside the second model.
- Before every caching job, print and log the cache-size estimate and refuse to start without it.
- This repo is Y1 only. Do not plan or run Y3 (context arms, SFT, post-training, axiom-trained checkpoints). Keep the pipeline model-agnostic: model-specific facts live in `config/models/*.yaml` and the adapter registry.
- HUMAN-0 roster/scorer choices are settled. Use the authorized study-owned scorers and require design-specific synthetic acceptance; do not request an unavailable original scorer or fabricate HUMAN-0 approval.
- Do not drop a rival target or required controls. Spending and host lifetime are operator-managed. The December 9 modular-recovery amendment removes financial admission and automatic budget cuts; two logical workstreams may span replacement hosts.
- Chat history is not a source of truth. Frozen files, `decisions/`, and `reports/gates/` are. Re-read them at the start of a step.

## Stop rules

Write gate reports at every checkpoint. HUMAN-1–5 may continue only through implemented, validated policy transitions binding authority/policy hashes, prerequisite evidence and frozen outputs; no fabricated signatures or bypass of legacy guards. Missing policy inputs or ambiguous outcomes block the affected branch. Record NO-GO/SPEC-CONFLICT in `decisions/NOGO-<gate>.yaml`; human continuation is still required. Prescribed EV/descriptive/behavioral-only branches remain distinct from NO-GOs.

The headline is written only at HUMAN-6, by C8 precedence (PLAN §9). Venue choice is the human's. The circuit stage never changes the headline category.

A gate result of "between" or "unresolved" stays unresolved. Do not narrate it as support. A PASS is a pass of the frozen gate on the primary analysis, with the required controls.

## How to build

- Layout, tooling, and the gate-report schema are PLAN §2. Match them.
- One CLI script per step in `scripts/`. Shared code in `src/econ_interp/shared/`; Stage 0 in `src/econ_interp/stage0/`.
- Models: Hugging Face `transformers`, bf16, `attn_implementation="eager"`. Interventions: `pyvene`. Pin versions in `requirements.lock` at Step 0. Do not add vLLM.
- `tests/test_golden.py` locks every row of PLAN §1.1. `tests/test_tokenization.py` fails if any label is not exactly one token. Site positions come from character offsets (DEF-5).
- Gate reports use the PLAN §2.4 schema and go to `reports/gates/<gate_id>.json`.
- Keep editable run settings in YAML/JSON, starting at `config/run/joint-job.yaml`; no Python config files. Seal one resolved configuration per data run, link derived task records to its hash, and reject silent overrides on resume.
- Prefer a failing test to a silent convention.
- A recorded configuration is not runtime integration or acceptance. Report those states separately; never describe draft drivers or an untested scheduler as launch-ready.

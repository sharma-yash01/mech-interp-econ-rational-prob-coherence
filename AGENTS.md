# Y1 agent instructions

Y1 ("Utility or Comparison?") is the locate step of Yashaswi Sharma's MS thesis (Melady Lab, USC). You execute that study. You do not redesign it.

Working spec: `PLAN.md`. Design spec: `config/contracts/proposal.md` (verified v3 snapshot, Nov 16, 2026). This package is self-contained: code, validation, bootstrap and releases must never require sibling directories. Editable operator guides and study context are maintained in the authoring workspace's top-level `plans/` and `context/`; deployments use the checked snapshots here. Origin paths in `config/source_manifest.json` are provenance only. Do not recreate package-local `docs/` or `context/` directories.

This file is the operating contract. Gates, thresholds, prompts, schedules, and step checklists stay in PLAN.md and, once frozen, in `prereg/` and `config/gates.yaml`. Read the section for the step you are on. Do not re-derive the study from memory or from an older draft.

## Precedence

1. `prereg/` after the Step 3 freeze, for everything it freezes.
2. The proposal, especially Appendix C, when it and PLAN disagree.
3. `PLAN.md`: task order, engineering, and every `DEF-n` default.
4. The curricula, for portfolio context only. Its Y1 gate rows, success metrics, and compute table are stale.

On a PLAN-versus-proposal conflict, the proposal wins. Open an issue labeled `SPEC-CONFLICT` and stop that task.

Do not implement `claude/P8_lab_design_doc.md`, `claude/v2-proposal.md`, the October 28 proposal, or the curricula's Y1 gate numbers.

Implement each `DEF-n` as written unless `decisions/HUMAN-2.yaml` overrides it. Do not add a new default. If a needed choice is unspecified, stop and record the gap.

## Behaviour

- Stay inside the current step. Do not start the next stage early, and do not cache or score ahead of its gate.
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
- If `andrews_scorers.py` is unavailable, stop at HUMAN-0. Do not reimplement it.
- Do not drop a rival target or the permuted-target controls to save compute. Budget cuts follow PLAN §11.3.
- Chat history is not a source of truth. Frozen files, `decisions/`, and `reports/gates/` are. Re-read them at the start of a step.

## Stop rules

Stop and write a gate report at every `HUMAN` checkpoint and every NO-GO (PLAN §0.3). Do not continue without the signed decision file in `decisions/`. A NO-GO or `SPEC-CONFLICT` is recorded as `decisions/NOGO-<gate>.yaml` and ends that branch until the human decides.

The headline is written only at HUMAN-6, by C8 precedence (PLAN §9). Venue choice is the human's. The circuit stage never changes the headline category.

A gate result of "between" or "unresolved" stays unresolved. Do not narrate it as support. A PASS is a pass of the frozen gate on the primary analysis, with the required controls.

## How to build

- Layout, tooling, and the gate-report schema are PLAN §2. Match them.
- One CLI script per step in `scripts/`. Shared code in `src/econ_interp/shared/`; Stage 0 in `src/econ_interp/stage0/`.
- Models: Hugging Face `transformers`, bf16, `attn_implementation="eager"`. Interventions: `pyvene`. Pin versions in `requirements.lock` at Step 0. Do not add vLLM.
- `tests/test_golden.py` locks every row of PLAN §1.1. `tests/test_tokenization.py` fails if any label is not exactly one token. Site positions come from character offsets (DEF-5).
- Gate reports use the PLAN §2.4 schema and go to `reports/gates/<gate_id>.json`.
- Prefer a failing test to a silent convention.

# Current migration validation

The user explicitly authorized v2.5 fixture tests and isolated build/install checks.
See workspace `plans/v2.5-migration-validation.md` for current evidence.
Run `PYTHONPATH=src python -m unittest discover -s tests -v` from this package.
On this Mac use `arch -arm64` with the existing ARM dependency environment.

## Historical provisioning notes (superseded authorization)

# Provision and test Stage 0

The next independent M1 collection increment is implemented but **not tested**.
Follow the current [M1 runbook](../plans/LOCAL_M1_MAX.md) for the new CPU
collection/resume tests and opt-in `Y1_TEST_MPS=1` tiny-model acceptance. The user
runs these commands. No agent test execution or installation is authorized.
The 18-test result below predates the runtime/capture changes.

The user ran the v1.2 configuration/handoff and execution-switch suites: **18
tests passed, zero failures/errors/skips**. See
[the attributable test record](reports/validation/v1.2_configuration_user_tests.json).
The agent must not run tests or install dependencies; the user will execute and
iterate in Cursor. For user-run regression checks after subsequent code changes:

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_run_config.py' -v
PYTHONPATH=src python -m unittest discover -s tests -p 'test_handoff.py' -v
PYTHONPATH=src python -m unittest discover -s tests -p 'test_execution_config.py' -v
```

These tests require PyYAML/Pydantic and use temporary fixture files and mocked
dispatch; they load no model and query no study data. Broader freeze-protection,
model/runtime and recording checks remain necessary before acceptance. Commands
here are instructions, not evidence that tests ran or permission to install.
The v1.2 amendments supersede the original-scorer recovery requirement and the
H100-only target described in the historical provisioning notes below; the
collector still needs implementation to meet those newer requirements.

The new analysis, profile, pair, timing and freeze code has **not been executed**.
No dependency installation, model inference or tests were run during this pass.
Earlier fixture results do not validate these changes.

From the repository directory, create a fresh Python 3.11+ environment without
system site packages. Use a different path from the earlier local `.venv`.

```bash
python3 -m venv .venv-stage0
source .venv-stage0/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.in
python -m pip install --no-deps -e .
python -m pip check
PYTHONPATH=src python -m unittest discover -s tests -v
```

These tests use CPU math, synthetic tensors and tiny randomly initialized models.
They do not download study checkpoints, fit language-model weights, or require an
H100. In the clean environment, the real HF decoder integration test should run
without skipping. An import error or skip means dependency acceptance is unfinished.
Do not change scientific thresholds to make a test pass.

After resolving installation issues and passing tests, record the actual dependency
set. This command checks the isolated environment and writes the full installed
transitive lock; it does not install anything or claim H100 readiness:

```bash
python scripts/lock_environment.py --action lock
python scripts/step01a_build.py --config config/fixture.yaml --output artifacts/fixture-new
python scripts/step00_setup.py
```

Setup is expected to report BLOCKED until the scientific settings, checkpoint
revisions, original scorer evidence and `ADDITIONAL_MODEL_CONFIGS` in
`src/econ_interp/shared/config.py` are supplied. No HUMAN-0 decision file is needed. Fixture settings are
not defaults for the study. Keep their artifacts separate from study outputs.

The main test groups cover:

| Files | What they check |
| --- | --- |
| `test_golden.py`, `test_stimuli.py` | Proposal arithmetic, formal relations, reproducible generation |
| `test_tokenization.py`, `test_sites.py`, `test_readout.py` | Label tokens, offsets, label mass, complete teacher-forced scoring |
| `test_cache.py`, `test_hf_integration.py` | Full residual boundary reconstruction and unchanged readout |
| `test_freeze.py`, `test_pipeline.py` | Split protections, atomic records and seed-to-score joins |
| `test_execution_config.py` | Python step switches, blocked dispatch and scorer prerequisites without HUMAN-0 YAML |
| `test_stage0_analysis.py` | Value functions, explicit noise, CPU fitting, clustered CV/bootstrap, unseen-item refusal |
| `test_stage0_profiles.py` | Budget conversion, event incidence, complete grids and stable decoy labels |
| `test_stage0_pairs_freeze.py` | Cell relations, balanced splits, missing-C3 refusal, unsigned-freeze refusal and compute units |

After CPU validation, actual study checkpoint/tokenizer validation and H100 preflight
remain necessary. Use `step02_behavior.py --config <resolved-inference.yaml>
--preflight` only after the setup checklist and corresponding study configurations are
resolved. The Stage 0 collection CLI still requires `capture: off`.

Do not run the timing benchmark as part of routine tests. It is the explicit DEF-18
pilot-only instrument-fit experiment. It freezes language-model weights and discards
the instrument and activation values, retaining timing/memory/provenance only.

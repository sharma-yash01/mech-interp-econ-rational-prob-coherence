# Wiring: Times disposable pilot-only DAS apparatus for the compute-budget review; writes
# timing/memory evidence. Called by econ_interp.stage0.runner.
"""DEF-18 disposable timing only: random targets, frozen LM, no saved instrument."""
from pathlib import Path
from itertools import islice
import math
import time
from econ_interp.shared.config import ModelConfig, load, require_step
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, git_revision, read_json, source_hash, write_json
from econ_interp.shared.models.adapters import load_model, tokenize, validate_labels


def run(root, config, gates, *, estimate=False):
    require_step("benchmark.estimate" if estimate else "benchmark.run")
    import torch
    from pyvene import LowRankRotatedSpaceIntervention
    root = Path(root)
    required = {"model_config", "pairs", "device", "seed", "epochs", "batch_size", "learning_rate", "layer", "output"}
    if estimate:
        required.add("sample_batches")
    if set(config) != required or config["epochs"] <= 0 or config["batch_size"] <= 0 or config["learning_rate"] <= 0:
        raise ValueError("Explicit positive timing-harness settings required")
    pairs = read_json(root/config["pairs"])
    if len(pairs) != gates["stimuli"]["das_train_pairs"]:
        raise Blocked("DEF-18 timing requires the prescribed 5,000 pilot pairs")
    for pair in pairs:
        if pair["recipient"]["split"] != "pilot" or pair["donor"]["split"] != "pilot":
            raise Blocked("Timing cannot access confirmatory or test prompts")
    full_steps = math.ceil(len(pairs)/config["batch_size"])*config["epochs"]
    run_steps = config["sample_batches"] if estimate else full_steps
    if type(run_steps) is not int or run_steps < 1 or (estimate and run_steps >= full_steps):
        raise ValueError("A timing sample needs positive batches below the complete workload")
    device = config["device"]
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise Blocked("Timing requires the provisioned CUDA GPU")
    spec = load(root/config["model_config"], ModelConfig)
    if config["layer"] not in {spec.n_layers//2, (spec.n_layers-1)//2}:
        raise ValueError("DEF-18 requires a mid-layer timing site")
    model, tokenizer = load_model(spec, device)
    validate_labels(tokenizer, spec)
    model.requires_grad_(False).eval()
    encoded = [(tokenize(tokenizer, p["recipient"], spec, assistant_prefill=None),
                tokenize(tokenizer, p["donor"], spec, assistant_prefill=None)) for p in pairs]
    if any(len(e["input_ids"]) > model.config.max_position_embeddings for pair in encoded for e in pair):
        raise Blocked("Benchmark prompts exceed model context; truncation forbidden")
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad is None:
        raise ValueError("Padding token is unresolved")
    rank = max(gates["das"]["ranks"])
    if rank != 8:
        raise Blocked("DEF-18 rank-8 requirement disagrees with the gate configuration")
    transient = {"kind": "disposable_pilot_timing", "source_vector_bytes": config["batch_size"]*spec.d_model*2,
                 "durable_activation_bytes": 0, "rank": rank, "layer": config["layer"]}
    print("Timing capture estimate:", transient, flush=True)
    write_json(root/"reports/benchmark_capture_estimate.json", transient)
    torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator(device="cpu").manual_seed(config["seed"])
    layer = model.get_submodule(f"{spec.layer_module_path}.{config['layer']}")

    def batch(items):
        width = max(len(e["input_ids"]) for e in items)
        ids = torch.full((len(items), width), pad, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for i, e in enumerate(items):
            n = len(e["input_ids"])
            ids[i, :n] = torch.tensor(e["input_ids"], device=device)
            mask[i, :n] = 1
        return {"input_ids": ids, "attention_mask": mask, "use_cache": False}

    with torch.random.fork_rng(devices=[torch.device(device).index or 0]):
        torch.manual_seed(config["seed"])
        instrument = LowRankRotatedSpaceIntervention(embed_dim=spec.d_model, low_rank_dimension=rank).to(device)
    optimizer = torch.optim.Adam(instrument.parameters(), lr=config["learning_rate"])
    torch.cuda.synchronize(device)
    started = time.monotonic()
    steps = 0
    try:
        offsets = (offset for _ in range(config["epochs"]) for offset in range(0, len(encoded), config["batch_size"]))
        processed = 0
        for offset in islice(offsets, run_steps):
            selected = encoded[offset:offset+config["batch_size"]]
            recipients, donors = map(list, zip(*selected))
            source = []
            def collect(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                source.append(torch.stack([h[i, e["sites"]["a"]["final"]].detach().clone() for i, e in enumerate(donors)]))
            hook = layer.register_forward_hook(collect)
            try:
                with torch.no_grad():
                    model(**batch(donors))
            finally:
                hook.remove()
            if len(source) != 1:
                raise ValueError("Unexpected decoder hook execution count")
            def intervene(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                base = torch.stack([h[i, e["sites"]["a"]["final"]] for i, e in enumerate(recipients)])
                replacement = instrument(base.float(), source[0].float()).to(h.dtype)
                patched = h.clone()
                for i, e in enumerate(recipients):
                    patched[i, e["sites"]["a"]["final"]] = replacement[i]
                return (patched, *output[1:]) if isinstance(output, tuple) else patched
            hook = layer.register_forward_hook(intervene)
            try:
                optimizer.zero_grad(set_to_none=True)
                logits = model(**batch(recipients)).logits
                selected_logits = torch.stack([logits[i, e["answer_position"], e["label_ids"]] for i, e in enumerate(recipients)]).float()
                if selected_logits.shape[1] != 2:
                    raise ValueError("Timing requires binary labels")
                targets = torch.rand(len(recipients), generator=generator).to(device)
                loss = -(torch.stack([targets, 1-targets], dim=1)*selected_logits.log_softmax(-1)).sum(-1).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite disposable timing loss")
                loss.backward()
                if any(p.grad is not None for p in model.parameters()):
                    raise RuntimeError("Language-model gradients appeared during instrument timing")
                optimizer.step()
                steps += 1
                processed += len(selected)
            finally:
                hook.remove()
            source.clear()
        torch.cuda.synchronize(device)
        seconds = time.monotonic()-started
        report = {"status": "TIMING_SAMPLE" if estimate else "TIMED", "model": spec.name, "revision": spec.revision,
                  "gpu": torch.cuda.get_device_name(device),
                  "peak_memory_bytes": torch.cuda.max_memory_allocated(device), "steps": steps,
                  "capacity_bytes": torch.cuda.get_device_properties(device).total_memory,
                  "apparatus": {"device": device, "capability": list(torch.cuda.get_device_capability(device)),
                                "torch": torch.__version__, "cuda": torch.version.cuda, "dtype": "bfloat16",
                                "attention": model.config._attn_implementation},
                  "source_sha256": source_hash(), "git_commit": git_revision(root),
                  "pairs_per_second": processed/seconds,
                  "config_sha256": digest(config), "pairs_sha256": digest(pairs),
                  "retained_artifacts": ["timing", "memory", "provenance"],
                  "a100_hours_per_fit": seconds/3600 if not estimate and "A100" in torch.cuda.get_device_name(device) else None}
        report.update(timing_summary(seconds, steps, full_steps, estimate=estimate))
        write_json(root/config["output"], report)
        return report
    finally:
        # No serialization of targets, residual vectors, rotations or optimizer state.
        del optimizer, instrument, model


def timing_summary(seconds, steps, full_steps, *, estimate):
    if not math.isfinite(seconds) or seconds <= 0 or not 0 < steps <= full_steps:
        raise ValueError("Timing requires finite positive observations")
    if estimate:
        return {"sample_seconds": seconds, "planned_steps": full_steps,
                "projected_seconds_per_fit": seconds*full_steps/steps}
    if steps != full_steps:
        raise Blocked("HUMAN-1 requires the complete prescribed timing workload")
    return {"seconds_per_fit": seconds}



def fixture_smoke(root, config):
    """Time eager bf16 and one live pyvene intervention on a tiny random model."""
    from importlib.metadata import version
    import platform
    import subprocess

    import torch
    from pyvene import LowRankRotatedSpaceIntervention
    from transformers import LlamaConfig, LlamaForCausalLM

    from econ_interp.shared.io import file_hash
    from econ_interp.shared.runtime import inspect_runtime, reset_peak, synchronize

    if set(config) != {"device", "target", "dependency_lock", "output"} or config["target"] not in {"local", "b300"}:
        raise ValueError("Fixture benchmark needs device, target, lock and a fixture report path")
    root = Path(root).resolve()
    output = (root/config["output"]).resolve()
    if not output.is_relative_to(root/"reports/fixtures"):
        raise Blocked("Fixture benchmark reports belong in reports/fixtures")
    device = config["device"]
    apparatus = inspect_runtime(device, "bfloat16")
    lock_hash = None
    driver = None
    if config["target"] == "b300":
        if (platform.system() != "Linux" or not device.startswith("cuda")
                or torch.cuda.get_device_capability(device) != (10, 3)
                or torch.__version__ != "2.10.0+cu130" or version("pyvene") != "0.1.8"
                or torch.version.cuda != "13.0"):
            raise Blocked("B300 fixture requires CUDA 13.0, capability 10.3 and the pinned dependencies")
        if config["dependency_lock"]:
            lock = (root/config["dependency_lock"]).resolve()
            if not lock.is_relative_to(root):
                raise Blocked("Dependency lock must be inside the package")
            if lock.is_file():
                lock_hash = file_hash(lock)
        driver = subprocess.check_output(["nvidia-smi","--query-gpu=driver_version",
                                          "--format=csv,noheader"], text=True, timeout=10).strip().splitlines()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261223)
        tiny_config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                  num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
        tiny_config._attn_implementation = "eager"
        model = LlamaForCausalLM(tiny_config).to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)
        patcher = LowRankRotatedSpaceIntervention(embed_dim=16, low_rank_dimension=2).to(device)
    tokens = torch.tensor([[1, 3, 5, 7]], device=device)
    layer = model.model.layers[0]

    def intervention(module, args, hidden):
        result = hidden.clone()
        result[:, -1, :] = patcher(hidden[:, -1, :].float(), torch.ones_like(hidden[:, -1, :]).float()).to(hidden.dtype)
        return result

    reset_peak(device)
    synchronize(device)
    started = time.monotonic()
    with torch.inference_mode():
        baseline = model(input_ids=tokens, use_cache=False).logits
        hook = layer.register_forward_hook(intervention)
        try:
            patched = model(input_ids=tokens, use_cache=False).logits
        finally:
            hook.remove()
    synchronize(device)
    seconds = time.monotonic()-started
    changed = bool(torch.isfinite(patched).all() and not torch.equal(patched, baseline))
    if baseline.dtype != torch.bfloat16 or not changed:
        raise Blocked("The tiny bf16 intervention did not produce the required finite logit change")
    report = {"status": "FIXTURE_TIMED", "fixture": True, "scientific_gate_evidence": False,
              "apparatus": apparatus, "driver": driver, "lock_sha256": lock_hash, "pyvene": version("pyvene"),
              "seconds": seconds, "forwards_per_second": 2/seconds,
              "peak_memory_bytes": torch.cuda.max_memory_allocated(device) if device.startswith("cuda") else None,
              "intervention_changed_logits": changed}
    write_json(output, report)
    return report


def budget(primary, replication, gates, *, overhead_a100_hours, include_def9):
    """Historical arithmetic only; the current CLI uses technical_projection."""
    if overhead_a100_hours < 0:
        raise ValueError("Compute overhead cannot be negative")
    if primary["a100_hours_per_fit"] is None or replication["a100_hours_per_fit"] is None:
        return {"decision": "UNRESOLVED", "reason": "H100 timings cannot be relabeled as A100-hours; HUMAN-1 needs unit-consistent evidence"}
    if primary["a100_hours_per_fit"] <= 0 or replication["a100_hours_per_fit"] <= 0:
        raise ValueError("Measured fit times must be positive")
    primary_fits = gates["das"]["common_seed_fits"]+len(gates["das"]["targets"])*gates["das"]["extra_seeds_best_config"]+gates["das"]["permuted_fits"]
    replication_fits = len(gates["das"]["ranks"])*gates["das"]["n_sites"]+gates["das"]["permuted_fits"]
    extra = 2*(1+gates["das"]["permuted_fits"]) if include_def9 else 0
    total = (primary_fits+extra)*primary["a100_hours_per_fit"]+replication_fits*replication["a100_hours_per_fit"]+overhead_a100_hours
    return {"decision": "PASS" if total <= gates["compute"]["request_a100_hours"] else "FAIL", "a100_hours": total,
            "primary_fits": primary_fits, "replication_fits": replication_fits, "def9_extra_fits": extra}


def technical_projection(measurements, workload):
    """Measured seconds on named apparatus; no financial threshold or scope cut."""
    import math
    if not measurements or not workload:
        raise ValueError('Measured apparatus and complete workload inventory required')
    estimates = []
    for item in workload:
        key = item['measurement_id']
        if key not in measurements:
            raise Blocked('Missing timing measurement: ' + key)
        measurement = measurements[key]
        seconds, count = measurement['seconds_per_unit'], item['units']
        if not math.isfinite(seconds) or seconds <= 0 or type(count) is not int or count < 0:
            raise ValueError('Invalid timing units')
        if item['model_revision'] != measurement['model_revision'] or item['operation'] != measurement['operation']:
            raise Blocked('Cannot extrapolate another model or operation silently')
        estimates.append({**item, 'seconds': seconds * count, 'apparatus': measurement['apparatus'],
                          'peak_memory_bytes': measurement['peak_memory_bytes']})
    return {'status': 'TIMING_RECORDED', 'estimates': estimates,
            'serial_seconds': sum(item['seconds'] for item in estimates),
            'inputs_sha256': digest({'measurements': measurements, 'workload': workload}),
            'scientific_pass': False, 'scope_reduced': False}


def prepare_pairs(root, config, gates):
    """Select the disposable DEF-18 pairs from original eligible pilot prompts."""
    from collections import defaultdict
    from itertools import permutations
    from random import Random

    from econ_interp.stage0.freeze import safe_path

    if set(config) != {'prompts', 'seed', 'output'}:
        raise ValueError('Benchmark preparation requires pilot stimulus path, seed and output')
    rows = read_json(safe_path(root, config['prompts']))
    groups = defaultdict(list)
    for row in rows:
        if row['split'] != 'pilot' or row['formal']['kind'] != 'choice' or len(row['labels']) != 2:
            continue
        groups[row['template'], row['frame'], row['order'], row.get('label_assignment', 'original')].append(row)
    count = gates['stimuli']['das_train_pairs']
    rng = Random(config['seed'])
    # Reservoir sampling avoids materializing the quadratic pool in memory.
    pairs, seen = [], 0
    for key in sorted(groups):
        for recipient, donor in permutations(sorted(groups[key], key=lambda row: row['id']), 2):
            if recipient['problem_id'] == donor['problem_id']:
                continue
            seen += 1
            if len(pairs) < count:
                pairs.append({'recipient': recipient, 'donor': donor})
            elif (index := rng.randrange(seen)) < count:
                pairs[index] = {'recipient': recipient, 'donor': donor}
    if len(pairs) != count:
        raise Blocked('Insufficient distinct pilot pairs for the DEF-18 benchmark')
    output = (Path(root)/config['output']).resolve()
    if not output.is_relative_to(Path(root).resolve()/'artifacts'):
        raise Blocked('Benchmark pairs belong under artifacts')
    if output.exists() and read_json(output) != pairs:
        raise Blocked('Benchmark pair inventory changed; choose a new output path')
    write_json(output, pairs)
    return {'status': 'PILOT_TIMING_PAIRS_WRITTEN', 'pairs': len(pairs), 'pairs_sha256': digest(pairs)}


def certify(root, config, gates, *, run_directory, run_id):
    """Bind the actual primary and replication benchmark observations to HUMAN-1."""
    from datetime import datetime, timezone
    from econ_interp.shared.config_data import parse_data

    from econ_interp.shared.reports.gate_report import GateReport
    from econ_interp.stage0.freeze import safe_path
    from econ_mechanistic.shared.policy import produce_transition

    if set(config) != {'runs', 'workload', 'output'}:
        raise ValueError('Technical certification requires timing runs, workload and output')
    root = Path(root).resolve()
    output = (root/config['output']).resolve()
    if not output.is_relative_to(root/'reports') or output.is_relative_to(root/'reports/fixtures'):
        raise Blocked('Technical evidence requires a non-fixture report path')
    policy_path = 'config/scientific-spec.yaml'
    coverage = parse_data(safe_path(root, policy_path).read_bytes())['coverage']
    inputs = [config['workload'], policy_path]
    observations, resources = {}, {}
    expected = {coverage['main_primary_candidate'], *coverage['cross_family_replication_candidates']}
    if set(config['runs']) != expected:
        raise Blocked('Time the fixed primary and the core replication candidate')
    for model, item in sorted(config['runs'].items()):
        measurement_path, settings_path = item['measurement'], item['config']
        settings = parse_data(safe_path(root, settings_path).read_bytes())
        spec = load(safe_path(root, settings['model_config']), ModelConfig)
        timed = read_json(safe_path(root, measurement_path))
        pairs = read_json(safe_path(root, settings['pairs']))
        steps = math.ceil(len(pairs)/settings['batch_size'])*settings['epochs']
        if (timed.get('status') != 'TIMED' or timed.get('apparatus', {}).get('dtype') != 'bfloat16'
                or timed['apparatus'].get('attention') != 'eager' or not timed['apparatus'].get('cuda')
                or spec.name != model or timed['model'] != model or timed['revision'] != spec.revision
                or timed['config_sha256'] != digest(settings) or timed['pairs_sha256'] != digest(pairs)
                or timed.get('source_sha256') != source_hash() or timed.get('git_commit') != git_revision(root)
                or len(pairs) != gates['stimuli']['das_train_pairs'] or timed['steps'] != steps or 'sample_batches' in settings
                or any(p[side]['split'] != 'pilot' for p in pairs for side in ('recipient', 'donor'))):
            raise Blocked(f'Missing or stale DEF-18 timing for {model}')
        peak, capacity = timed['peak_memory_bytes'], timed['capacity_bytes']
        if not 0 < peak <= capacity:
            raise Blocked(f'Technical memory feasibility unresolved for {model}')
        observations[model] = {'seconds_per_unit': timed['seconds_per_fit'], 'operation': 'das_fit',
                               'model_revision': spec.revision, 'peak_memory_bytes': peak,
                               'apparatus': {**timed['apparatus'], 'gpu': timed['gpu']}}
        resources[model] = {'measured': peak, 'capacity': capacity, 'unit': 'bytes'}
        inputs.extend([measurement_path, settings_path, settings['model_config'], settings['pairs']])
    workload = read_json(safe_path(root, config['workload']))
    if {row['measurement_id'] for row in workload} != expected or any(row['units'] <= 0 for row in workload):
        raise Blocked('Technical projection requires positive workload for both timed models')
    projection = technical_projection(observations, workload)
    evidence = {**projection, 'resources': resources, 'measurements': observations,
                'inputs': {name: file_hash(safe_path(root, name)) for name in sorted(set(inputs))}}
    relative_evidence = output.relative_to(root).as_posix()
    if output.exists() and read_json(output) != evidence:
        raise Blocked('Technical certification inputs changed after publication')
    if not output.exists():
        write_json(output, evidence)
    gate = 'reports/gates/technical_benchmark.json'
    payload = GateReport(gate_id='technical_benchmark', step=0, model=None, analysis='primary',
                         inputs_sha256=digest(evidence), statistic=projection['serial_seconds'], ci95=None,
                         threshold={}, permuted_p95=None, decision='PASS', branch_taken='technical_feasibility',
                         timestamp=datetime.now(timezone.utc).isoformat(), git_commit=git_revision(root)).model_dump()
    if (root/gate).exists():
        prior = read_json(root/gate)
        if {**prior, 'timestamp': payload['timestamp']} != payload:
            raise Blocked('Published technical benchmark differs')
    else:
        write_json(root/gate, payload)
    return produce_transition(root, gate='HUMAN-1', model=None, inputs=[relative_evidence, *sorted(set(inputs))],
                              outputs=[relative_evidence], gate_reports=[gate],
                              evaluation={'decision': 'CONTINUE', 'branch': 'technical_feasibility'},
                              run_directory=run_directory, run_id=run_id)

# Wiring: Times disposable pilot-only DAS apparatus for the compute-budget review; writes
# timing/memory evidence. Called by econ_interp.stage0.runner.
"""DEF-18 disposable timing only: random targets, frozen LM, no saved instrument."""
from pathlib import Path
import time
from econ_interp.shared.config import ModelConfig, load, require_step, stage0_requirements
from econ_interp.shared.guards import Blocked, verify_sources
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.models.adapters import load_model, tokenize, validate_labels


def run(root, config, gates):
    require_step("benchmark.run")
    stage0_requirements(root)
    import torch
    from pyvene import LowRankRotatedSpaceIntervention
    root = Path(root)
    verify_sources(root)
    required = {"model_config", "pairs", "device", "seed", "epochs", "batch_size", "learning_rate", "layer", "output"}
    if set(config) != required or config["epochs"] <= 0 or config["batch_size"] <= 0 or config["learning_rate"] <= 0:
        raise ValueError("Explicit positive timing-harness settings required")
    pairs = read_json(root/config["pairs"])
    if len(pairs) != gates["stimuli"]["das_train_pairs"]:
        raise Blocked("DEF-18 timing requires the prescribed 5,000 pilot pairs")
    for pair in pairs:
        if pair["recipient"]["split"] != "pilot" or pair["donor"]["split"] != "pilot":
            raise Blocked("Timing cannot access confirmatory or test prompts")
    device = config["device"]
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise Blocked("Timing requires the provisioned CUDA GPU")
    spec = load(root/config["model_config"], ModelConfig)
    if config["layer"] not in {spec.n_layers//2, (spec.n_layers-1)//2}:
        raise ValueError("DEF-18 requires a mid-layer timing site")
    model, tokenizer = load_model(spec, device)
    validate_labels(tokenizer, spec)
    model.requires_grad_(False).eval()
    encoded = [(tokenize(tokenizer, p["recipient"], spec), tokenize(tokenizer, p["donor"], spec)) for p in pairs]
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
        for epoch in range(config["epochs"]):
            for offset in range(0, len(encoded), config["batch_size"]):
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
                finally:
                    hook.remove()
                source.clear()
        torch.cuda.synchronize(device)
        seconds = time.monotonic()-started
        report = {"status": "TIMED", "model": spec.name, "revision": spec.revision,
                  "gpu": torch.cuda.get_device_name(device), "seconds_per_fit": seconds,
                  "peak_memory_bytes": torch.cuda.max_memory_allocated(device), "steps": steps,
                  "pairs_per_second": len(pairs)*config["epochs"]/seconds,
                  "config_sha256": digest(config), "pairs_sha256": digest(pairs),
                  "retained_artifacts": ["timing", "memory", "provenance"],
                  "a100_hours_per_fit": seconds/3600 if "A100" in torch.cuda.get_device_name(device) else None}
        write_json(root/config["output"], report)
        return report
    finally:
        # No serialization of targets, residual vectors, rotations or optimizer state.
        del optimizer, instrument, model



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
                or torch.version.cuda != "13.0" or config["dependency_lock"] is None):
            raise Blocked("B300 fixture requires CUDA 13.0, capability 10.3 and the pinned dependencies")
        lock = (root/config["dependency_lock"]).resolve()
        if not lock.is_relative_to(root) or not lock.is_file():
            raise Blocked("Target-resolved dependency lock is required")
        requirements = dict(line.split("==", 1) for line in lock.read_text().splitlines()
                            if line and not line.startswith("#"))
        if requirements.get("torch") != torch.__version__ or requirements.get("pyvene") != version("pyvene"):
            raise Blocked("The target lock does not match the smoke-test runtime")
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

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

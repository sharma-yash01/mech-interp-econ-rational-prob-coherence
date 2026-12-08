# Wiring: Provides device validation, synchronization and memory checks to CPU/MPS/CUDA
# collection and apparatus preflight. Called by econ_interp.shared.ce_diagnostic, econ_interp.shared.collection, among other
# consumers.
"""Device operations shared by CPU, native Apple Silicon and single-GPU CUDA.

Importing this module does not import Torch or probe hardware. Discovery and
operator checks run only when the user invokes collection/preflight.
"""
import importlib.metadata
import os
import platform

from econ_interp.shared.guards import Blocked


def inspect_runtime(device, precision):
    import torch
    import psutil
    kind = torch.device(device).type
    if precision not in {"float32", "float16", "bfloat16"}:
        raise Blocked("Unsupported compute precision")
    if kind == "mps":
        if platform.machine() != "arm64":
            raise Blocked("MPS collection requires native arm64 Python")
        if not torch.backends.mps.is_available():
            raise Blocked("MPS is unavailable in this interpreter/runtime")
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            raise Blocked("Disable silent MPS CPU fallback before collection")
    elif kind == "cuda":
        if not torch.cuda.is_available():
            raise Blocked("CUDA is unavailable")
        if precision == "bfloat16":
            with torch.cuda.device(device):
                if not torch.cuda.is_bf16_supported():
                    raise Blocked("Selected CUDA device does not support bf16")
    elif kind != "cpu":
        raise Blocked("Unsupported runtime device")
    props = torch.cuda.get_device_properties(device) if kind == "cuda" else None
    versions = {name: importlib.metadata.version(name) for name in
                ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors", "pyarrow", "psutil")}
    identity = {"device": device, "precision": precision, "system": platform.system(),
                "os_release": platform.release(), "machine": platform.machine(),
                "python": platform.python_version(), "packages": versions,
                "cuda_runtime": torch.version.cuda,
                "gpu": props.name if props else None,
                "vram_bytes": props.total_memory if props else None,
                "ram_bytes": psutil.virtual_memory().total,
                "mps_environment": {key: os.environ.get(key) for key in
                    ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH",
                     "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO")}}
    if kind == "mps" and float(os.environ.get("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "1.7")) <= 0:
        raise Blocked("Do not disable the MPS allocator memory limit")
    # Actual requested dtype on the actual device; no automatic cast or fallback.
    try:
        x = torch.ones((2, 2), device=device, dtype=getattr(torch, precision))
        y = x @ x
        if not bool(torch.isfinite(y).all()):
            raise RuntimeError("Nonfinite dtype smoke check")
        synchronize(device)
        del x, y
    except (RuntimeError, TypeError) as exc:
        raise Blocked(f"Requested device/dtype operator is unsupported: {exc}") from exc
    return identity


def synchronize(device):
    import torch
    kind = torch.device(device).type
    if kind == "cuda":
        torch.cuda.synchronize(device)
    elif kind == "mps":
        torch.mps.synchronize()


def reset_peak(device):
    import torch
    if torch.device(device).type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def memory(device):
    import torch
    import psutil
    kind = torch.device(device).type
    result = {"host_rss_bytes": psutil.Process().memory_info().rss,
              "host_available_bytes": psutil.virtual_memory().available,
              "device_allocated_bytes": None, "device_reserved_bytes": None,
              "peak_device_allocated_bytes": None}
    if kind == "cuda":
        result.update(device_allocated_bytes=torch.cuda.memory_allocated(device),
                      device_reserved_bytes=torch.cuda.memory_reserved(device),
                      peak_device_allocated_bytes=torch.cuda.max_memory_allocated(device))
    elif kind == "mps":
        result.update(device_allocated_bytes=torch.mps.current_allocated_memory(),
                      device_reserved_bytes=torch.mps.driver_allocated_memory())
    return result


def require_headroom(device, minimum_free_bytes):
    import torch
    available = memory(device)["host_available_bytes"]
    if torch.device(device).type == "cuda":
        available = min(available, torch.cuda.mem_get_info(device)[0])
    if available < minimum_free_bytes:
        raise Blocked(f"Available memory {available} is below configured headroom {minimum_free_bytes}")

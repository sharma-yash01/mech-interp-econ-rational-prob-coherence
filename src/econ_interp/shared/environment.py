# Wiring: Checks installed versions and runtime capabilities for Stage 0 environment evidence;
# consumed by lock/setup commands. Called by econ_interp.stage0.runner.
"""User-invoked environment verification. Never installs dependencies."""
from pathlib import Path
import importlib.metadata
import platform
import subprocess
import sys
from econ_interp.shared.io import atomic_bytes, file_hash, write_json
from econ_interp.shared.guards import Blocked


def lock(root, *, platform_name=None, output=None, requirements_path=None):
    root = Path(root)
    if platform_name not in {None,"macos-arm64","linux-nvidia","cpu"}:
        raise Blocked("Unknown dependency platform")
    if platform_name=="macos-arm64" and (platform.system()!="Darwin" or platform.machine()!="arm64"):
        raise Blocked("macOS arm64 locks must be resolved on native Apple Silicon")
    if platform_name=="linux-nvidia" and platform.system()!="Linux":
        raise Blocked("Linux NVIDIA locks must be resolved on Linux")
    target=root/(output or (f"requirements/{platform_name}.lock" if platform_name else "requirements.lock"))
    direct=root/(requirements_path or "requirements.in")
    if platform_name and target.resolve()==(root/"requirements.lock").resolve():
        raise Blocked("Platform locks must not overwrite the legacy study lock")
    report_path=root/(f"reports/environment_lock/{platform_name}.json" if platform_name else "reports/environment_lock.json")
    if sys.prefix == sys.base_prefix:
        raise Blocked("Create and activate an isolated venv before locking")
    config = Path(sys.prefix)/"pyvenv.cfg"
    if not config.exists() or "include-system-site-packages = true" in config.read_text().lower():
        raise Blocked("Use a venv without system site packages")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True)
    required = [line.strip() for line in direct.read_text().splitlines()
                if line.strip() and not line.startswith("#")]
    for line in required:
        name, expected = line.split("==")
        if importlib.metadata.version(name) != expected:
            raise Blocked(f"Installed {name} does not match the declared direct requirement")
    entries = []
    for distribution in importlib.metadata.distributions():
        name = distribution.metadata["Name"]
        if name.lower().replace("_", "-") == "vllm":
            raise Blocked("vLLM must not share this collection environment")
        if name == "mech-interp-econ-rational-prob-coherence":
            continue
        entries.append(f"{name}=={distribution.version}")
    if len(entries) != len(set(entries)):
        raise Blocked("Duplicate installed distributions")
    import torch
    import transformers
    if platform_name is None:
        import pyvene
    if platform_name=="linux-nvidia" and not torch.cuda.is_available():
        raise Blocked("Resolve the NVIDIA runtime lock on a host exposing CUDA")
    data = f"# Resolved environment for {platform_name or 'legacy-study'}; apparatus acceptance is separate.\n"+"\n".join(sorted(entries, key=str.lower))+"\n"
    atomic_bytes(target, data.encode())
    report = {"status": "RESOLVED", "python": platform.python_version(), "platform": platform.platform(),
              "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
              "target_platform":platform_name,"lock_path":str(target),
              "requirements_sha256": file_hash(target),
              "direct_requirements_sha256": file_hash(direct),
              "gpu_validated": False}
    write_json(report_path, report)
    return report

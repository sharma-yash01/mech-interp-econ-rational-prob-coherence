# Wiring: Calculates and logs residual-cache size before archive construction; refuses
# insufficient local capacity. Called by econ_interp.shared.components, econ_interp.shared.recording.
from pathlib import Path
import shutil
from econ_interp.shared.io import digest, write_json


def estimate(lengths, boundaries, width, shard_bytes, metadata_bytes, temporary_bytes, io_bytes_per_second, *, dtype="bfloat16"):
    if dtype not in {"float32", "float16", "bfloat16"}:
        raise ValueError("Unsupported residual storage dtype")
    bytes_per_value = 4 if dtype == "float32" else 2
    if not lengths or any(n<=0 for n in lengths) or not boundaries or width<=0 or shard_bytes<width*bytes_per_value:
        raise ValueError("Invalid archive dimensions or shard bound")
    if metadata_bytes<0 or temporary_bytes<shard_bytes or io_bytes_per_second<=0:
        raise ValueError("Explicit metadata, temporary space and I/O estimate required")
    residual=sum(lengths)*len(boundaries)*width*bytes_per_value
    return {"sequence_lengths":lengths,"boundaries":boundaries,"width":width,"dtype":dtype,"bytes_per_value":bytes_per_value,"total_nonpadding_tokens":sum(lengths),"shard_bytes":shard_bytes,"residual_bytes":residual,"metadata_bytes":metadata_bytes,"temporary_bytes":temporary_bytes,"required_bytes":residual+metadata_bytes+temporary_bytes,"estimated_write_seconds":(residual+metadata_bytes)/io_bytes_per_second}


def authorize(output, report):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    report={**report,"available_bytes":shutil.disk_usage(output).free}
    report["estimate_sha256"]=digest(report)
    print("Residual cache estimate:",report,flush=True)
    write_json(output/"cache_estimate.json",report)
    if report["available_bytes"]<report["required_bytes"]:
        raise OSError("Insufficient disk for complete residual archive")
    return report

"""Full-job tensor sizing before disposable preflight forwards.

The archive writer subsequently checks exact replay metadata and shard overhead.
This check includes every requested trajectory, not just the preflight samples.
"""
from collections import Counter
import math
from pathlib import Path
import shutil

from y1.guards import Blocked
from y1.io import write_json


def check_capacity(output, report_path, lengths, model, config, run, *, extra_bytes=0):
    from y1.components import sites, shape
    from y1.models.registry import boundaries

    counts = Counter(lengths)
    if not counts or any(n <= 0 for n in counts):
        raise ValueError('Capture budget requires positive trajectory lengths')
    settings = run.recording
    size = 4 if settings.storage_dtype == 'float32' else 2
    tensor_bytes = chunks = 0
    selected = sites(config, settings.components) if run.capture == 'components' else boundaries(
        config.architecture, config.n_layers, config.layer_module_path)
    for length, count in counts.items():
        for site in selected:
            elements = math.prod(shape(site, length, model, config)) if run.capture == 'components' else length * config.d_model
            tensor_bytes += count * elements * size
            chunks += count * math.ceil(elements * size / settings.shard_bytes)
    # Conservative planning allowance for rendered text, offsets, masks and JSON
    # indices. Exact serialized metadata is checked by each archive session.
    overhead = sum(n*c for n,c in counts.items()) * 4096 + chunks * 4096 + settings.metadata_bytes + extra_bytes
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'kind': 'full_job_capture_capacity', 'capture': run.capture,
        'components': settings.components, 'trajectories': settings.trajectories,
        'trajectory_count': sum(counts.values()),
        'total_tokens': sum(n*c for n,c in counts.items()),
        'tensor_bytes': tensor_bytes, 'metadata_allowance_bytes': overhead,
        'temporary_bytes': settings.temporary_bytes,
        'required_bytes': tensor_bytes + overhead + settings.temporary_bytes,
        'available_bytes': shutil.disk_usage(output.parent).free,
        'output_path': str(output),
        'io_bytes_per_second_assumption': settings.io_bytes_per_second,
        'estimated_write_seconds': (tensor_bytes + overhead) / settings.io_bytes_per_second,
    }
    report['status'] = 'CAPACITY_VERIFIED' if report['required_bytes'] <= report['available_bytes'] else 'INSUFFICIENT_DISK'
    print('Full-job capture capacity:', report, flush=True)
    write_json(report_path, report)
    if report['required_bytes'] > report['available_bytes']:
        raise Blocked('Insufficient disk for full capture job; see '+str(report_path))
    return report

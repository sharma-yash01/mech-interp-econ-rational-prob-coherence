# Wiring: Sizes all configured trajectories before collection/preflight; combines adapter shapes
# with local/S3 capacity reservations. Called by y1.collection, y1.storage_estimate.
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


def check_capacity(output, report_path, lengths, model, config, run, *, extra_bytes=0, planning=False):
    from y1.components import sites, shape
    from y1.models.registry import boundaries

    counts = Counter(lengths)
    if not counts or any(n <= 0 for n in counts):
        raise ValueError('Capture budget requires positive trajectory lengths')
    settings = run.recording
    size = 4 if settings.storage_dtype == 'float32' else 2
    tensor_bytes = chunks = 0
    components = {}
    from y1.storage import chunk_count
    selected = sites(config, settings.components, consolidated=run.storage is not None) if run.capture == 'components' else boundaries(
        config.architecture, config.n_layers, config.layer_module_path)
    for length, count in counts.items():
        for site in selected:
            elements = math.prod(shape(site, length, model, config)) if run.capture == 'components' else length * config.d_model
            tensor_bytes += count * elements * size
            component=getattr(site,"component","residual")
            components[component]=components.get(component,0)+count*elements*size
            dims=shape(site,length,model,config) if run.capture=='components' else [1,length,config.d_model]
            axis=2 if getattr(site,'selector','').startswith('interface_') or getattr(site,'selector','')=='attention' else 1
            chunks += count * chunk_count(dims,axis,settings.shard_bytes,size,run.storage)
    if run.storage and run.capture=='components' and 'heads' in settings.components:
        tensor_bytes += config.n_layers*config.d_model*config.n_heads*config.head_dim*(4 if run.precision=='float32' else 2)
        tensor_bytes += sum(n*c for n,c in counts.items())*config.n_layers*config.n_heads*config.head_dim*size
        chunks += config.n_layers*config.n_heads + sum(counts.values())*config.n_layers*config.n_heads
    # Conservative planning allowance for rendered text, offsets, masks and JSON
    # indices. Exact serialized metadata is checked by each archive session.
    overhead = sum(n*c for n,c in counts.items()) * 4096 + chunks * (16384 if run.storage else 4096) + settings.metadata_bytes + extra_bytes
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        'kind': 'full_job_capture_capacity', 'capture': run.capture,
        'components': settings.components, 'trajectories': settings.trajectories,
        'trajectory_count': sum(counts.values()),
        'total_tokens': sum(n*c for n,c in counts.items()),
        'tensor_bytes': tensor_bytes, 'per_component_logical_bytes':components, 'metadata_allowance_bytes': overhead,
        'temporary_bytes': settings.temporary_bytes,
        'required_bytes': tensor_bytes + overhead + settings.temporary_bytes,
        'available_bytes': shutil.disk_usage(output.parent).free,
        'output_path': str(output),
        'io_bytes_per_second_assumption': settings.io_bytes_per_second,
        'estimated_write_seconds': (tensor_bytes + overhead) / settings.io_bytes_per_second,
    }
    from y1.storage import storage_budget
    report=storage_budget(report,run.storage,metadata_bytes=overhead,temporary_bytes=settings.temporary_bytes)
    report['status'] = 'CAPACITY_VERIFIED' if report['required_bytes'] <= report['available_bytes'] else 'INSUFFICIENT_DISK'
    print('Full-job capture capacity:', report, flush=True)
    write_json(report_path, report)
    if not planning and report['required_bytes'] > report['available_bytes']:
        raise Blocked('Insufficient disk for full capture job; see '+str(report_path))
    from y1.storage import reserve_remote
    if not planning: reserve_remote(output,report,run.storage)
    return report

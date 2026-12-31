"""D76 pack layout and exact-size planning independent of the transport."""
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
import json
from math import prod
import os
from pathlib import Path
import re
import struct
import tarfile
import tempfile
import time

import numpy as np
from safetensors import safe_open
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, file_hash, read_json, sync_directory, write_json
from econ_mechanistic.stage1.capture_stats import (ATTENTION_GROUPS, POSITION_TYPES, QUALITY,
                                                    InvalidCapture, Moments, PromptStats, saved_positions)


VERSION = 'step6_d76_v1'
DTYPES = {'BF16': (torch.bfloat16, 2), 'F32': (torch.float32, 4),
          'F64': (torch.float64, 8), 'I64': (torch.int64, 8)}
SPLITS = ('train', 'validation')
PROMPT_FIELDS = ('id', 'prompt_id', 'problem_id', 'cluster_id', 'split', 'option_a', 'option_b',
                 'labels', 'label_ids', 'listing_order', 'template', 'input_ids', 'sites',
                 'answer_position', 'exploratory_sites')
SECRET = re.compile(rb'[\w.+%-]+@[\w.-]+\.[a-zA-Z]{2,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|'
                    rb'-----BEGIN [A-Z ]*PRIVATE KEY-----|'
                    rb'(?i:(?:aws_secret_access_key|aws_session_token|secretaccesskey)\s*["\x27]?\s*[:=])|'
                    rb'arn:aws[a-z-]*:(?:sns|iam|sts|kms):[^:\s]*:[0-9]{12}:')


def scan(raw, forbidden=(), *, binary=False):
    if (not binary and SECRET.search(raw)) or any(value and value.encode() in raw for value in forbidden):
        raise Blocked('Private value found in a Step 6 pack')


def tensor_bytes(spec):
    dtype, shape = spec
    return DTYPES[dtype][1]*prod(shape)


def layout(specs):
    # Safetensors wire format: little-endian header length, padded JSON, contiguous uncompressed bytes.
    # Known before the forward pass, so the same layout gives the estimate and the actual offsets.
    entries, offset = {}, 0
    for name, spec in specs.items():
        dtype, shape = spec
        end = offset+tensor_bytes(spec)
        entries[name] = {'dtype': dtype, 'shape': list(shape), 'data_offsets': [offset, end]}
        offset = end
    header = canonical(entries)
    header += b' ' * (-len(header) % 8)
    if len(header) > 100_000_000:
        raise Blocked('Step 6 pack header exceeds the safetensors limit')
    return struct.pack('<Q', len(header))+header, entries, 8+len(header)+offset


def write_tensors(path, specs, tensors):
    header, entries, size = layout(specs)
    if specs.keys() != tensors.keys():
        raise Blocked('Packed tensors differ from the size estimate')
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(header)
            for name, (dtype, shape) in specs.items():
                value = tensors[name]
                if value.dtype != DTYPES[dtype][0] or tuple(value.shape) != shape or value.device.type != 'cpu':
                    raise Blocked(f'Unexpected packed tensor shape or dtype: {name}')
                raw = value.contiguous().view(torch.uint8).numpy()
                out.write(memoryview(raw).cast('B'))
            out.flush()
            os.fsync(out.fileno())
            os.replace(tmp, path)
            sync_directory(path.parent)
        finally:
            tmp.unlink(missing_ok=True)
    return {'file': path.name, 'size_bytes': size, 'sha256': file_hash(path)}, entries, len(header)


def moment_specs(shape):
    base = (len(shape.outputs), len(POSITION_TYPES))
    dimensions = (*base, shape.width)
    return {'count': ('I64', base), 'mean': ('F64', dimensions), 'variance': ('F64', dimensions)}


@dataclass(frozen=True)
class Pack:
    name: str
    split: str
    rows: tuple
    specs: Mapping
    residual_bytes: int
    size_bytes: int


def plan_packs(rows, shape, *, target_bytes, scope, attention):
    """Keep prompts intact and use one model and split per pack. Bytes include the tensor header."""
    if type(target_bytes) is not int or target_bytes <= 0:
        raise ValueError('Pack size must be a positive byte count')
    if not rows or len({row['id'] for row in rows}) != len(rows):
        raise Blocked('Packed capture requires unique, nonempty prompt IDs')
    groups = defaultdict(list)
    for row in rows:
        if row['split'] not in SPLITS:
            raise Blocked('Packed capture accepts only development prompts')
        groups[row['split']].append(row)
    result = []
    for split in SPLITS:
        pending, specs = [], moment_specs(shape)
        raw_bytes = sum(tensor_bytes(spec) for spec in specs.values())

        def finish():
            name = f'exploratory-{split}-{len(result):05d}'
            size = layout(specs)[2]
            residual = sum(tensor_bytes(spec) for key, spec in specs.items() if key.endswith('/residual'))
            result.append(Pack(name, split, tuple(pending), specs, residual, size))

        for row in groups[split]:
            positions, _ = saved_positions(row, scope)
            shapes = shape.tensors(len(row['input_ids']), len(positions), attention)
            size = sum(tensor_bytes(spec) for spec in shapes.values())
            proposed = {f'{len(pending)}/{key}': spec for key, spec in shapes.items()}
            # Fast path with headroom for small header entries. Check the exact layout near the limit.
            if raw_bytes+size+256*(len(specs)+len(proposed)) > target_bytes:
                if layout({**specs, **proposed})[2] > target_bytes:
                    if not pending:
                        raise Blocked('One complete prompt and its batch stats exceed the pack size')
                    finish()
                    pending, specs = [], moment_specs(shape)
                    raw_bytes = sum(tensor_bytes(spec) for spec in specs.values())
                    proposed = {f'0/{key}': spec for key, spec in shapes.items()}
                    if layout({**specs, **proposed})[2] > target_bytes:
                        raise Blocked('One complete prompt and its batch stats exceed the pack size')
            pending.append(row)
            specs.update(proposed)
            raw_bytes += size
        if pending:
            finish()
    return result


def local_moments_bytes(pack):
    return layout({key: spec for key, spec in pack.specs.items() if '/' not in key})[2]


def estimate(packs):
    return {'kind': VERSION, 'analysis': 'exploratory', 'packs': len(packs),
            'packed_tensor_bytes': sum(pack.size_bytes for pack in packs),
            'local_moments_bytes': sum(local_moments_bytes(pack) for pack in packs),
            'residual_bytes': sum(pack.residual_bytes for pack in packs),
            'maximum_pack_bytes': max(pack.size_bytes for pack in packs),
            'splits': {split: {'packs': sum(p.split == split for p in packs),
                               'prompts': sum(len(p.rows) for p in packs if p.split == split),
                               'packed_tensor_bytes': sum(p.size_bytes for p in packs if p.split == split)}
                       for split in SPLITS}}


def capture_pack(output, pack, shape, kernel, *, scope, attention, run_sha256, forbidden=(), before_prompt=None):
    output.mkdir(parents=True, exist_ok=True)
    if any(row['split'] != pack.split for row in pack.rows):
        raise Blocked('Packed capture cannot mix splits')
    kernel.check(pack.rows)
    begin = time.perf_counter()
    device = next(kernel.model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    stats, moments, tensors, prompts = [], Moments(shape), {}, []
    for idx, row in enumerate(pack.rows):
        if before_prompt is not None:
            before_prompt()
        capture = PromptStats(row, shape, scope)
        try:
            measured, choice = capture.measure(kernel, attention=attention)
        except InvalidCapture as exc:
            write_json(output/'exploratory-nonfinite.json', {'analysis': 'exploratory', 'prompt_id': exc.prompt_id,
                       'boundary': exc.boundary, 'quality': exc.quality, 'run_sha256': run_sha256})
            raise
        tensors.update({f'{idx}/{key}': value for key, value in measured.items()})
        stats.append((measured['residual'], capture.positions, capture.roles))
        prompt = {key: row[key] for key in PROMPT_FIELDS if key in row}
        prompts.append({**prompt, 'tensor_prefix': str(idx), 'positions': capture.positions,
                        'position_types': capture.roles, 'choice': choice})
    scan(canonical(prompts), forbidden)
    moments.summarize(stats)
    tensors.update(moments.tensors())
    summary, _, _ = write_tensors(output/(pack.name+'.moments.safetensors'), moment_specs(shape), moments.tensors())
    ref, entries, offset = write_tensors(output/(pack.name+'.safetensors'), pack.specs, tensors)
    capture_seconds = time.perf_counter()-begin
    value = {'format': VERSION, 'analysis': 'exploratory', 'model_revision': kernel.revision,
             'run_sha256': run_sha256, 'split': pack.split, 'payload': ref, 'moments': summary, 'prompts': prompts,
             'boundaries': [b.name for b in shape.boundaries], 'layers': list(shape.outputs),
             'position_type_order': POSITION_TYPES, 'quality_order': QUALITY, 'attention_group_order': ATTENTION_GROUPS,
             'tensor_entries': entries, 'data_offset_bytes': offset,
             'performance': {'seconds': capture_seconds, 'prompts_per_second': len(prompts)/capture_seconds,
                             'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device)
                             if device.type == 'cuda' else None}}
    path = output/(pack.name+'.index.json')
    write_json(path, value)
    return read_json(path)


def verify_index(index, *, expected_run=None):
    if (index['format'] != VERSION or index['split'] not in SPLITS or not index['prompts']
            or any(row['split'] != index['split'] for row in index['prompts'])
            or (expected_run is not None and index['run_sha256'] != expected_run)):
        raise Blocked('Wrong packed archive format, split or run')
    if Path(index['payload']['file']).name != index['payload']['file']:
        raise Blocked('Packed payload must be adjacent to the index')


def verify_payload(path, index):
    ref = index['payload']
    if path.stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
        raise Blocked('Packed payload failed size or SHA-256 verification')
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        if size+8 != index['data_offset_bytes'] or size > 100_000_000:
            raise Blocked('Packed payload differs from its indexed layout')
        if json.loads(stream.read(size)) != index['tensor_entries']:
            raise Blocked('Packed payload differs from its indexed tensors')


def read_features(path, index, requests, *, payload_verified=False):
    """Return pooled requests keyed by (boundary, prompt ID, site position tuple)."""
    verify_index(index)
    if not payload_verified:
        verify_payload(path, index)
    prompts = {row['id']: row for row in index['prompts']}
    layers = {layer: i for i, layer in enumerate(index['layers'])}
    result = {}
    with safe_open(path, framework='pt', device='cpu') as archive:
        for request in requests:
            boundary, prompt_id, wanted = request
            row = prompts[prompt_id]
            if not wanted or not set(wanted) <= set(row['positions']):
                raise Blocked('Requested site is absent from the packed archive')
            indices = [row['positions'].index(i) for i in wanted]
            lo, hi = min(indices), max(indices)
            slab = archive.get_slice(row['tensor_prefix']+'/residual')[layers[boundary], lo:hi+1, :]
            result[request] = np.stack([slab[i-lo].float().numpy() for i in indices]).mean(axis=0)
    return result


def merge_stats(output, sources, shape, *, sidecars=False, destination=None):
    """Read the small batch moments and combine them into separate split summaries."""
    merged = defaultdict(lambda: Moments(shape))
    for path, index in sources:
        verify_index(index)
        if sidecars:
            path = output/index['moments']['file']
            if path.stat().st_size != index['moments']['size_bytes'] or file_hash(path) != index['moments']['sha256']:
                raise Blocked('Pack moments changed before closing')
        else:
            verify_payload(path, index)
        with safe_open(path, framework='pt', device='cpu') as archive:
            merged[index['split']].add(*(archive.get_tensor(field) for field in ('count', 'mean', 'variance')))
    return {split: write_tensors((destination or output)/f'exploratory-{split}-moments.safetensors',
                                 moment_specs(shape), moments.tensors())[0] for split, moments in merged.items()}


def make_tarpack(path, entries, *, forbidden=()):
    """Only explicit members supplied by the context/closing builders are allowed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.partial-', delete=False) as stream:
        tmp = Path(stream.name)
        try:
            with tarfile.open(fileobj=stream, mode='w') as pack:
                for name, source in sorted(entries.items()):
                    if (not name or name.startswith('/') or '..' in Path(name).parts
                            or not isinstance(source, (bytes, Path))):
                        raise ValueError('Invalid archive member')
                    raw = source if isinstance(source, bytes) else source.read_bytes()
                    scan(name.encode(), forbidden)
                    scan(raw, forbidden, binary=name.endswith('.safetensors'))
                    member = tarfile.TarInfo(name)
                    member.mode, member.size = 0o600, len(raw)
                    pack.addfile(member, BytesIO(raw))
            stream.flush()
            os.fsync(stream.fileno())
            if path.exists():
                if file_hash(path) != file_hash(tmp):
                    raise Blocked('Existing context or closing pack differs from the sealed contents')
            else:
                os.replace(tmp, path)
                sync_directory(path.parent)
        finally:
            tmp.unlink(missing_ok=True)
    sha = file_hash(path)
    checksum = path.with_name(path.name+'.sha256')
    from econ_interp.shared.io import atomic_bytes
    atomic_bytes(checksum, f'{sha}  {path.name}\n'.encode())
    return {'file': path.name, 'size_bytes': path.stat().st_size, 'sha256': sha}

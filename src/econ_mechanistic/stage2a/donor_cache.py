"""Sealed, split- and site-specific clean donor states for Step 7."""

import fcntl
from pathlib import Path
from shutil import disk_usage
from time import perf_counter

from safetensors import safe_open
from safetensors.torch import save
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes, digest, file_hash, read_json
from econ_mechanistic.shared.interventions import positions
from econ_mechanistic.stage2a.step7 import immutable_json


class DonorCache:
    def __init__(self, directory, kernel, site, rows, *, width, tokenizer_revision, provenance):
        rows = {digest(row): row for row in rows}
        if not rows or len({row['split'] for row in rows.values()}) != 1 or any(
                row['split'] not in {'fixture', 'train', 'validation'} for row in rows.values()):
            raise Blocked('A Step 7 donor cache requires exactly one development split')
        kernel.check(rows.values())
        parameter = next(kernel.model.parameters())
        self.device = parameter.device
        self.dtype = parameter.dtype
        shapes = {key: [1, len(positions(row, site.role)), width] for key, row in rows.items()}
        if any(shape[1] == 0 for shape in shapes.values()):
            raise Blocked('Cannot cache an empty donor site')
        declaration = {'revision': kernel.revision, 'site': vars(site), 'shapes': shapes,
                       'split': next(iter(rows.values()))['split'], 'precision': str(self.dtype),
                       'tokenizer_revision': tokenizer_revision, 'provenance': provenance}
        self.identity = digest(declaration)
        self.path = Path(directory)/self.identity
        self.path.mkdir(parents=True, exist_ok=True)
        self.index = {}
        self.capture_seconds = 0.
        estimate = sum(shape[1]*width*parameter.element_size() for shape in shapes.values())
        with (self.path/'.lock').open('a') as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            immutable_json(self.path/'estimate.json', {**declaration, 'tensor_bytes': estimate})
            print(f'Step 7 donor cache {self.identity}: {estimate} tensor bytes', flush=True)
            keys = sorted(rows)
            for i in range(0, len(keys), 128):
                members = keys[i:i+128]
                data = self.path/f'{i//128:06d}.safetensors'
                receipt = data.with_suffix('.json')
                if receipt.exists():
                    expected = {'identity': self.identity, 'keys': members, 'sha256': file_hash(data)}
                    if read_json(receipt) != expected:
                        raise Blocked('Changed Step 7 donor shard')
                else:
                    shard_bytes = sum(shapes[key][1]*width*parameter.element_size() for key in members)
                    if disk_usage(self.path).free < shard_bytes + 256*len(members) + 4096:
                        raise Blocked('Insufficient disk for the next Step 7 donor shard')
                    start = perf_counter()
                    tensors = {}
                    for key in members:
                        value = kernel.capture(rows[key], site).detach().to('cpu').contiguous()
                        if list(value.shape) != shapes[key] or value.dtype != self.dtype or not torch.isfinite(value).all():
                            raise Blocked('Invalid cached donor shape, precision or values')
                        tensors[key] = value
                    atomic_bytes(data, save(tensors))
                    immutable_json(receipt, {'identity': self.identity, 'keys': members, 'sha256': file_hash(data)})
                    self.capture_seconds += perf_counter()-start
                self.index.update({key: data for key in members})
        self.reopened = self.capture_seconds == 0

    def __call__(self, row):
        key = digest(row)
        if key not in self.index:
            raise Blocked('Donor is outside the verified cache inventory')
        with safe_open(self.index[key], framework='pt', device='cpu') as pack:
            return pack.get_tensor(key).to(self.device)

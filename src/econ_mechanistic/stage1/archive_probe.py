"""Archive and replay the encoded development rows used by Step 6."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from econ_interp.shared.cache.cache import Archive, Capture, read_slice, verify_record
from econ_interp.shared.cache.estimate import authorize, estimate
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, digest, file_hash, write_json
from econ_interp.shared.reports.review import _publish
from econ_interp.shared.storage import chunk_count, single_writer, storage_budget
from econ_interp.shared.storage_async import AsyncObjectWriter, options, queue_file, reserve_capture
from econ_mechanistic.shared.interventions import positions
from econ_mechanistic.stage1.probes import fit_probe


def archive(kernel, root, output, rows, boundaries, storage, *, storage_policy=None):
    with single_writer(Path(output)/'capture.lock'):
        return _archive(kernel, root, output, rows, boundaries, storage, storage_policy)


def _archive(kernel, root, output, rows, boundaries, storage, storage_policy):
    kernel.check(rows)
    if not rows or len({r['id'] for r in rows}) != len(rows):
        raise Blocked('Probe capture requires unique authorized prompts')
    sizes = [len(row['input_ids']) for row in rows]
    raw = estimate(sizes, [item.name for item in boundaries], kernel.model.config.hidden_size, **storage)
    if storage_policy is not None:
        print('Step 6 raw archive bytes:', raw['required_bytes'], flush=True)
        write_json(output/'raw-cache-estimate.json', raw)
    report = authorize(output, storage_budget(raw, storage_policy, metadata_bytes=storage['metadata_bytes'],
                                              temporary_bytes=storage['temporary_bytes']))
    identity = {'model_revision': kernel.revision, 'rows_sha256': digest(rows),
                'tokenizer_revision': rows[0].get('tokenizer_revision'),
                'trajectories': [{'id': r['id'], 'length': size, 'candidate_id': r.get('candidate_id'),
                                  'intervention_id': r.get('intervention_id')} for r, size in zip(rows, sizes)]}
    if storage_policy is not None:
        identity['run_identity'] = digest([str(output.relative_to(root)), identity['rows_sha256']])
    writer = Archive(output, identity, report, study_root=root, fixture=kernel.fixture, storage=storage_policy,
                     asynchronous=bool(storage_policy and storage_policy.remote))
    remote = writer.objects if writer.asynchronous else None
    device = next(kernel.model.parameters()).device
    pipeline = None
    capture_writer = writer
    if remote is not None and device.type == 'cuda':
        from econ_interp.shared.capture_pipeline import CopyPipeline

        pipeline = CopyPipeline(device, report['temporary_bytes'], workers=1, workspace_copies=2)
        def stage(boundary, tensor):
            pipeline.submit([tensor.detach()], lambda copies: writer.write(boundary, copies[0]))
        capture_writer = SimpleNamespace(write=stage)
    records = {}
    try:
        for row, size in zip(rows, sizes):
            record = writer.store.get(row['id'])
            if record is None:
                shape = (1, size, report['width'])
                if remote is None:
                    context = nullcontext()
                else:
                    shards = chunk_count(shape, 1, report['shard_bytes'], report['bytes_per_value'], storage_policy)
                    overhead = options()['object_overhead_bytes']
                    required = len(boundaries)*(size*report['width']*report['bytes_per_value']+shards*overhead)
                    required += len(canonical(row))+len(boundaries)*shards*overhead+overhead
                    context = reserve_capture(remote.ledger, storage_policy, required)
                with context as reservation:
                    if remote is not None:
                        remote.reservation_id = reservation
                    writer.begin(row)
                    try:
                        with torch.no_grad(), Capture(kernel.model, boundaries, capture_writer):
                            choice = kernel.readout(kernel.forward(row), row)
                    finally:
                        if pipeline is not None:
                            pipeline.drain()
                    record = writer.finish({name: float(value) for name, value in choice.items()})
            verify_record(output, record)
            if remote is not None:
                path = writer.store.path(row['id'])
                queue_file(remote.ledger, storage_policy, path, f'{storage_policy.prefix}/trajectories/{path.name}')
            records[row['id']] = record
        if remote is not None:
            for name in ('records/identity.json', 'storage.json'):
                queue_file(remote.ledger, storage_policy, output/name, f'{storage_policy.prefix}/metadata/{name}')
            remote.drain()
    finally:
        if pipeline is not None:
            pipeline.close()
    index = {str(writer.store.path(row['id']).relative_to(output)): file_hash(writer.store.path(row['id']))
             for row in rows}
    return records, report, index


def features(output, records, rows, boundary, role, *, transfers=None):
    vectors = []
    def downloaded(size):
        transfers['objects'] += 1
        transfers['bytes'] += size

    for row in rows:
        wanted = positions(row, role)
        parts = {p: value.float().numpy() for indices, chunk in
                 read_slice(output, records[row['id']], boundary, min(wanted), max(wanted)+1,
                            on_download=downloaded if transfers is not None else None)
                 for p, value in zip(indices, chunk) if p in wanted}
        if set(parts) != set(wanted):
            raise Blocked('Missing archived site positions')
        vectors.append(np.stack([parts[p] for p in wanted]).mean(axis=0))
    return np.stack(vectors)


def archive_span_features(root, output, rows, values, storage_policy):
    """Publish the pooled span feature matrix separately from the full residual archive."""
    output.mkdir(parents=True, exist_ok=True)
    with single_writer(output/'capture.lock'):
        writer = AsyncObjectWriter(output, storage_policy, digest(['span-features', str(output.relative_to(root))]),
                                   study_root=root)
        chunks = {}
        for group, matrix in zip(rows, values):
            width = matrix.shape[-1]*matrix.dtype.itemsize
            count = min(storage_policy.chunk_tokens, (storage_policy.max_object_bytes-4096)//width)
            if not count:
                raise Blocked('A pooled span feature row exceeds the object limit')
            split = group[0]['split']
            records = []
            for offset in range(0, len(group), count):
                tensor = torch.from_numpy(np.ascontiguousarray(matrix[offset:offset+count]))
                with reserve_capture(writer.ledger, storage_policy, tensor.numel()*tensor.element_size()+4096) as slot:
                    writer.reservation_id = slot
                    records.append({'ids': [r['id'] for r in group[offset:offset+count]], **writer.tensor(tensor, 'span')})
            chunks[split] = records
        index = output/'span-features.json'
        _publish(index, canonical({'kind': 'pooled_span_features', 'chunks': chunks})+b'\n')
        object_ref = queue_file(writer.ledger, storage_policy, index, f'{storage_policy.prefix}/span-features.json')
        writer.drain()
        return object_ref


def array_identity(array):
    contiguous = np.ascontiguousarray(array)
    return array.shape, array.dtype.str, array.strides, sha256(memoryview(contiguous).cast('B')).hexdigest()


class BaselineFits:
    """Keep exact reference diagnostics for one model run."""

    def __init__(self):
        self.results = {}
        self.hits = 0

    def fit(self, key, *args):
        if key in self.results:
            self.hits += 1
        else:
            self.results[key] = fit_probe(*args)[1]
        return self.results[key]


def analyze(train, validation, site_features, layer1, settings, *, seed, baseline_fits=None, baseline_view=None):
    """Compare readouts on disjoint dependency clusters and a fixed cluster control."""
    groups, valid_groups = ([r['cluster_id'] for r in bucket] for bucket in (train, validation))
    parsed = tuple(np.asarray([r['parsed_numbers'] for r in bucket]) for bucket in (train, validation))
    nuisance = tuple(np.column_stack(values) for values in zip(parsed, layer1))
    joint = tuple(np.column_stack(values) for values in zip(nuisance, site_features))
    baselines = {'parsed_numbers': parsed, 'layer_1': layer1, 'joint_baselines': nuisance}
    designs = {'site': site_features, **baselines, 'site_plus_baselines': joint}
    if baseline_fits is not None:
        observations = [[(r['id'], r['cluster_id']) for r in bucket] for bucket in (train, validation)]
        context = digest([observations, settings, 'sklearn-standard-scaler-ridge-r2-v1'])
        identities = {tag: tuple(map(array_identity, matrices)) for tag, matrices in baselines.items()}
    rng = np.random.default_rng(seed)

    def permute_clusters(group_ids):
        blocks = {}
        for i, name in enumerate(group_ids):
            blocks.setdefault(name, []).append(i)
        sizes = {len(indices) for indices in blocks.values()}
        result = np.arange(len(group_ids))
        for size in sorted(sizes):
            names = sorted(k for k, indices in blocks.items() if len(indices) == size)
            if len(names) < 2:
                raise Blocked('Cluster control requires exchangeable same-size blocks')
            for target, donor in zip(names, rng.permutation(names)):
                result[blocks[target]] = blocks[donor]
        return result

    train_perm, validation_perm = permute_clusters(groups), permute_clusters(valid_groups)
    diagnostics = {}
    dissociation = np.asarray([r.get('dissociation', False) for r in validation], dtype=bool)
    for name in sorted(train[0]['targets']):
        y, vy = (np.asarray([r['targets'][name] for r in bucket]) for bucket in (train, validation))
        fits = {}
        if baseline_fits is not None:
            target = (name, array_identity(y), array_identity(vy))
        for tag, (x, vx) in designs.items():
            args = (x, y, groups, vx, vy, valid_groups, settings)
            if baseline_fits is not None and tag in baselines:
                view = None if tag == 'parsed_numbers' else baseline_view
                fits[tag] = baseline_fits.fit((tag, context, view, identities[tag], target), *args)
            else:
                _, fits[tag] = fit_probe(*args)
        _, control = fit_probe(site_features[0], y[train_perm], groups, site_features[1],
                               vy[validation_perm], valid_groups, settings)
        residual = vy[dissociation]-np.asarray(fits['joint_baselines']['validation_predictions'])[dissociation]
        full = vy[dissociation]-np.asarray(fits['site_plus_baselines']['validation_predictions'])[dissociation]
        error = float(residual@residual)
        diagnostics[name] = {**fits, 'cluster_control': control,
                             'selectivity_r2': fits['site']['validation_r2']-control['validation_r2'],
                             'partial_r2': 1-float(full@full)/error if error else None,
                             'dissociation_n': int(dissociation.sum()),
                             'dissociation_clusters': len(set(np.asarray(valid_groups)[dissociation]))}
    return {'interpretation': 'correlational', 'train_n': len(train), 'validation_n': len(validation),
            'train_clusters': len(set(groups)), 'validation_clusters': len(set(valid_groups)), 'targets': diagnostics}

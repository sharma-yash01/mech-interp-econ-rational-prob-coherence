"""Bounded tar volumes of sealed packs, indexes, and retained feature shards."""

from contextlib import contextmanager
from pathlib import Path
from shutil import copyfileobj, disk_usage
import tarfile
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import perf_counter

from safetensors.torch import save
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import atomic_bytes, canonical, digest, file_hash, read_json, sync_directory, write_json
from econ_mechanistic.stage1.packed_archive import local_moments_bytes, read_features, verify_index, verify_payload


def member_name(name):
    return isinstance(name, str) and bool(name) and Path(name).name == name and name not in {'.', '..'}


def tar_bound(sizes):
    # PAX adds at most one short metadata record for the names we generate.
    return sum(((size+511)//512)*512 + 1536 for size in sizes) + 10240


def seal(path, members, scope, *, max_bytes):
    path = Path(path)
    if any(not member_name(name) or name == 'manifest.json' for name in members):
        raise Blocked('Unsafe archive member name')
    manifest = {'scope': scope, 'members': {name: {'bytes': source.stat().st_size, 'sha256': file_hash(source)}
                                          for name, source in sorted(members.items())}}
    body = canonical(manifest)+b'\n'
    estimate = tar_bound([len(body), *(r['bytes'] for r in manifest['members'].values())])
    for stale in path.parent.glob(f'.partial-{path.name}-*'):
        stale.unlink()
    if estimate > max_bytes or estimate > disk_usage(path.parent).free:
        raise Blocked('Archive exceeds its reserved tar capacity')
    with NamedTemporaryFile(dir=path.parent, prefix=f'.partial-{path.name}-', delete=False) as temp:
        temporary = Path(temp.name)
    try:
        from io import BytesIO
        import os

        with temporary.open('wb') as stream:
            with tarfile.open(fileobj=stream, mode='w') as archive:
                index = tarfile.TarInfo('manifest.json')
                index.size = len(body)
                archive.addfile(index, BytesIO(body))
                for name, entry in manifest['members'].items():
                    info = tarfile.TarInfo(name)
                    info.size = entry['bytes']
                    with members[name].open('rb') as src:
                        archive.addfile(info, src)
            stream.flush()
            os.fsync(stream.fileno())
        actual = {'file': path.name, 'size_bytes': temporary.stat().st_size, 'sha256': file_hash(temporary)}
        if path.exists() and file_hash(path) != actual['sha256']:
            raise Blocked('Changed archive must use a new identity')
        if not path.exists():
            temporary.replace(path)
            sync_directory(path.parent)
        atomic_bytes(path.with_suffix('.tar.sha256'), f'{actual["sha256"]}  {path.name}\n'.encode())
        return {'archive': actual, 'manifest': manifest}
    finally:
        temporary.unlink(missing_ok=True)


def verify_archive(path, seal_record, destination=None, *, selected=None):
    ref, manifest = seal_record['archive'], seal_record['manifest']
    if path.stat().st_size != ref['size_bytes'] or file_hash(path) != ref['sha256']:
        raise Blocked('Restored archive checksum differs')
    entries = manifest['members']
    if any(not member_name(name) or name == 'manifest.json' for name in entries):
        raise Blocked('Unsafe restore manifest')
    selected = set(entries) if selected is None else set(selected)
    if selected - entries.keys():
        raise Blocked('Missing requested archive members')
    seen = set()
    import hashlib
    with tarfile.open(path, 'r:') as archive:
        for entry in archive:
            if not entry.isfile() or entry.name in seen:
                raise Blocked('Duplicate or non-file archive member')
            seen.add(entry.name)
            with archive.extractfile(entry) as source:
                if entry.name == 'manifest.json':
                    expected = canonical(manifest)+b'\n'
                    if entry.size != len(expected) or source.read() != expected:
                        raise Blocked('Restored internal manifest differs')
                    continue
                expected = entries.get(entry.name)
                if expected is None or entry.size != expected['bytes']:
                    raise Blocked('Unexpected archive member or size')
                if destination is not None and entry.name in selected:
                    restored = destination/entry.name
                    with restored.open('xb') as out:
                        copyfileobj(source, out, length=1024*1024)
                    actual = file_hash(restored)
                else:
                    checksum = hashlib.sha256()
                    for block in iter(lambda: source.read(1024*1024), b''):
                        checksum.update(block)
                    actual = checksum.hexdigest()
                if actual != expected['sha256']:
                    raise Blocked('Restored archive member checksum differs')
    if seen != entries.keys() | {'manifest.json'}:
        raise Blocked('Restored archive membership differs')


@contextmanager
def restore(output, batch, remote, *, selected=None):
    declaration = batch['sealed']
    ref = declaration['archive']
    members = declaration['manifest']['members']
    if (not member_name(ref['file']) or any(ref[key] != batch['ref'][key] for key in ('size_bytes', 'sha256'))):
        raise Blocked('Archive receipt differs from the sealed batch')
    items = members.keys() if selected is None else selected
    if set(items) - members.keys():
        raise Blocked('Missing requested archive members')
    extra = getattr(getattr(remote, 'policy', None), 'reserve_bytes', 0)
    if disk_usage(output).free < ref['size_bytes'] + sum(members[key]['bytes'] for key in items) + extra:
        raise Blocked('Insufficient disk for the archive and requested restored members')
    with TemporaryDirectory(dir=output, prefix='.restore-batch-') as temporary:
        restored = Path(temporary)
        archive = restored/ref['file']
        remote.get(batch['ref'], archive)
        verify_archive(archive, batch['sealed'], restored, selected=selected)
        yield restored


def _groups(plans, cap, feature_bytes):
    groups, current, used = [], [], 0
    for pack in plans:
        size = pack.size_bytes + local_moments_bytes(pack) + (len(pack.rows)+1)*32768
        size += sum(feature_bytes.get(r['id'], 0) for r in pack.rows)
        if size > cap:
            raise Blocked('Bounded archive storage cannot hold one complete pack and its work space')
        if current and used+size > cap:
            groups.append((current, used))
            current, used = [], 0
        current.append(pack)
        used += size
    if current:
        groups.append((current, used))
    return groups


def run_batches(output, plans, shape, ledger, policy, run_sha, checksummed, *, capture, requests,
                remote, reserve, enqueue):
    """Keep pack and tar copies until the archive and its receipt have verified."""
    plan_path = output/'exploratory-batch-plan.json'
    if plan_path.exists():
        cap = read_json(plan_path)['cap']
    else:
        # Reserve the source packs, tarball, and temporary feature output together.
        free = disk_usage(output).free - policy.reserve_bytes
        cap = min(policy.max_object_bytes - 10240, min(free, policy.spool_bytes)//2 - 10240)
    feature_bytes = {}
    for prompt, keys in requests.items():
        # retained features are float32, as supplied to the probe matrix
        feature_bytes[prompt] = sum(len(key[2])*shape.width*4 + 256 for key in keys)
    groups = _groups(plans, cap, feature_bytes)
    schedule = {'analysis': 'exploratory', 'run_sha256': run_sha, 'cap': cap,
                'groups': [[p.name for p in group] for group, _ in groups],
                'features_sha256': digest({key: sorted(value) for key, value in requests.items()})}
    from econ_interp.shared.reports.review import _publish
    _publish(plan_path, canonical(schedule)+b'\n')
    print(f'Step 6 archive batch estimate: {len(groups)} tarballs, up to {cap} member bytes each', flush=True)
    batches = []
    for i, (group, bound) in enumerate(groups):
        name = f'exploratory-batch-{i:06d}'
        metadata = output/(name+'.batch.json')
        tar_path = output/(name+'.tar')
        if metadata.exists():
            batch = read_json(metadata)
            if batch['sealed']['manifest']['scope'] != [run_sha, schedule['groups'][i]]:
                raise Blocked('Existing archive batch has a different run or inventory')
            remote.verify(batch['ref'])
            remote.verify(batch['checksum'])
            remote.verify(batch['receipt'])
        else:
            records = []
            scratch = output/(name+'.working')
            scratch.mkdir(exist_ok=True)
            round_start = perf_counter()
            with reserve(output, ledger, policy, tar_bound([bound]) + bound):
                features = {}
                members = {}
                retained = {}
                for pack in group:
                    idx = output/(pack.name+'.index.json')
                    value = read_json(idx) if idx.exists() else capture(pack)
                    verify_index(value, expected_run=run_sha)
                    if [row['id'] for row in value['prompts']] != [row['id'] for row in pack.rows]:
                        raise Blocked('Archive batch pack membership changed')
                    payload = output/value['payload']['file']
                    moments = output/value['moments']['file']
                    verify_payload(payload, value)
                    keys = [key for row in value['prompts'] for key in requests.get(row['id'], ())]
                    if keys:
                        features.update({digest(key): torch.as_tensor(val.copy()) for key, val in
                                         read_features(payload, value, keys).items()})
                    records.append({'index': idx.name, 'payload': payload.name, 'moments': moments.name})
                    members.update({p.name: p for p in (idx, payload, moments)})
                if features:
                    feature = output/(name+'.features.safetensors')
                    atomic_bytes(feature, save(features))
                    members[feature.name] = feature
                    retained = {'file': feature.name, 'keys': sorted(features), 'sha256': file_hash(feature)}
                pack_seconds = perf_counter()-round_start
                at = perf_counter()
                sealed = seal(tar_path, members, [run_sha, schedule['groups'][i]],
                              max_bytes=min(tar_bound([bound]), policy.max_object_bytes))
                tar_seconds = perf_counter()-at
                at = perf_counter()
                ref = enqueue(ledger, policy, tar_path)
                checksum = enqueue(ledger, policy, tar_path.with_suffix('.tar.sha256'))
            ledger.wait(scope=output)
            batch = {'sealed': sealed, 'ref': ref, 'checksum': checksum, 'packs': records, 'features': retained}
            internal = scratch/(name+'.receipt.json')
            _publish(internal, canonical(batch)+b'\n')
            receipt = enqueue(ledger, policy, internal)
            ledger.wait(scope=output)
            batch.update(receipt=receipt)
            for published in (ref, checksum, receipt):
                remote.verify(published)
            _publish(metadata, canonical(batch)+b'\n')
            write_json(output/(name+'.timing.json'), {'pack_and_feature_seconds': pack_seconds, 'tar_seconds': tar_seconds,
                       'upload_seconds': perf_counter()-at,
                       'working_high_water_bytes': sealed['archive']['size_bytes'] + sum(
                           item['bytes'] for item in sealed['manifest']['members'].values())})
        for record in batch['packs']:
            payload = output/record['payload']
            if payload.exists():
                if file_hash(payload) != batch['sealed']['manifest']['members'][payload.name]['sha256']:
                    raise Blocked('Refusing eviction of changed archive member')
                payload.unlink()
        if tar_path.exists():
            if file_hash(tar_path) != batch['sealed']['archive']['sha256']:
                raise Blocked('Refusing eviction of changed archive')
            tar_path.unlink()
        checksummed.extend(batch[key] for key in ('ref', 'checksum', 'receipt'))
        batches.append(batch)
    return batches

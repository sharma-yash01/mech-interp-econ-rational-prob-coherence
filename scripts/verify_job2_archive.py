#!/usr/bin/env python3
"""Verify a Job 2 archive or download a seeded sample of trajectory shards."""
import argparse
import json
from pathlib import Path
from random import Random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))

from econ_interp.shared.cache.cache import verify_record
from econ_interp.shared.guards import Blocked
from econ_interp.shared.intact import entries
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.storage import materialized_object
from econ_interp.stage0.freeze import safe_path


def verify(run, *, sample_download=None):
    run = Path(run).resolve()
    index = read_json(safe_path(run, 'archive-index.json'))
    archive = (run/index['archive_directory']).resolve()
    if index.get('fixture') is not False or not archive.is_relative_to(run) or not index['records']:
        raise Blocked('Expected a complete model-specific Job 2 archive index')
    if file_hash(safe_path(archive, 'records/identity.json')) != index['archive_identity_sha256']:
        raise Blocked('Restored archive identity differs')
    if index.get('storage_sha256') and file_hash(safe_path(archive, 'storage.json')) != index['storage_sha256']:
        raise Blocked('Restored archive storage identity differs')
    paths = sorted(index['records'])
    transfers = {'objects': 0, 'bytes': 0}
    if sample_download is not None:
        if sample_download < 1:
            raise ValueError('Sample size must be positive')
        paths = Random(0).sample(paths, min(sample_download, len(paths)))

    def downloaded(size):
        transfers['objects'] += 1
        transfers['bytes'] += size

    for path in paths:
        record_path = safe_path(archive, path)
        if file_hash(record_path) != index['records'][path]:
            raise Blocked(f'Restored record differs: {path}')
        record = read_json(record_path)
        if record['sha256'] != digest(record['record']):
            raise Blocked('Restored record failed internal integrity checks')
        verify_record(archive, record['record'])
        if sample_download is not None:
            for ref in entries(record['record']):
                with materialized_object(archive, ref, on_download=downloaded):
                    pass
    result = {'status': 'ARCHIVE_VERIFIED', 'model': index['model'], 'revision': index['revision'],
              'records': len(paths), 'archive_index_sha256': file_hash(run/'archive-index.json')}
    if sample_download is not None:
        result.update(status='ARCHIVE_SAMPLE_VERIFIED', download=transfers)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--sample-download', type=int, metavar='RECORDS')
    args = parser.parse_args()
    value = verify(args.run, sample_download=args.sample_download)
    if args.receipt:
        write_json(args.receipt, value)
    print(json.dumps(value, indent=2))

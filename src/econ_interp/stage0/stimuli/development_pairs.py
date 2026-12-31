"""A design-only projection of the pair archive for split-safe Step 7 intake."""

from pathlib import Path

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, read_parquet, write_json, write_parquet


def view_paths(source):
    return source.with_name('development-pairs.json'), source.with_name('development-pairs.parquet')


def eligible(pair):
    split = pair['recipient']['split']
    return (split == 'train' and pair['cell'] == 'das') or (
        split == 'validation' and pair['cell'] in (1, 2, 3, 4))


def publish_view(source, model, *, rows=None):
    """Project formal design rows at construction, or backfill an existing design archive."""
    source = Path(source)
    manifest, data = view_paths(source)
    source_hash = file_hash(source)
    development = [p for p in (read_parquet(source) if rows is None else rows) if eligible(p)]
    if not development:
        raise Blocked('Step 7 development view has no eligible formal pairs')
    if manifest.exists():
        old = read_json(manifest)
        if (old != _binding(model, source_hash, data, len(development))
                or list(read_parquet(data)) != development):
            raise Blocked('Existing Step 7 development view differs from the formal pair archive')
        return manifest
    write_parquet(data, development)
    write_json(manifest, _binding(model, source_hash, data, len(development)))
    return manifest


def _binding(model, source_hash, data, count):
    return {'schema_version': 1, 'model': model, 'formal_pairs_sha256': source_hash,
            'file': data.name, 'sha256': file_hash(data), 'count': count}


def verify_view(source, model, *, source_hash):
    manifest, data = view_paths(source)
    record = read_json(manifest)
    if (data.resolve() != data or manifest.resolve() != manifest
            or type(record.get('count')) is not int or record['count'] < 1
            or record != _binding(model, source_hash, data, record['count'])):
        raise Blocked('Unverified Step 7 development pair view')
    return manifest, data, record


def load_view(data, record, assignments):
    rows = list(read_parquet(data))
    if (len(rows) != record['count'] or len({r['id'] for r in rows}) != len(rows)
            or any(not eligible(p) or assignments.get(p['recipient']['problem_id']) != p['recipient']['split']
                   or assignments.get(p['donor_problem_id']) != p['recipient']['split'] for p in rows)):
        raise Blocked('Development pair view contains an invalid or unauthorized split or cell')
    return rows

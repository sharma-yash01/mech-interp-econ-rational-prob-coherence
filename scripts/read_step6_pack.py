#!/usr/bin/env python3
"""Read or verify a Step 6 safetensors batch from its adjacent index."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

from safetensors import safe_open


def verify(path, index):
    with path.open('rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
        if sha != index['payload']['sha256'] or stream.tell() != index['payload']['size_bytes']:
            raise ValueError('Pack checksum or size differs from its index')
        stream.seek(0)
        header_length, = struct.unpack('<Q', stream.read(8))
        if header_length+8 != index['data_offset_bytes'] or header_length > 100_000_000:
            raise ValueError('Invalid pack header size')
        if json.loads(stream.read(header_length)) != index['tensor_entries']:
            raise ValueError('Pack tensor offsets differ from the index')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index', type=Path)
    parser.add_argument('--prompt', help='Prompt ID for a single layer read')
    parser.add_argument('--layer', type=int, default=0)
    parser.add_argument('--compare-index', type=Path, help='Verify a restored copy against another index')
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    name = index['payload']['file']
    if Path(name).name != name or index['format'] != 'step6_d76_v1':
        raise ValueError('Expected a single D76 payload adjacent to the index')
    data = args.index.with_name(name)
    verify(data, index)
    if args.compare_index is not None and json.loads(args.compare_index.read_text()) != index:
        raise ValueError('Restored index differs from the capture index')
    result = {'verified': True, 'sha256': index['payload']['sha256'], 'split': index['split'],
              'prompts': len(index['prompts'])}
    if args.prompt is not None:
        row = next(r for r in index['prompts'] if r['id'] == args.prompt)
        layer = index['layers'].index(f'layer.{args.layer}.output')
        with safe_open(data, framework='pt', device='cpu') as archive:
            matrix = archive.get_slice(row['tensor_prefix']+'/residual')[layer, :, :]
        result.update({'prompt': args.prompt, 'positions': row['positions'], 'shape': list(matrix.shape),
                       'dtype': str(matrix.dtype)})
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

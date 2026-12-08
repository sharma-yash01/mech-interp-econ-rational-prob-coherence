"""Direct, one-file tensor captures and shared legacy archive traversal."""
import math


def entries(record):
    if record.get('representation') == 'intact_tensor_v1':
        if 'chunks' in record or any('recipe' in t or t.get('representation') != 'intact_tensor_v1' for t in record.get('tensors', [])):
            raise ValueError('Intact archives cannot contain chunks or reconstruction recipes')
        return record.get('tensors', [])
    return record.get('chunks', [])


def enabled(policy):
    return policy is not None and policy.representation == 'intact_tensor_v1'


def check_shape(shape, dtype_bytes, policy):
    size = math.prod(shape)*dtype_bytes
    if size+4096 > policy.max_object_bytes:
        raise ValueError('Intact tensor exceeds bounded single-object limit; splitting is forbidden')
    return size


def write(archive, boundary, tensor, key):
    from dataclasses import asdict
    value = tensor.detach().to('cpu').contiguous()
    dtype = str(value.dtype).removeprefix('torch.')
    if dtype != archive.estimate['dtype']:
        raise ValueError('Intact tensor storage must preserve compute dtype')
    check_shape(value.shape, value.element_size(), archive.objects.policy)
    ref = archive.objects.tensor(value, key)
    archive.entries.append({**ref, 'boundary':asdict(boundary), 'shape':list(value.shape),
        'dtype':dtype, 'compute_dtype':dtype, 'tensor_key':key, 'representation':'intact_tensor_v1'})

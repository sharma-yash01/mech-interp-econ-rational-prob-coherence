"""Twenty-prompt attention timing and receipt-backed restore check."""
import time

import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, file_hash, read_json
from econ_interp.shared.reports.review import _publish
from econ_mechanistic.stage1.capture_stats import PromptStats
from econ_mechanistic.stage1.packed_archive import estimate, plan_packs
from econ_mechanistic.stage1.packed_capture import restore


def attention_timing(output, rows, shape, kernel, settings, *, identity_sha256):
    run = output/'exploratory-attention-timing.json'
    if run.exists():
        value = read_json(run)
        if value['run_sha256'] != identity_sha256:
            raise Blocked('Attention timing belongs to a different Step 6 run')
        return value
    kernel.check(rows)
    scope = settings['scope']
    budgets = {str(enabled).lower(): estimate(plan_packs(rows, shape, target_bytes=settings['target_bytes'],
                                                        scope=scope, attention=enabled))
               for enabled in (False, True)}
    print('Step 6 smoke archive estimates', canonical(budgets).decode(), flush=True)
    _publish(output/'exploratory-attention-timing-estimate.json', canonical(budgets)+b'\n')
    device = next(kernel.model.parameters()).device

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    totals = {False: 0., True: 0.}
    for enabled in totals:
        PromptStats(rows[0], shape, scope).measure(kernel, attention=enabled)
    sync()
    for index, row in enumerate(rows):
        for enabled in (bool(index % 2), not bool(index % 2)):
            start = time.perf_counter()
            PromptStats(row, shape, scope).measure(kernel, attention=enabled)
            sync()
            totals[enabled] += time.perf_counter()-start
    overhead = totals[True]/totals[False]-1
    limit = settings['attention_smoke']['maximum_overhead']
    value = {'analysis': 'exploratory', 'run_sha256': identity_sha256, 'prompt_count': len(rows),
             'without_attention_seconds': totals[False], 'with_attention_seconds': totals[True],
             'attention_overhead': overhead, 'maximum_overhead': limit, 'include_attention': overhead <= limit}
    _publish(run, canonical(value)+b'\n')
    return value


def restore_check(output, capture, ledger, policy, remote):
    """Require eviction, fetch the verified versions, and compare all bytes to their indexes."""
    if 'batches' in capture:
        from econ_mechanistic.stage1.archive_batches import restore as restore_batch
        from econ_mechanistic.stage1.packed_archive import verify_payload

        rows, size = 0, 0
        start = time.perf_counter()
        for batch in capture['batches']:
            remote.verify(batch['receipt'])
            remote.verify(batch['checksum'])
            with restore_batch(output, batch, remote) as restored:
                for pack in batch['packs']:
                    payload = pack['payload']
                    if (output/payload).exists() or file_hash(restored/pack['index']) != file_hash(output/pack['index']):
                        raise Blocked('Archive smoke requires byte-identical indexes and verified eviction')
                    index = read_json(restored/pack['index'])
                    verify_payload(restored/payload, index)
                    rows += len(index['prompts'])
                    size += index['payload']['size_bytes']
        if rows != capture['records'] or not capture['batches']:
            raise Blocked('Restored archive batch inventory differs from capture')
        result = {'analysis': 'exploratory', 'status': 'RESTORE_MATCH', 'prompts': rows,
                  'batches': len(capture['batches']), 'verified_tensor_bytes': size,
                  'run_sha256': capture['run_sha256']}
        _publish(output/'exploratory-restore-check.json', canonical(result)+b'\n')
        print(f'Verified archive restore seconds: {time.perf_counter()-start:.3f}', flush=True)
        return result
    refs = {ref['key'].rsplit('/', 1)[-1]: ref for ref in capture['objects']}
    rows, batches, size = 0, 0, 0
    for name, ref in refs.items():
        if not name.endswith('.index.json'):
            continue
        index_path = output/name
        index = read_json(index_path)
        payload = refs[index['payload']['file']]
        record = ledger.lookup(policy, payload)
        if (record is None or record['state'] != 'LOCAL_EVICTABLE'
                or (output/index['payload']['file']).exists()):
            raise Blocked('Smoke check requires verified eviction before restore')
        with restore(output, payload, index, remote) as downloaded:
            remote_index = downloaded.with_name(name)
            remote.get(ref, remote_index)
            if remote_index.read_bytes() != index_path.read_bytes():
                raise Blocked('Restored packed index differs from the captured index')
        rows += len(index['prompts'])
        batches += 1
        size += payload['size_bytes']
    if rows != capture['records'] or not batches:
        raise Blocked('Restored smoke inventory differs from capture')
    result = {'analysis': 'exploratory', 'status': 'RESTORE_MATCH', 'prompts': rows, 'batches': batches,
              'verified_tensor_bytes': size, 'run_sha256': capture['run_sha256']}
    _publish(output/'exploratory-restore-check.json', canonical(result)+b'\n')
    return result

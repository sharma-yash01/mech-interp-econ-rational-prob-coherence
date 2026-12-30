"""Development prompt metadata and fixed context/closing pack inventories."""
from pathlib import Path
import re

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import canonical, file_hash, read_parquet
from econ_interp.stage0.freeze import safe_path
from econ_mechanistic.stage1.packed_archive import make_tarpack, scan


DECISIONS = (
    'USER-2026-12-27-job2-scope-and-rules.yaml',
    'USER-2026-12-27-step4-cells-and-ev-branch.yaml',
    'USER-2026-12-28-tiers-and-exploratory-sites.yaml',
    'USER-2026-12-29-job2-before-freeze.yaml',
    'USER-2026-12-29-pair-supply-and-c7-continuation.yaml',
    'USER-2026-12-29-packed-step6.yaml',
)
JOB1_GATES = ('C2.valid_mass', 'C2.family', 'C2.coherence', 'C2.certainty', 'C2.utility_gate',
              'C2.mixture', 'C3', 'C3.confounds', 'C7')
STEP45_FILES = ('step04.json', 'step05.json', 'exploratory-sites.json',
                'step04-exploratory-sites.json', 'step04-exploratory-fixed-chance.json', 'exploratory-continuation.json')
HEX_SHA = re.compile(r'[0-9a-f]{64}')


def enrich_rows(rows, collected):
    """Join the original Job 1 prompt and choice readout to the already bound probe rows."""
    result = []
    for row in rows:
        if row['split'] not in {'train', 'validation'}:
            raise Blocked('Context pack accepts only development prompts')
        original = collected[row['id']]
        prompt, encoding = original['prompt'], original['encoding']
        if (original['split'] != row['split'] or encoding['input_ids'] != row['input_ids']
                or prompt['problem_id'] != row['problem_id'] or encoding['sites'] != row['sites']):
            raise Blocked('Saved Job 1 encoding differs from the Step 6 design')
        indices = [prompt['label_roles'].index(role) for role in ('a', 'b')]
        if [encoding['label_ids'][i] for i in indices] != row['label_ids']:
            raise Blocked('Saved Job 1 label IDs differ from the Step 6 design')
        a_start = row['body_start']+prompt['spans']['a']['line'][0]
        instruction_end = row['body_start']+len(prompt['body'].removesuffix('\nAnswer:').rstrip())
        before_a = [i for i, (lo, hi) in enumerate(row['offsets']) if lo < hi <= a_start]
        after_body = [i for i, (lo, hi) in enumerate(row['offsets']) if lo < instruction_end <= hi]
        if not before_a or not after_body:
            raise Blocked('D63 exploratory sites must align to the encoded character offsets')
        readout = original.get('readout') or {}
        logits = readout.get('label_logits')
        result.append({
            **row, 'option_a': prompt['formal']['options'][indices[0]],
            'option_b': prompt['formal']['options'][indices[1]],
            'labels': [prompt['labels'][i] for i in indices], 'listing_order': prompt['listing_order'],
            'template': prompt['template'], 'job1_gap': logits[indices[0]]-logits[indices[1]] if logits else None,
            'exploratory_sites': {'before_a': before_a[-1], 'answer_instruction_end': after_body[-1],
                                  'a_last_number': row['sites']['a']['numbers'][-1],
                                  'b_final': row['sites']['b']['final']},
        })
    return result


def context_pack(path, root, *, model, identity, rows, positions, design, receipt, estimate, pilot_fit, code_root,
                 decisions=DECISIONS, gates=JOB1_GATES, forbidden=()):
    """Include only the named policy/evidence files and development-only prompt and target records."""
    if (len(rows) != len(positions) or not rows
            or any(row['split'] not in {'train', 'validation'} for row in rows)):
        raise Blocked('Context pack requires the marked development inventory')
    entries = {
        'exploratory-run.json': canonical(identity),
        'exploratory-design.json': canonical(design),
        'exploratory-packing-estimate.json': canonical(estimate),
        'exploratory-parity.json': canonical(receipt),
        'exploratory-development.jsonl': b''.join(canonical({**row, 'saved_positions': tokens})+b'\n'
                                                 for row, tokens in zip(rows, positions)),
        'read_step6_pack.py': safe_path(code_root, 'scripts/read_step6_pack.py'),
        'pilot-fit.json': safe_path(root, f'artifacts/job1/{model}/pilot-fit/selected.fit.json'),
        'fit.json': canonical(pilot_fit['development_fit']),
        'geometry-draws.json': canonical(pilot_fit['draws']),
        'pilot-uncertainty.jsonl': b''.join(canonical(draw)+b'\n' for draw in
                                         read_parquet(safe_path(root, f'artifacts/job1/{model}/pilot-fit/bootstrap_draws.parquet'))),
    }
    for name in ('gates.yaml', 'scientific-spec.yaml'):
        entries[f'config/{name}'] = safe_path(root, f'config/{name}')
    for name in decisions:
        repo = code_root if name == 'USER-2026-12-29-packed-step6.yaml' else root
        entries[f'decisions/{name}'] = safe_path(repo, f'decisions/{name}')
    if identity.get('steps45_binding'):
        from econ_mechanistic.shared.pre_freeze import CONTINUATION_AUTHORITY
        entries[f'decisions/{CONTINUATION_AUTHORITY.split("/")[-1]}'] = safe_path(root, CONTINUATION_AUTHORITY)
    for gate in gates:
        from econ_interp.stage0.gate_scope import resolve_report
        name, _ = resolve_report(root, f'reports/gates/{model}.{gate}.json')
        entries[f'reports/{gate}.json'] = safe_path(root, name)
    return make_tarpack(path, entries, forbidden=forbidden)


def closing_pack(path, *, upstream, probes, moments, logs, objects, forbidden=()):
    """Commit a complete inventory of the verified objects preceding this pack."""
    if not objects or any(not HEX_SHA.fullmatch(ref['sha256']) or ref['size_bytes'] <= 0 for ref in objects):
        raise Blocked('Closing archive requires a checksummed file inventory')
    entries = {'exploratory-inventory.json': canonical({'analysis': 'exploratory', 'objects': objects})}
    for name in STEP45_FILES:
        if name in upstream:
            entries[f'upstream/{name}'] = upstream[name]
    for name in ('exploratory-step06.json', 'exploratory-step06-binding.json'):
        if name in probes:
            entries[f'probe/{name}'] = probes[name]
    for split, summary in moments.items():
        if split not in {'train', 'validation'}:
            raise Blocked('Disallowed split in closing pack')
        entries[f'moments/exploratory-{split}-moments.safetensors'] = summary
    for action in ('capture', 'probe', 'upload'):
        if action in logs:
            entries[f'logs/exploratory-{action}.log'] = logs[action]
    return make_tarpack(path, entries, forbidden=forbidden)


def object_inventory(path, *, key, forbidden=()):
    scan(key.encode(), forbidden)
    path = Path(path)
    return {'key': key, 'sha256': file_hash(path), 'size_bytes': path.stat().st_size}

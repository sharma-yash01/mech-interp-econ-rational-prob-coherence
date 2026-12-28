"""Step 6 selection producers, bundle assembly, archive plan and restore check on fixtures.

The fixture is a synthetic development design: no study response, checkpoint or
test row is read. Responses never enter a selection, so none are simulated.
"""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import importlib.util
import shutil
import unittest

import numpy as np
import torch
import yaml

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.models.registry import boundaries
from econ_interp.shared.templates import render
from econ_interp.stage0.cohort_freeze import probe_design_bindings
from econ_interp.stage0.stimuli import probe_selections
from econ_interp.stage0.stimuli.label_swap import swap_labels
from econ_interp.stage0.stimuli.probe_inputs import prepare
from econ_mechanistic.shared.fixture_job2 import FixtureTokenizer
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.stage1 import archive_probe
from econ_mechanistic.stage1.study_probe import load_design


ROOT = Path(__file__).resolve().parents[1]
MODEL = 'fixture-qwen'
REVISION = 'f'*40
TEMPLATE = SimpleNamespace(prefix='Choose one gamble.', instruction='Answer with only the {label_kind} {labels}.',
                           few_shot='')
RENDER = SimpleNamespace(chat_template='instruct', leading_space=False)
SELECTED = 'rdu-contextual'
PRESENTATIONS = [('canonical', 'canonical', 'forward'), ('canonical', 'canonical', 'reverse'),
                 ('alternate', 'canonical', 'forward'), ('canonical', 'units', 'forward')]
STORAGE = {'shard_bytes': 64, 'metadata_bytes': 4096, 'temporary_bytes': 4096,
           'io_bytes_per_second': 1e6, 'dtype': 'bfloat16'}


def lottery(index):
    # Problems 0, 3, 6 and 9 put a 10% chance of $200 in option A (long shots).
    return (Lottery.two('1/10', 200, 0) if index % 3 == 0 else Lottery.two('1/2', 60+index, 10)).as_dict()


def recipe(job='artifacts/job1/'+MODEL):
    return {'model_config': 'config/models/fixture.yaml',
            'collections': [f'artifacts/job1-train-validation/{MODEL}/independent',
                            f'artifacts/label-swap/{MODEL}/train-validation-independent'],
            'split_manifest': f'artifacts/full-sweep-grid-v2/{MODEL}/pairs/splits.json',
            'analysis_clusters': job+'/analysis-clusters/clusters.json', 'pair_inputs': job+'/pair-inputs',
            'pilot_fit': job+'/pilot-fit', 'train_fit': job+'/train-fit',
            'selections_output': job+'/probe-selections', 'output': job+'/probe-inputs'}


def build_root(root, *, accepted=True, width=8, layers=2):
    """Isolated package root with a synthetic Job 1 development handoff."""
    for name in ('config/gates.yaml', 'config/scientific-spec.yaml'):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT/name, root/name)
    gates = parse_data((root/'config/gates.yaml').read_bytes())
    gates['bootstrap'] = {**gates['bootstrap'], 'gate_B': 40, 'descriptive_B': 10}
    (root/'config/gates.yaml').write_text(yaml.safe_dump(gates, sort_keys=False))
    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    policy['coverage']['models'].append(MODEL)
    if not accepted:
        policy['analysis']['job2']['pending_study_rules'].append('probe_profiles_and_number_geometry')
    (root/'config/scientific-spec.yaml').write_text(yaml.safe_dump(policy, sort_keys=False))
    model = parse_data((ROOT/'config/models/qwen2.5-1.5b-instruct.yaml').read_bytes())
    model.update(name=MODEL, revision=REVISION, tokenizer_revision=REVISION, n_layers=layers, d_model=width,
                 n_heads=2, head_dim=width//2, cache_layers=list(range(layers)))
    (root/'config/models').mkdir(parents=True, exist_ok=True)
    (root/'config/models/fixture.yaml').write_text(yaml.safe_dump(model, sort_keys=False))
    cfg = recipe()
    assignments, clusters, collected = {}, {}, ([], [])
    tokenizer = FixtureTokenizer()
    for index in range(12):
        problem = f'problem-{index:02d}'
        split = 'train' if index < 6 else 'validation'
        assignments[problem], clusters[problem] = split, 'cluster-'+problem
        formal = {'kind': 'choice', 'options': [lottery(index), Lottery.sure(30).as_dict()]}
        for template, frame, order in PRESENTATIONS:
            prompt = {**render(formal, TEMPLATE, frame, order), 'formal': formal, 'problem_id': problem,
                      'template': template, 'frame': frame, 'order': order, 'split': 'unassigned',
                      'family': 'gain', 'analysis': 'primary', 'item_index': 0,
                      'ledger_id': digest([problem, template, frame, order])}
            prompt['id'] = digest(prompt)
            for half, item in zip(collected, (prompt, swap_labels(prompt))):
                half.append({'id': 'c-'+item['id'], 'split': split, 'prompt': item,
                             'encoding': tokenize(tokenizer, item, RENDER, assistant_prefill=None)})
    for directory, rows in zip(cfg['collections'], collected):
        sha = write_parquet(root/directory/'scores.parquet', rows)
        write_json(root/directory/'complete.json', {'status': 'PASS', 'results_sha256': {'scores.parquet': sha},
                   'model': {'name': MODEL, 'revision': REVISION, 'tokenizer_revision': REVISION}})
    write_json(root/cfg['split_manifest'], {'assignments': assignments})
    write_json(root/cfg['analysis_clusters'], clusters)
    params = {'alpha': .62, 'gamma': .71, 'position': .1, 'label': .2, 'scale': 1.}
    spec = {'id': SELECTED, 'family': 'rdu', 'noise': {'kind': 'contextual'}, 'excluded_prompt_ids': []}
    pilot = {'id': SELECTED, 'spec': spec, 'params': params, 'fit_splits': ['pilot']}
    draws = [{'id': f'{SELECTED}:bootstrap:{i}', 'params': {**params, 'alpha': .5+.006*i, 'gamma': .6+.004*i},
              'sample_sha256': str(i), 'seed': 1} for i in range(40)]
    intervals = {k: np.quantile([d['params'][k] for d in draws], [.025, .975]).tolist() for k in params}
    selection = {'selected_id': SELECTED, 'best_by_family': {'rdu': SELECTED}, 'parameter_intervals': intervals}
    for directory, fit in ((cfg['pilot_fit'], pilot), (cfg['train_fit'], {**pilot, 'fit_splits': ['pilot', 'train']})):
        write_json(root/directory/'selection.json', selection)
        write_json(root/directory/'selected.fit.json', fit)
    write_parquet(root/cfg['pilot_fit']/'bootstrap_draws.parquet', draws)
    # Utility/EV disagreement rows from Job 1, including a train row that must not enter a mask.
    chosen = {'problem-00', 'problem-06', 'problem-07'}
    dissociation = [{'id': r['id'], 'split': r['split'], 'problem_id': r['prompt']['problem_id']}
                    for half in collected for r in half if r['prompt']['problem_id'] in chosen]
    pair_inputs = root/cfg['pair_inputs']
    write_json(pair_inputs/'dissociation.json', dissociation)
    write_json(pair_inputs/'inputs.json', {
        'status': 'INPUTS_CONSTRUCTED', 'model': MODEL, 'tokenizer_revision': REVISION,
        'files': {'dissociation.json': file_hash(pair_inputs/'dissociation.json')},
        'inputs_sha256': {'splits': file_hash(root/cfg['split_manifest']), 'fit': digest(pilot)}})
    return cfg, collected


def freeze(root, cfg):
    names = [*probe_design_bindings(root, MODEL), cfg['split_manifest']]
    write_json(root/'prereg/frozen.json', {'files': {name: file_hash(root/name) for name in names}})


def study_config(cfg):
    return {'probe': {'design': cfg['output']+'/probe-design.json', 'archive': STORAGE},
            'expansion_freeze': None, 'split_manifest': cfg['split_manifest'], 'device': 'cpu'}


class ProbeSelections(unittest.TestCase):
    def test_masks_intervals_draws_and_bundle_reach_the_step6_reader(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cfg, collected = build_root(root)
            result = probe_selections.selections(root, cfg)
            out = root/cfg['selections_output']
            masks = read_json(out/'masks.json')
            validation = {r['id']: r['prompt'] for half in collected for r in half if r['split'] == 'validation'}
            # Dissociation: only validation rows of the bound Job 1 set (problems 6 and 7), both halves.
            self.assertEqual({validation[i]['problem_id'] for i in masks['dissociation']}, {'problem-06', 'problem-07'})
            self.assertEqual(len(masks['dissociation']), 2*2*len(PRESENTATIONS))
            # Long shots: option A's high payoff has probability <= 0.2 (problems 6 and 9).
            self.assertEqual({validation[i]['problem_id'] for i in masks['longshot']}, {'problem-06', 'problem-09'})
            # Geometry: canonical template and frame, option A listed first, both label assignments.
            self.assertEqual(len(masks['geometry']), 6*2)
            self.assertTrue(all(validation[i]['template'] == 'canonical' and validation[i]['frame'] == 'canonical'
                                and validation[i]['listing_order'][0] == 'a' for i in masks['geometry']))
            self.assertEqual(result['counts']['geometry'], {'rows': 12, 'clusters': 6})
            draws = read_json(out/'geometry-draws.json')
            self.assertEqual(draws, [.5+.006*i for i in range(10)])
            intervals = read_json(out/'behavioral-intervals.json')
            self.assertEqual(set(intervals), {'curvature', 'weighting'})
            manifest = read_json(out/'probe-selections.json')
            self.assertEqual(manifest['outcomes_used'], 'none')
            self.assertEqual(manifest['outputs']['masks.json'], file_hash(out/'masks.json'))
            # Rerunning on identical inputs is idempotent.
            self.assertEqual(probe_selections.selections(root, cfg), result)

            written = prepare(root, probe_selections.inputs_config(cfg))
            self.assertEqual(written['rows'], 12*len(PRESENTATIONS)*2)
            rows = list(read_parquet(root/cfg['output']/'probe-inputs.parquet'))
            for row in rows:
                self.assertEqual(row['dissociation'], row['id'] in masks['dissociation'])
                self.assertEqual(row['longshot'], row['id'] in masks['longshot'])
                self.assertEqual(bool(row['geometry_payoffs']), row['id'] in masks['geometry'])
                self.assertEqual(row['tokenizer_revision'], REVISION)
                self.assertEqual(len(row['profile_values']['weighting']), 7)
            geometry = [p for r in rows for p in r['geometry_payoffs']]
            self.assertEqual({p['amount'] for p in geometry}, {0., 10., 200.} | {float(60+i) for i in range(6, 12) if i % 3})

            freeze(root, cfg)
            bundle = load_design(root, study_config(cfg), load(root/'config/models/fixture.yaml', ModelConfig),
                                 parse_data((root/'config/gates.yaml').read_bytes()))
            self.assertEqual((len(bundle['train']), len(bundle['validation'])), (48, 48))
            self.assertEqual(bundle['profiles'], {'curvature', 'weighting'})
            # Once a model freeze exists, the selections cannot be rebuilt.
            with self.assertRaisesRegex(Blocked, 'before finalizing'):
                probe_selections.selections(root, cfg)

    def test_pending_or_changed_rule_blocks_every_producer(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cfg, _ = build_root(root, accepted=False)
            for call in (lambda: probe_selections.selections(root, cfg),
                         lambda: prepare(root, probe_selections.inputs_config(cfg))):
                with self.assertRaisesRegex(Blocked, 'Record the Step 6'):
                    call()
        accepted = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
        self.assertNotIn('probe_profiles_and_number_geometry', accepted['analysis']['job2']['pending_study_rules'])
        self.assertEqual(probe_selections.rule(accepted)['longshot']['max_outcome_probability_max'], .2)
        for path, value in ((('geometry', 'label_assignments'), 'original'), (('longshot', 'option'), 'b'),
                            (('masks_split',), 'test'), (('geometry_draws', 'order'), 'seeded')):
            changed = deepcopy(accepted)
            target = changed['analysis']['job2']['probe_inputs']
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.assertRaises(Blocked):
                probe_selections.rule(changed)

    def test_bindings_refuse_changed_or_protected_inputs(self):
        def mutate_dissociation(root, cfg):
            path = root/cfg['pair_inputs']/'dissociation.json'
            write_json(path, read_json(path)[1:])

        def mutate_interval(root, cfg):
            for name in ('pilot_fit', 'train_fit'):
                path = root/cfg[name]/'selection.json'
                value = read_json(path)
                value['parameter_intervals']['alpha'] = [.1, .9]
                write_json(path, value)

        def mutate_draw_order(root, cfg):
            path = root/cfg['pilot_fit']/'bootstrap_draws.parquet'
            write_parquet(path, list(read_parquet(path))[::-1])

        def mutate_train_fit(root, cfg):
            path = root/cfg['train_fit']/'selected.fit.json'
            write_json(path, {**read_json(path), 'fit_splits': ['pilot']})

        def protected_row(root, cfg):
            directory = root/cfg['collections'][0]
            rows = list(read_parquet(directory/'scores.parquet'))
            rows[0] = {**rows[0], 'split': 'test'}
            sha = write_parquet(directory/'scores.parquet', rows)
            write_json(directory/'complete.json', {**read_json(directory/'complete.json'),
                                                   'results_sha256': {'scores.parquet': sha}})

        def other_tokenizer(root, cfg):
            directory = root/cfg['collections'][1]
            value = read_json(directory/'complete.json')
            value['model']['tokenizer_revision'] = 'e'*40
            write_json(directory/'complete.json', value)

        def outside_output(root, cfg):
            cfg['selections_output'] = 'artifacts/job1/other-model/probe-selections'

        for mutate, message in ((mutate_dissociation, 'dissociation set'), (mutate_interval, 'interval'),
                                (mutate_draw_order, 'index order'), (mutate_train_fit, 'pilot plus train'),
                                (protected_row, 'disallowed split'), (other_tokenizer, 'different model/tokenizer'),
                                (outside_output, 'model-scoped')):
            with self.subTest(mutate.__name__), TemporaryDirectory() as folder:
                root = Path(folder).resolve()
                cfg, _ = build_root(root)
                mutate(root, cfg)
                with self.assertRaisesRegex(Blocked, message):
                    probe_selections.selections(root, cfg)

    def test_changed_selection_is_never_overwritten(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cfg, _ = build_root(root)
            probe_selections.selections(root, cfg)
            path = root/cfg['selections_output']/'masks.json'
            write_json(path, {**read_json(path), 'longshot': []})
            with self.assertRaisesRegex(Blocked, 'changed'):
                probe_selections.selections(root, cfg)


class ArchivePlanAndRestore(unittest.TestCase):
    def test_planned_size_matches_the_real_archive_and_restore_detects_damage(self):
        from transformers import Qwen2Config, Qwen2ForCausalLM

        spec_path = ROOT/'scripts/verify_job2_archive.py'
        loader = importlib.util.spec_from_file_location('verify_job2_archive', spec_path)
        verifier = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(verifier)
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cfg, _ = build_root(root)
            probe_selections.selections(root, cfg)
            prepare(root, probe_selections.inputs_config(cfg))
            freeze(root, cfg)
            spec = load(root/'config/models/fixture.yaml', ModelConfig)
            gates = parse_data((root/'config/gates.yaml').read_bytes())
            bundle = load_design(root, study_config(cfg), spec, gates)
            plan = probe_selections.planned_archive(root, cfg['output']+'/probe-design.json',
                                                    'config/models/fixture.yaml', STORAGE)
            configuration = Qwen2Config(vocab_size=128, hidden_size=8, intermediate_size=16, num_hidden_layers=2,
                                        num_attention_heads=2, num_key_value_heads=1)
            configuration._attn_implementation = 'eager'
            with torch.random.fork_rng():
                torch.manual_seed(5)
                model = Qwen2ForCausalLM(configuration).eval().requires_grad_(False)
            kernel = LiveInterventions(model, REVISION, authorize=bundle['authorized'])
            run = root/f'artifacts/job2/{MODEL}/main'
            rows = bundle['rows'][:6]
            records, estimate, index = archive_probe.archive(
                kernel, root, run/'archive', rows, boundaries('qwen2', 2, 'model.layers'), STORAGE)
            self.assertEqual(plan['bytes_per_value'], estimate['bytes_per_value'])
            self.assertEqual(plan['boundaries'], estimate['boundaries'])
            # The plan covers every probe row; the partial archive covers six of them.
            self.assertEqual(plan['residual_bytes'], plan['total_nonpadding_tokens']*len(plan['boundaries'])*8*2)
            self.assertEqual(plan['total_nonpadding_tokens'], sum(len(r['input_ids']) for r in bundle['rows']))
            self.assertEqual(plan['record_files'], len(bundle['rows']))
            lengths = sum(len(r['input_ids']) for r in rows)
            self.assertEqual(estimate['residual_bytes'], lengths*len(plan['boundaries'])*8*2)
            chunks = sum(len(record['chunks']) for record in records.values())
            per_shard = STORAGE['shard_bytes']//(8*2)
            self.assertEqual(chunks, sum(-(-len(r['input_ids'])//per_shard) for r in rows)*len(plan['boundaries']))
            write_json(run/'archive-index.json', {
                'records': index, 'fixture': False, 'model': MODEL, 'revision': REVISION, 'archive_directory': 'archive',
                'archive_identity_sha256': file_hash(run/'archive/records/identity.json')})
            receipt = verifier.verify(run)
            self.assertEqual((receipt['status'], receipt['records']), ('ARCHIVE_VERIFIED', 6))
            record = next(iter(records.values()))
            shard = run/'archive'/record['chunks'][0]['file']
            original = shard.read_bytes()
            shard.write_bytes(original[:-1]+bytes([original[-1] ^ 1]))
            with self.assertRaises((Blocked, ValueError)):
                verifier.verify(run)
            shard.write_bytes(original)
            self.assertEqual(verifier.verify(run)['status'], 'ARCHIVE_VERIFIED')
            shard.unlink()
            with self.assertRaises((Blocked, ValueError)):
                verifier.verify(run)


if __name__ == '__main__':
    unittest.main()

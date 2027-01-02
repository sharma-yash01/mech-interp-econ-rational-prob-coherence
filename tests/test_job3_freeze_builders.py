"""The pre-freeze builders and config generator on synthetic menus. No model, study answer or study menu is read."""
from contextlib import ExitStack
from fractions import Fraction
import importlib.util
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scipy.special import expit
import yaml

from econ_interp.shared.config import StimuliConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, write_json, write_parquet
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.templates import variants
from econ_interp.stage0.behavior.decision_values import components
from econ_interp.stage0.stimuli import fixed_chance, label_swap, transfer_pairs
from econ_interp.stage0.stimuli.job3_inputs import freeze_bindings
from econ_interp.stage0.stimuli.pair_inputs import design_row, gain_rows, substitute
from econ_interp.stage0.stimuli.profile_items import construct
from econ_mechanistic.shared.study_job3 import FOUR_JOB_AUTHORITY, FREEZE_RULES
from test_joint import ChatTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL = 'gemma-2-9b-it'
COUNTS = {'train': 12, 'validation': 8, 'test': 8}
NOISE = {'kind': 'contextual', 'link': 'logit', 'cue_scaling': 'declared', 'cue_scale': 1., 'position_clip_epsilon': 1e-8}


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fitted(identifier, family, **params):
    return {'id': identifier, 'fit_splits': ['pilot', 'train'], 'spec': {'id': identifier, 'family': family, 'noise': NOISE},
            'params': {'noise_scale': .2, 'lapse': 0., 'position': 0., 'label': 0., 'sensitivity': 1., **params}}


class Package:
    """One temporary package with synthetic formal menus in all four splits."""

    def __init__(self, root):
        self.root = root
        for name in ('config', 'decisions', f'job1-config/{MODEL}', 'job3-config'):
            shutil.copytree(ROOT/name, root/name)
        for name in ('job1-config/cohort-freeze.yaml', f'job2-config/{MODEL}.yaml'):
            (root/name).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT/name, root/name)
        for path in (root/'decisions').glob('USER-job3-k4-*'):
            path.unlink()
        gates = parse_data((root/'config/gates.yaml').read_bytes())
        gates['stimuli']['heuristic_diagnostic_min'] = 2
        gates['bootstrap']['gate_B'] = 20
        (root/'config/gates.yaml').write_text(yaml.safe_dump(gates))
        self.edit(FOUR_JOB_AUTHORITY, 'R6_heuristic_menus', secondary_value_pairs_per_split=8)
        self.edit(FREEZE_RULES, 'job3_transfer_pass', counts=COUNTS)
        self.sub = parse_data((root/f'job2-config/{MODEL}.yaml').read_bytes())
        self.stimuli()
        self.stage0()
        self.corpora()

    def edit(self, name, instruction, **values):
        record = parse_data((self.root/name).read_bytes())
        record['instructions'][instruction].update(values)
        (self.root/name).write_text(yaml.safe_dump(record, sort_keys=False))

    def stimuli(self):
        root, rng = self.root, random.Random(3)
        splits = ['pilot']*12+['train']*24+['validation']*14+['test']*14
        problems, self.assignments = [], {}
        for i, split in enumerate(splits):
            params = {'a_p': rng.choice(['1/4', '1/2', '3/4']), 'a_hi': rng.randrange(20, 60, 5), 'a_lo': 5,
                      'b_p': rng.choice(['1/4', '1/2', '3/4']), 'b_hi': rng.randrange(60, 100, 5), 'b_lo': 0}
            items, relations = construct('gain', params)
            identifier = f'p{i:03d}'
            self.assignments[identifier] = split
            problems.append({'id': identifier, 'ledger_id': f'l{i:03d}', 'family': 'gain', 'params': params,
                             'relations': relations, 'items': items,
                             'split': 'pilot' if split == 'pilot' else 'unassigned'})
        config = load(root/'config/stimuli.yaml', StimuliConfig)
        source = root/self.sub['stimuli']
        prompts = [row for problem in problems for row in variants(problem, config)]
        templates = {item.id: item for item in config.templates}
        # D72: some validation menus have a repaired copy for pairs only.
        self.repaired = set([key for key, split in self.assignments.items() if split == 'validation'][:3])
        prompts += [substitute(row, 'b', Lottery.two('1/2', 65, 0).as_dict(), templates[row['template']],
                               {'split': 'validation', 'pair_only': True, 'item_index': row['item_index']+1})
                    for row in prompts if row['problem_id'] in self.repaired and row['formal']['kind'] == 'choice']
        write_json(source/'prompts.json', prompts)
        write_json(source/'design_manifest.json', {'purpose': 'study', 'prompt_files': ['prompts.json'],
                                                   'files': {'prompts.json': file_hash(source/'prompts.json')}})
        label_swap.build(source, root/self.sub['swapped_stimuli'])
        write_json(root/self.sub['split_manifest'], {'assignments': self.assignments})
        write_json(root/self.sub['clusters'], {key: key for key in self.assignments})

    def stage0(self):
        root, folder = self.root, self.root/f'artifacts/job1/{MODEL}'
        rows = [design_row(row, 1) for key in ('stimuli', 'swapped_stimuli')
                for row in gain_rows(root/self.sub[key], self.assignments) if row['analysis'] == 'primary'
                and (row.get('pair_only') or self.assignments[row['problem_id']] != 'validation'
                     or row['problem_id'] not in self.repaired)]
        inputs = folder/'pair-inputs'
        write_json(inputs/'recipients.json', rows)
        write_json(inputs/'dissociation-ev.json', [row for row in rows if row['split'] == 'validation'])
        write_json(inputs/'inputs.json', {'model': MODEL, 'files': {
            name: file_hash(inputs/name) for name in ('recipients.json', 'dissociation-ev.json')}})
        pairs, numbers = [], {key: i for i, key in enumerate(self.assignments)}
        for row in rows:
            canonical = row['frame'] == 'canonical' and row['a_first_sign'] == 1
            i, split = numbers[row['problem_id']], row['split']
            if not canonical or split != 'train' and (row['template'] != 'canonical' or row['a_label_sign'] != (-1)**i):
                continue
            low, high = (int(x) for _, x in sorted(Lottery.from_dict(row['a']).outcomes, key=lambda item: item[1]))
            donor = Lottery.two(['3/4', '1/4'][i % 2], high+i % 4+1, low).as_dict()
            pair = {'id': f"{row['id']}-pair", 'cell': 'das' if split == 'train' else i % 4+1, 'recipient': row,
                    'donor_a': donor, 'donor_problem_id': row['problem_id'], 'donor_token_length': 1}
            if split == 'test' and i % 4 == 3 and i % 8 == 3:
                # Formal test pairs can differ by one token. Train and validation pairs cannot.
                pair['donor_a'] = Lottery.two('1/2', 100, low).as_dict()
            if split in {'validation', 'test'} or split == 'train' and row['template'] == 'canonical':
                pairs.append(pair)
        write_parquet(root/self.sub['pairs'], pairs)
        settings = parse_data((root/'config/scientific-spec.yaml').read_bytes())['analysis']['job2'][fixed_chance.NAME]
        fixed_chance.write_inventories(inputs, MODEL, {split: ([], {}) for split in transfer_pairs.SPLITS}, settings)
        self.fits = {'ev': fitted('ev', 'ev'), 'chance_of_winning': fitted('chance', 'chance_of_winning')}
        priority, utility = fitted('priority', 'priority'), fitted('crra', 'crra', alpha=.5)
        train = folder/'train-fit'
        write_json(train/'selection.json', {'best_by_family': {'priority': 'priority'}})
        write_parquet(train/'fits.parquet', [self.fits['ev'], priority])
        write_json(train/'selected.fit.json', utility)

    def corpora(self):
        settings = parse_data((self.root/'config/scientific-spec.yaml').read_bytes())['analysis']['degradation']
        # Two short documents, each one 128-token block with its separator, then enough text for the full corpus.
        rows = {'text': [*({'text': (word*126)[:126]} for word in ('first ', 'second ')), {'text': 'plain words '*3000}],
                'arc': [{'id': f'q{i}', 'question': f'Which {word} is the right one here?',
                         'choices': {'label': ['A', 'B'], 'text': ['x', 'y']}, 'answerKey': 'AB'[i % 2]}
                        for i, word in enumerate(('color', 'shape', 'plant'))]}
        self.corpus = {}
        for key, prefix in (('text', 'text'), ('arc', 'QA')):
            write_json(self.root/f'exports/{key}.json', rows[key])
            self.corpus[key] = {**{name: settings[f'{prefix}_{name}'] for name in ('dataset', 'configuration', 'split')},
                                'revision': 'a'*40, 'source': f'exports/{key}.json',
                                'sha256': file_hash(self.root/f'exports/{key}.json')}

    def observations(self, root, config, *, allowed_splits):
        """Planted choices that follow EV + chance."""
        assert allowed_splits == {'pilot', 'train', 'validation'}
        result = []
        for row in read_json(self.root/f'artifacts/job1/{MODEL}/pair-inputs/recipients.json'):
            if row['split'] in allowed_splits:
                gap = float(components(row, certainty=False)@[2., 1., .2, -.1])
                result.append({**row, 'cluster_id': row['problem_id'], 'observed_probability': float(expit(gap))})
        return result


def gate(root, model, name, **_):
    report = type('Report', (), {'decision': 'PASS' if name == 'C2.certainty' else 'FAIL', 'inputs_sha256': 'c'*64})
    return report, {'risky_only': True}


def prepared(stack, tokenizer, **edits):
    """Run every pre-freeze builder once. `edits` change the temporary package before the builders read it."""
    package = Package(Path(stack.enter_context(TemporaryDirectory())).resolve())
    for change in edits.values():
        change(package)
    root = package.root
    package.assets, package.inputs, package.configs = map(script, (
        'prepare_job3_freeze_assets', 'prepare_job3_inputs', 'prepare_job3_configs'))
    for target, value in (('econ_interp.shared.models.adapters.load_tokenizer', lambda _: tokenizer),
                          ('econ_interp.stage0.gate_scope.bound_gate', gate),
                          ('econ_interp.stage0.runner.observations', package.observations)):
        stack.enter_context(patch(target, value))
    for name, value in (('load_tokenizer', lambda _: tokenizer), ('bound_gate', gate),
                        ('_fits', lambda *_, **__: (package.fits, [])), ('audit', lambda *_, **__: {'decision': 'PASS'})):
        stack.enter_context(patch.object(package.inputs, name, value))
    package.before = root/f'artifacts/job3/{MODEL}/pre-freeze'
    package.assets.prepare_degradation(root, package.corpus)
    package.summary = package.assets.prepare_model(
        root, parse_data((root/f'job3-config/{MODEL}.freeze-assets.yaml').read_bytes()))
    draft = parse_data((package.before/'k4-inputs/draft-K4.yaml').read_bytes())
    package.draft_decision = draft['instructions']['K4_heuristic_menus']['decision']
    draft['instructions']['K4_heuristic_menus']['decision'] = 'approved'
    (root/package.configs.k4_record(MODEL)).write_text(yaml.safe_dump(draft))
    package.policy_name = 'private/storage.yaml'
    write_json(root/package.policy_name, {
        'backend': 's3', 'chunk_tokens': 1, 'max_object_bytes': 5000, 'spool_bytes': 1 << 20, 'reserve_bytes': 0,
        'reader_cache_bytes': 1 << 20, 'workers': 1, 'queue_objects': 1, 'attempts': 1, 'retry_seconds': 0.,
        'timeout_seconds': 1, 'remote_budget_bytes': 1 << 20, 'bucket': 'fixture', 'partition': 'aws',
        'region': 'us-west-2', 'owner': '1'*12, 'prefix': 'y1', 'encryption': 'AES256'})
    path = package.configs.private_inputs(root, MODEL, 's3://fixture/y1/ledger', package.policy_name)
    package.config = parse_data(path.read_bytes())
    package.result = package.inputs.prepare(root, package.config)
    return package


class FreezeBuilders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.package = prepared(stack, ChatTokenizer())
        for name in ('root', 'before', 'assets', 'inputs', 'configs', 'summary', 'draft_decision', 'policy_name',
                     'config', 'result'):
            setattr(cls, name, getattr(cls.package, name))

    def test_source_files_follow_the_recorded_scope(self):
        sources = self.before/'sources'
        for split in ('pilot', 'train', 'validation'):
            rows = read_json(sources/f'k4/{split}.json')
            self.assertEqual({(r['split'], r['template'], r['frame'], r['b_type']) for r in rows},
                             {(split, 'canonical', 'canonical', 'risky')})
            self.assertEqual({(r['a_first_sign'], r['a_label_sign']) for r in rows}, {(x, y) for x in (-1, 1) for y in (-1, 1)})
        self.assertFalse((sources/'k4/test.json').exists())
        train = read_json(sources/'pairs/train.json')
        self.assertEqual({(r['frame'], r['a_first_sign']) for r in train}, {('canonical', 1)})
        self.assertEqual(len({r['template'] for r in train}), 3)
        self.assertEqual(self.draft_decision, 'pending')
        self.assertEqual((self.summary['branch'], self.summary['ev_plus_chance']), ('ev', 'FIT'))
        fit = read_json(self.before/'ev-plus-chance.json')
        for got, planted in zip(fit['coefficients'], [2., 1., .2, -.1], strict=True):
            self.assertAlmostEqual(got, planted, places=2)
        self.assertLess(fit['validation_comparison']['difference'], 0)

    def test_every_new_pair_has_equal_spans_and_unequal_old_pairs_are_flagged(self):
        design = read_json(self.before/'design.json')
        for split, unequal in (('validation', set()), ('test', {4})):
            cells = {}
            for row in design['splits'][split].values():
                if row['within_frame']:
                    cells.setdefault(row['cell'], set()).add(row['equal_span'])
            self.assertEqual({key for key, value in cells.items() if False in value}, unequal)
            self.assertLessEqual({'max_payoff', 'value_separating', 'transfer_payoff', 'transfer_chance'}, set(cells))
        self.assertGreater(design['damage_span_tokens'], 0)
        audit = {key for split in design['splits'].values() for key, row in split.items() if row['audit']}
        self.assertEqual(audit, set(read_json(self.before/'sources/audit-pair-ids.json')))
        self.assertTrue(audit)

    def test_transfer_pools_match_and_enter_the_freeze(self):
        manifest = read_json(self.before/'transfer/manifest.json')
        bound = read_json(self.before/'heuristics.json')['inputs']
        width = manifest['construction']['matching']['absolute_change_bin_logits']
        for split, count in COUNTS.items():
            self.assertEqual(manifest['reports'][split]['selected_per_pool'], count, manifest['reports'])
            entry = manifest['files'][split]
            self.assertEqual(bound[entry['path']], entry['sha256'])
            pools = transfer_pairs.check(read_json(self.root/entry['path']), split)

            def profile(rows):
                return sorted((r['recipient']['template'], r['recipient']['a_first_sign'], r['recipient']['a_label_sign'],
                               r['formula_change']//width) for r in rows)

            self.assertEqual(profile(pools['payoff']), profile(pools['chance']))
        self.assertIn(f'artifacts/job3/{MODEL}/pre-freeze/transfer/manifest.json', bound)
        names = freeze_bindings(self.root, entry={
            'design': self.result['design'], 'heuristics': self.result['heuristics'],
            'cross_frame': self.result['cross_frame'], 'degradation': self.result['degradation']}, model=MODEL,
            policy=parse_data((self.root/'config/scientific-spec.yaml').read_bytes()), minimum=2)
        self.assertLessEqual({entry['path'] for entry in manifest['files'].values()}, names)
        self.assertEqual(self.inputs.prepare(self.root, self.config), self.result)

    def test_transfer_construction_refuses_answers_and_mixed_changes(self):
        row = read_json(self.before/'sources/pairs/validation.json')[0]
        grid = {'payoff_max': 100, 'payoff_step': 5, 'probability_percent_step': 5}
        with self.assertRaisesRegex(Blocked, 'formal menus only'):
            transfer_pairs.construct([{**row, 'observed_gap': 1.}], lambda _: 0., grid=grid, counts=COUNTS, bin_width=.25,
                                     aligned=lambda *_: True)
        (p, high), (_, low) = transfer_pairs._parts(Lottery.from_dict(row['a']))
        with self.assertRaisesRegex(Blocked, 'nothing else'):
            transfer_pairs.moved(row['a'], Lottery.two(p/Fraction(2), high+5, low).as_dict())

    def test_wrong_split_or_changed_sources_are_refused(self):
        bad = {**self.config, 'transfer': {**self.config['transfer'], 'test': self.config['transfer']['validation']}}
        with self.assertRaisesRegex(Blocked, 'split assignment'):
            self.inputs.prepare(self.root, bad)
        with self.assertRaisesRegex(Blocked, 'sealed|changed'):
            (self.before/'transfer/test.json').write_text('[]')
            try:
                self.inputs.prepare(self.root, self.config)
            finally:
                (self.before/'transfer/test.json').unlink()
                self.inputs.prepare(self.root, self.config)

    def test_config_generator_and_status(self):
        cohort = parse_data((self.root/'job1-config/cohort-freeze.yaml').read_bytes())
        configs = self.configs.four_job_configs(self.root, MODEL, cohort)
        for name, config in configs.items():
            self.configs.publish_config(self.root/name, config, check=True)
        run = configs[f'job3-config/{MODEL}.four-job.yaml']
        self.assertEqual(run['transfer_pairs'], str((self.before/'transfer/manifest.json').relative_to(self.root)))
        self.assertEqual(run['followup_control_authority'], FREEZE_RULES)
        public = ''.join((self.root/name).read_text() for name in configs)
        self.assertNotIn('s3://', public)
        with self.assertRaisesRegex(Blocked, 'drift'):
            self.configs.publish_config(self.root/f'job3-config/{MODEL}.stage2a.yaml', {}, check=True)
        for ledger in ('s3://other/y1/ledger', 's3://fixture/other', '/local/ledger'):
            with self.assertRaisesRegex(Blocked, 'bucket and prefix'):
                self.configs.private_inputs(self.root, MODEL, ledger, self.policy_name)
        report = self.configs.status(self.root, MODEL)
        self.assertEqual(report['missing_paths']['freeze-inputs'], [])
        self.assertEqual(report['rules_awaiting_approval'], [])
        evidence = self.root/f'artifacts/job3/{MODEL}/step07.evidence.json'
        write_json(evidence, {'result': {'decision': 'FAIL'}})
        try:
            report = self.configs.status(self.root, MODEL)
        finally:
            evidence.unlink()
        self.assertFalse(report['main_winner'])
        self.assertNotIn(f'decisions/HUMAN-4.{MODEL}.json', report['missing_paths']['after-step7'])
        self.assertIn(f'artifacts/job3/{MODEL}/confirmation/secondary-completion.json', report['missing_paths']['after-step7'])


if __name__ == '__main__':
    unittest.main()

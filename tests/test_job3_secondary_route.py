"""The frozen four-job route on a tiny random model: real Step 7, then the one-time secondary test.

Synthetic menus, CPU only. Admission, the GPU runtime check, the GPU receipt and the object store are
replaced. Everything between them is the code that the launcher runs on the host.
"""
from contextlib import ExitStack
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import time
import unittest
from unittest.mock import patch

import torch
import yaml

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.models.adapters import tokenize
from econ_interp.stage0.stimuli.development_pairs import publish_view
from econ_interp.stage0.stimuli.job3_inputs import freeze_bindings
from econ_interp.stage0.stimuli.pairs import DIGIT_RULE
from econ_mechanistic.shared import study_confirmation, study_job2, study_job3, study_job3_reports
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.shared.job3_acceptance import options
from econ_mechanistic.shared.measurements import MeasurementRunner
from econ_mechanistic.stage2a import step7
from test_job3_freeze_builders import MODEL, fitted, gate, prepared
from test_joint import ChatTokenizer


ROOT = Path(__file__).resolve().parents[1]
WIDTH, LAYERS, COMMIT = 16, 8, 'f'*40
STEP7 = f'job3-config/{MODEL}.four-job.yaml'
STAGE2A = f'job3-config/{MODEL}.stage2a.yaml'
FOLDER = f'artifacts/job3/{MODEL}'


class Tokenizer(ChatTokenizer):
    all_special_ids = ()


class Block(torch.nn.Module):
    """One residual layer. Only the last block moves information between tokens."""

    def __init__(self, last):
        super().__init__()
        self.mix = torch.nn.Linear(WIDTH, WIDTH, bias=False)
        self.last = last

    def forward(self, hidden):
        hidden = hidden+.2*torch.tanh(self.mix(hidden))
        # A causal running mean. Each answer token reads every earlier token.
        return hidden+2*hidden.cumsum(1)/torch.arange(1, hidden.shape[1]+1)[None, :, None] if self.last else hidden


class TinyModel(torch.nn.Module):
    """A whole-line patch before the last layer carries the full change, so every whole-site floor is open."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=WIDTH, use_cache=False)
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(128, WIDTH)
        self.model.layers = torch.nn.ModuleList([Block(layer == LAYERS-1) for layer in range(LAYERS)])
        self.lm_head = torch.nn.Linear(WIDTH, 128, bias=False)

    @property
    def device(self):
        return self.lm_head.weight.device

    def forward(self, input_ids, attention_mask=None, use_cache=None):
        hidden = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


def tiny_model():
    with torch.random.fork_rng():
        torch.manual_seed(4)
        return TinyModel().eval().requires_grad_(False)


def launcher():
    spec = importlib.util.spec_from_file_location('secondary_route_launcher', ROOT/'scripts/launch_job3.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rewrite(path, change):
    value = parse_data(path.read_bytes())
    change(value)
    path.write_text(yaml.safe_dump(value, sort_keys=False))


def small_settings(package):
    """Runs before the freeze builders, because they bind these files."""
    root = package.root

    def gates(value):
        value['stimuli']['splits']['test'] = sum(part == 'test' for part in package.assignments.values())
        value['stimuli']['das_train_pairs'] = sum(
            pair['cell'] == 'das' for pair in read_parquet(root/package.sub['pairs']))

    def policy(value):
        value['analysis']['das']['epochs'] = 1
        value['analysis']['degradation'].update(block_tokens=128, block_count=2)

    rewrite(root/'config/gates.yaml', gates)
    rewrite(root/'config/scientific-spec.yaml', policy)
    rewrite(root/f'job2-config/{MODEL}.yaml', lambda value: value.update(device='cpu'))
    rewrite(root/package.sub['model_config'], lambda value: value.update(
        n_layers=LAYERS, d_model=WIDTH, n_heads=2, head_dim=8, cache_layers=list(range(LAYERS)),
        verified_label_ids={name: [ord(label) for label in labels] for name, labels in value['label_sets'].items()}))
    package.sub = parse_data((root/f'job2-config/{MODEL}.yaml').read_bytes())


def job1_scores(package, spec):
    """Job 1 scored every original menu. It never scored the D72 repaired copies."""
    root, sub = package.root, package.sub
    recipients = read_json(root/f'artifacts/job1/{MODEL}/pair-inputs/recipients.json')
    scored = {row['formal_prompt_id']: row['id'] for row in recipients
              if row['split'] in {'train', 'validation'} and not row.get('pair_only')}
    for directory, stimuli in zip(sub['score_directories'], ('stimuli', 'swapped_stimuli'), strict=True):
        rows = []
        for prompt in read_json(root/sub[stimuli]/'prompts.json'):
            if prompt['id'] in scored:
                rows.append({'id': scored[prompt['id']], 'split': package.assignments[prompt['problem_id']], 'prompt': prompt,
                             'encoding': tokenize(Tokenizer(), prompt, spec, assistant_prefill=None)})
        write_parquet(root/directory/'scores.parquet', rows)
        write_json(root/directory/'complete.json', {
            'status': 'PASS', 'model': {'name': spec.name, 'revision': spec.revision,
                                        'tokenizer_revision': spec.tokenizer_revision},
            'results_sha256': {'scores.parquet': file_hash(root/directory/'scores.parquet')}})


def whole_line_pool(package):
    root = package.root
    authority = 'decisions/USER-2026-12-31-job3-k1-k2-k9.yaml'
    folder = root/f'artifacts/job1/{MODEL}/pairs/whole-line'
    write_parquet(folder/'pairs.parquet', [pair for pair in read_parquet(root/package.sub['pairs']) if pair['cell'] == 'das'])
    write_json(folder/'manifest.json', {
        'model': MODEL, 'status': 'CONSTRUCTED', 'digit_rule': DIGIT_RULE, 'sha256': file_hash(folder/'pairs.parquet'),
        'inputs': {authority: file_hash(root/authority)}})
    publish_view(root/package.sub['pairs'], MODEL)
    return [f'{folder.relative_to(root)}/{name}' for name in ('pairs.parquet', 'manifest.json')]


def freeze(package, whole_line):
    root, sub = package.root, package.sub
    write_json(root/f'artifacts/job2/{MODEL}/frozen/frozen-sites.json', {
        'model': MODEL, 'analysis': 'primary', 'sites': [{'layer': layer, 'role': 'a_span'} for layer in range(7)]})
    write_json(root/f'decisions/HUMAN-3.{MODEL}.json', {'fixture': True})
    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    names = freeze_bindings(root, model=MODEL, policy=policy, minimum=2, entry={
        key: package.result[key] for key in ('design', 'heuristics', 'cross_frame', 'degradation')})
    view = Path(sub['pairs'])
    names |= {*whole_line, 'config/gates.yaml', 'config/scientific-spec.yaml', sub['pairs'], sub['clusters'],
              sub['split_manifest'], *(str(view.with_name(f'development-pairs.{kind}')) for kind in ('json', 'parquet')),
              f'job2-config/{MODEL}.yaml', f'artifacts/job1/{MODEL}/train-fit/selected.fit.json',
              *(str(path.relative_to(root)) for path in (root/'decisions').glob('USER-*.yaml')),
              parse_data((root/STAGE2A).read_bytes())['profile_scores']}
    write_json(root/'prereg/frozen.json', {'schema_version': 2, 'files': {name: file_hash(root/name) for name in names}})


class SecondaryRoute(unittest.TestCase):
    """The methods run in order because each stage needs the files of the stage before it."""

    @classmethod
    def setUpClass(cls):
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.package = prepared(stack, Tokenizer(), settings=small_settings)
        root = cls.root = cls.package.root
        profile = root/parse_data((root/STAGE2A).read_bytes())['profile_scores']
        write_json(profile, {'fixture': True})
        spec = load(root/cls.package.sub['model_config'], ModelConfig)
        job1_scores(cls.package, spec)
        freeze(cls.package, whole_line_pool(cls.package))
        cls.launcher = launcher()
        cls.trained, cls.stop_after, cls.forwards = [], None, 0
        # Maximum payoff repeats the EV fit. An exact tie means that neither main value can win.
        fits = {**cls.package.fits, 'max_payoff': cls.package.fits['ev'],
                **{name: fitted(name, name, noise_scale=5.) for name in ('min_payoff', 'probability_of_minimum')}}
        policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
        receipt = root/'reports/validation/fixture-execution.json'
        write_json(receipt, {'fixture': True})
        write_json(root/cls.package.sub['target_receipt'], {'fixture': True})
        real_train, real_forward = step7.train, LiveInterventions.forward

        def train(*args, **kwargs):
            if cls.stop_after is not None and len(cls.trained) >= cls.stop_after:
                raise KeyboardInterrupt
            cls.trained.append(kwargs['rank'])
            return real_train(*args, **kwargs)

        def forward(kernel, row):
            cls.forwards += 1
            return real_forward(kernel, row)

        transition = {'kind': 'evidence_bound_policy_transition', 'evaluation': {'branch': 'sites_frozen'},
                      'outputs': {f'artifacts/job2/{MODEL}/frozen/frozen-sites.json': ''}, 'gate_reports': {}}
        entry = {'status': 'ELIGIBLE', 'target_branch': 'ev', 'causal_headline': 'causal_headline_unresolved'}
        load_model = lambda *_, **__: (tiny_model(), Tokenizer())
        for target, name, value in (
                (study_job2, 'admission', lambda *_, **__: (entry, spec, policy['analysis']['job2'], {})),
                (study_job2, 'load_tokenizer', lambda _: Tokenizer()),
                (study_job3, 'decision', lambda *_: transition),
                (study_confirmation, 'load_tokenizer', lambda _: Tokenizer()),
                (study_confirmation, 'load_model', load_model),
                (study_confirmation, 'Objects', lambda *_, **__: Objects(root/'ledger')),
                (step7, 'train', train), (LiveInterventions, 'forward', forward),
                *((module, 'bound_gate', gate) for module in (study_job3, study_confirmation)),
                *((module, '_fits', lambda *_, **__: (dict(fits), [])) for module in (study_job3, study_confirmation)),
                *((module, '_runtime', lambda *_: None) for module in (study_job3, study_confirmation)),
                *((module, 'git_revision', lambda _: COMMIT) for module in (study_job3, study_confirmation)),
                (cls.launcher.subprocess, 'run', cls.step)):
            stack.enter_context(patch.object(target, name, value))
        stack.enter_context(patch('econ_interp.shared.models.adapters.load_model', load_model))
        stack.enter_context(patch('econ_mechanistic.shared.job3_acceptance.resolve', lambda *_, **__: (
            {**options('cached_batched', 32, 0), 'serial_scoring': True}, receipt, {})))

    @classmethod
    def step(cls, command, **_):
        """Run the step script's study call in this process."""
        name, arguments = Path(command[1]).name, command[2:]
        config = parse_data(Path(arguments[arguments.index('--config')+1]).read_bytes())
        output = Path(arguments[arguments.index('--output')+1])
        number = {'step08_confirm.py': 8, 'step10_necessity.py': 10}[name]
        started = time.time()
        try:
            study_confirmation.run(cls.root, config, output, step=number, rehearsal='--rehearse' in arguments)
        except Blocked as exc:
            print(f'BLOCKED: {exc}', flush=True)
            return SimpleNamespace(returncode=2)
        print(f'{name} {arguments[-1]}: {time.time()-started:.1f} s', flush=True)
        return SimpleNamespace(returncode=0)

    def after_step7(self, confirm=None):
        return self.launcher.run_after_step7(
            self.root, parse_data((self.root/STEP7).read_bytes()), COMMIT, self.root/FOLDER, MODEL, STAGE2A, confirm)

    def test_1_step7_resumes_and_selects_without_a_main_winner(self):
        config = parse_data((self.root/STEP7).read_bytes())
        output = self.root/FOLDER
        without = {key: value for key, value in config.items() if key != 'transfer_pairs'}
        with self.assertRaisesRegex(Blocked, 'transfer test together'):
            study_job3.run(self.root, without, output)
        type(self).stop_after = 20
        with self.assertRaises(KeyboardInterrupt):
            study_job3.run(self.root, config, output)
        type(self).stop_after = None
        started = time.time()
        # A crash while publishing the no-winner result must leave Step 7 resumable.
        with patch.object(study_job3_reports, '_secondary_selection', side_effect=KeyboardInterrupt), \
                self.assertRaises(KeyboardInterrupt):
            study_job3.run(self.root, config, output)
        self.assertFalse(list((self.root/'decisions').glob(f'NOGO-C1.*.{MODEL}.yaml')))
        result = study_job3.run(self.root, config, output)
        print(f'Step 7: {len(self.trained)} fits, {time.time()-started:.1f} s', flush=True)
        receipts = [path for path in (output/'fits').glob('*-fit-*.json') if not path.name.endswith('.scores.json')]
        # No finished fit ran twice across the stop.
        self.assertEqual(len(self.trained), len(receipts))
        self.assertEqual(result['human4'], 'blocked_at_C1', result)
        self.assertTrue(list((self.root/'decisions').glob(f'NOGO-C1.*.{MODEL}.yaml')))
        record = read_json(self.root/result['secondary_selection'])
        self.assertFalse(record['main_winner'])
        self.assertIn('own_choice', record['entries'])
        evidence = read_json(output/'step07-secondary-validation.json')
        self.assertEqual(len(evidence['multiplicity']['comparisons']), 4)
        self.assertEqual({item['comparator']['role'] for item in evidence['targets'].values()}, {'ev_reference'})
        self.assertTrue(evidence['transfer']['rule_approved'])
        self.assertEqual(set(evidence['transfer']['directions']), {'payoff', 'chance'})
        self.assertLessEqual({'transfer_payoff', 'transfer_chance'}, set(record['entries']))
        # The recorded stop blocks another main Step 7 run.
        with self.assertRaisesRegex(Blocked, 'NOGO-C1'):
            study_job3.run(self.root, config, output)

    def test_2_sealed_test_waits_for_the_exact_inventory_hash(self):
        main = {path: path.read_bytes() for path in (
            self.root/FOLDER/'step07.json', self.root/FOLDER/'step07.evidence.json',
            *(self.root/'reports/gates').glob(f'{MODEL}.C1.*'))}
        opened = []
        execute = MeasurementRunner.execute

        def watch(runner, unit, operation):
            opened.append(unit['split'])
            return execute(runner, unit, operation)

        with patch.object(MeasurementRunner, 'execute', watch):
            self.assertEqual(self.after_step7(), 2)
            self.assertTrue((self.root/FOLDER/'exploratory-validation-rehearsal/exploratory-secondary-completion.json').is_file())
            self.assertEqual(self.after_step7('0'*64), 2)
            self.assertEqual(set(opened), {'validation'})
            manifest = read_json(self.root/FOLDER/'stage-configs/test-manifest.json')
            self.assertTrue(manifest['secondary_only'])
            self.assertEqual(self.after_step7(manifest['inventory_sha256']), 0)
        self.assertIn('test', opened)
        report = read_json(self.root/FOLDER/'confirmation/secondary-completion.json')
        self.assertEqual((report['status'], report['main_winner']), ('COMPLETE', False))
        self.assertIn('own_choice', report['results']['degradation'])
        self.assertTrue(report['results']['transfer']['rule_approved'])
        self.assertTrue(report['span_drops'])
        for path, content in main.items():
            self.assertEqual(path.read_bytes(), content)
        self.assertFalse(list((self.root/'reports/gates').glob(f'{MODEL}.C4*')))
        before = type(self).forwards
        self.assertEqual(self.after_step7(manifest['inventory_sha256']), 0)
        self.assertEqual(type(self).forwards, before)


if __name__ == '__main__':
    unittest.main()

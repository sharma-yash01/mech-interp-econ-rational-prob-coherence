"""Development-only fixtures for the D40 rebuild and O28 measurement."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.models.adapters import load_tokenizer, tokenize
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.shared.templates import variants
from econ_interp.stage0.stimuli.label_swap import swap_labels
from econ_interp.stage0.stimuli.pair_inputs import (
    design_row, option_a_replacements, pair_policy, exact_span_rule, presentation_span_match,
)
from econ_interp.stage0.stimuli.pairs import select
from econ_mechanistic.stage1.screen import handoff_bands, signed_record, route_handoff
from support import fixture_config

ROOT = Path(__file__).resolve().parents[1]
GATES = parse_data((ROOT/'config/gates.yaml').read_bytes())
MODELS = pair_policy(ROOT)['exact_option_a_span_rebuild']['models']
FIT = {'fit_splits': ['pilot'], 'spec': {'family': 'ev', 'noise': {'kind': 'contextual', 'link': 'logit'}},
       'params': {'noise_scale': 1., 'position': 0., 'label': 0., 'lapse': 0.}}


class Job2Restart(unittest.TestCase):
    def test_crossings_and_matched_intervals_with_recrossing(self):
        rows = []
        layers = [f'model.layers.{i}' for i in range(6)]
        for layer, (span, answer) in enumerate(zip([.9, .65, .45, .55, .4, .3], [.1, .2, .4, .49, .6, .8])):
            for pair_id, direction in enumerate((-1., 1., 1.)):
                pair = {'id': str(pair_id), 'cell': 1, 'cluster_id': str(pair_id), 'b_type': 'risky',
                        'a_first_sign': 1, 'predicted_change': direction}
                for role, recovery in (('a_span', span), ('answer_position', answer)):
                    rows.append(signed_record(pair, layer=layer, module=layers[layer], role=role,
                                              baseline=0., swapped=direction, patched=direction*recovery, valid_mass=1.))
        controls = [{'max_abs_logit_effect': .01}]
        kwargs = dict(layers=layers, thresholds=(.5, .7), repetitions=35, seed=1)
        bands = handoff_bands(rows, controls, **kwargs)
        core, broad = bands['bands']
        self.assertEqual((core['layers'], broad['layers']), ([4], [1, 2, 3, 4, 5]))
        self.assertEqual(core['crossings']['a_span']['below'], [2, 4])
        self.assertEqual((core['span_endpoint']['layer'], broad['answer_endpoint']['layer']), (4, 5))
        self.assertEqual(core['answer_endpoint']['answer_position']['ci95'], [.6, .6])
        self.assertEqual(bands['control_errors'], controls)
        self.assertEqual(rows[0]['patch_effect'], -.9)
        self.assertEqual(rows[0]['signed_patch_effect'], .9)
        pairs = [{'id': str(i)} for i in range(3)]
        routing = dict(layers=layers, attention_path='attention', repetitions=35, seed=1, cost_max=.2,
                       npe_min=.5, count=3, basis='point_estimate_with_cluster_ci')
        with (patch('econ_mechanistic.stage1.screen.route', return_value={'knockouts': []}),
              patch('econ_mechanistic.stage1.screen.cross_label_diagnostic', return_value=[])):
            out = route_handoff(None, pairs, {'handoff': bands, 'measurements': rows},
                                {'scientific_checks': {'D40': {'1': {'decision': 'FAIL'}}}}, **routing)
        self.assertEqual({site['role'] for site in out['sites']}, {'answer_position'})
        self.assertEqual(len(out['blocked']), 5)
        overlap = [dict(row, signed_patch_effect=.9) if row['layer'] >= 1 and row['role'] == 'answer_position'
                   else row for row in rows]
        summary = handoff_bands(overlap, [], **kwargs)['bands'][0]
        self.assertTrue(summary['overlapping_crossings'])
        self.assertEqual(summary['status'], 'UNRESOLVED')

    def test_exact_selection_refuses_unverified_or_short_cells(self):
        self.assertTrue(all(exact_span_rule(pair_policy(ROOT), model)['splits'] == ['train', 'validation']
                            for model in MODELS))
        a = Lottery.two('1/2', 18, 2).as_dict()
        donor = Lottery.two('1/2', 18, 4).as_dict()
        rows = [dict(id=str(sign), split='train', problem_id='problem', a_label_sign=sign, a_first_sign=1,
                     a=a, b=a, corrected_gap=0., template='canonical', frame='canonical', b_type='risky',
                     option_a_token_length=21, item_index=0) for sign in (-1, 1)]
        candidates = [dict(cell=1, split='train', problem_id='problem', rank=0, a=donor,
                           option_a_token_length=22)]
        args = dict(cell=1, count=2, seed=7, iso_tolerance=.001, exact_splits=('train', 'validation'))
        result = select(rows, [], FIT, GATES, constructed=candidates, **args)
        self.assertEqual((result['status'], result['pairs']), ('INSUFFICIENT', []))
        candidates[0].update(all_presentations_equal=True, option_a_token_length=21)
        result = select(rows, [], FIT, GATES, constructed=candidates, **args)
        self.assertEqual(result['status'], 'CONSTRUCTED')
        self.assertEqual({row['donor_token_length'] for row in result['pairs']}, {21})

    def test_rendered_d40_for_each_registered_tokenizer(self):
        cfg = fixture_config()
        original = [p for p in variants(generate(cfg)['problems'][0], cfg)
                    if p['frame'] == 'canonical' and p['labels']]
        prompts = [{**prompt, 'split': 'train'} for prompt in original]
        prompts += [swap_labels(prompt) for prompt in prompts]
        by_id = {prompt['id']: prompt for prompt in prompts}
        templates = {template.id: template for template in cfg.templates}
        for model in MODELS:
            with self.subTest(model=model):
                spec = load(ROOT/f'config/models/{model}.yaml', ModelConfig)
                external = os.environ.get('Y1_72B_TOKENIZER_DIR') if model == MODELS[0] else None
                if external:
                    from transformers import AutoTokenizer
                    tokenizer = AutoTokenizer.from_pretrained(external, local_files_only=True)
                else:
                    try:
                        tokenizer = load_tokenizer(spec)
                    except OSError:
                        self.skipTest(f'Pinned tokenizer not cached for {model}')

                def length(prompt):
                    return len(tokenize(tokenizer, prompt, spec, assistant_prefill=None)['sites']['a']['span'])

                rows = [design_row(p, length(p)) for p in prompts]
                for row in rows:
                    row['corrected_gap'] = 0.
                gates = {**GATES, 'behavior': {**GATES['behavior'], 'near_indifference_abs_gap_max': 1e9}}

                def donor_length(row, option):
                    source = by_id[row['formal_prompt_id']]
                    rendered = option_a_replacements(source, option, by_id, templates)
                    return length(rendered[source.get('label_assignment') == 'swapped'])

                exact = presentation_span_match(rows, FIT, gates,
                                                ('train',), donor_length)
                group = [row for row in rows if row['template'] == 'canonical' and row['a_first_sign'] == 1]
                row = group[0]
                self.assertEqual({(r['a_label_sign'], r['a_first_sign']) for r in rows},
                                 {(-1, -1), (-1, 1), (1, -1), (1, 1)})
                self.assertTrue(exact(row, row['a']))
                original = Lottery.from_dict(row['a'])
                probability, high = max(original.outcomes, key=lambda outcome: outcome[1])
                replacement = Lottery.two(probability, high, 1).as_dict()
                self.assertNotEqual(replacement, row['a'])
                self.assertTrue(exact(row, replacement))
                changed = Lottery.two('1/123', 123456789, 2).as_dict()
                self.assertFalse(exact(row, changed))

    def test_shell_worker_exit_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'scripts').mkdir()
            shutil.copyfile(ROOT/'scripts/launch_job2_pre_freeze.sh', root/'scripts/launch_job2_pre_freeze.sh')
            stub = root/'python'
            stub.write_text('#!/usr/bin/env bash\nexit "$STUB_RC"\n')
            stub.chmod(0o700)
            (root/'artifacts/job1/fixture/probe-inputs').mkdir(parents=True)
            (root/'artifacts/job1/fixture/probe-inputs/probe-design.json').touch()
            cmd = ['bash', 'scripts/launch_job2_pre_freeze.sh', 'worker', 'run', 'fixture']
            env = {**os.environ, 'Y1_LOG_DIR': str(root), 'Y1_PYTHON': str(stub)}
            commit = 'a'*40
            git = root/'git'
            git.write_text(f'#!/usr/bin/env bash\nprintf "%s\\n" {commit}\n')
            git.chmod(0o700)
            env['PATH'] = str(root)+':'+env['PATH']
            receipt = root/f'job2-pre-freeze-{commit}'/'fixture.run.exit'
            receipt.parent.mkdir()
            for rc in (0, 2):
                receipt.write_text('running\n')
                output = subprocess.run(cmd, cwd=root, env={**env, 'STUB_RC': str(rc)}, capture_output=True)
                self.assertEqual(output.returncode, rc, output.stderr)
                self.assertEqual(receipt.read_text(), f'{rc}\n')
                self.assertFalse(receipt.with_suffix('.exit.partial').exists())

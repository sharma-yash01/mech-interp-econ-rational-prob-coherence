"""Synthetic Job 1 to Job 2 acceptance with no checkpoint or study responses."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.templates import render
from econ_interp.stage0.stimuli.label_swap import swap_labels
from econ_mechanistic.shared.encoding import encode_pair
from econ_mechanistic.shared.fixture_drivers import Fixture, main
from econ_mechanistic.shared.fixture_job2 import FixtureTokenizer
from econ_mechanistic.stage1 import screen
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.shared.target_acceptance import parity
from econ_mechanistic.stage1.probe_profiles import grid_profile, rsa_power_curve
from econ_mechanistic.stage1.routing import knockout, knockout_batch
from test_v26_drivers import config, row


TEMPLATE = {'prefix': 'Choose one gamble.', 'instruction': 'Answer with only the {label_kind} {labels}.',
            'few_shot': ''}
SPEC = SimpleNamespace(chat_template='instruct', leading_space=False)


def lottery(dollars):
    return {'outcomes': [['1', str(dollars)]]}


def bundle():
    cfg = config()
    cfg['model']['vocab_size'] = 128
    tokenizer = FixtureTokenizer()
    prompts, pairs, collected, clusters = [], [], {}, {}
    for index in range(8):
        problem = f'problem-{index}'
        clusters[problem] = problem
        order = 'forward' if index < 4 else 'reverse'
        formal = {'kind': 'choice', 'options': [lottery(20+index), lottery(40)]}
        prompt = {**render(formal, SimpleNamespace(**TEMPLATE), 'canonical', order), 'formal': formal,
                  'id': f'formal-{index}', 'problem_id': problem, 'template': 'canonical', 'frame': 'canonical',
                  'order': order, 'split': 'fixture', 'analysis': 'primary', 'ledger_id': f'ledger-{index}'}
        swapped = swap_labels(prompt)
        prompts.extend([prompt, swapped])
        selected = swapped if index % 2 else prompt
        binding = {k: selected[k] for k in ('problem_id', 'template', 'frame', 'split')}
        binding.update(formal_prompt_id=selected['id'], id=f'collected-{index}',
                       a_first_sign=1 if order == 'forward' else -1, b_type='sure')
        donor = lottery(100 if index == 0 else 30+index)
        pairs.append({'id': f'pair-{index}', 'cell': 1 if index % 2 else 3, 'recipient': binding,
                      'donor_a': donor, 'predicted_change': 1 if index % 2 else -1})
        actual = tokenize(tokenizer, selected, SPEC, assistant_prefill=None)
        collected[binding['id']] = {k: actual[k] for k in ('input_ids', 'answer_position', 'label_ids', 'sites')}
        collected[binding['id']]['label_ids'] = [ord('B'), ord('A')] if index % 2 else [ord('A'), ord('B')]
    inputs = {'prompts': prompts, 'pairs': pairs, 'clusters': clusters, 'templates': {'canonical': TEMPLATE},
              'assignments': dict.fromkeys(clusters, 'fixture'), 'collected_encoding': collected}
    for name, start, count in [('train', 0, 16), ('validation', 20, 8)]:
        inputs[name] = [{**row(i, name), 'attention_mask': [1]*4, 'b_type': 'sure',
                         'parsed_numbers': [i % 3, i % 5], 'dissociation': True,
                         'targets': {'utility': float(i), 'ev': float(i % 7), 'max_payoff': float(i % 4)}}
                        for i in range(start, start+count)]
    targets = np.arange(1., 9.)
    profile = {'grid': [.5, 1., 1.5], 'targets': [targets.tolist()]*3,
               'predictions': [targets.tolist(), (targets-1).tolist(), (targets-2).tolist()],
               'mask': [True]*8, 'behavioral_ci': [.4, .6]}
    inputs['profiles'] = {'curvature': profile, 'weighting': profile}
    inputs['number_geometry'] = {'features': np.sqrt(targets)[:, None].tolist(), 'payoffs': targets.tolist(),
                                 'grid': [.5, 1., 1.5], 'behavioral_draws': [.85, .86, .84, .9]}
    cfg['probe'] = {'outer_folds': 2, 'inner_folds': 2, 'alpha_grid': [.01, 1.]}
    cfg['job2'] = {'inputs': inputs, 'freeze': {'purpose': 'fixture', 'eligibility': 'ELIGIBLE',
                    'inputs_sha256': digest(inputs), 'model_sha256': digest(cfg['model'])},
                   'archive': {'shard_bytes': 256, 'metadata_bytes': 8192, 'temporary_bytes': 8192,
                               'io_bytes_per_second': 1e6, 'dtype': 'float32'}}
    return cfg


class Job2Fixtures(unittest.TestCase):
    def test_pair_encoder_replays_job1_and_only_replaces_a(self):
        inputs = bundle()['job2']['inputs']
        prompts = {p['id']: p for p in inputs['prompts']}
        templates = {'canonical': SimpleNamespace(**TEMPLATE)}
        for pair in inputs['pairs']:
            encoded = encode_pair(pair, prompts, templates, FixtureTokenizer(), SPEC, revision='tiny',
                                  assignments=inputs['assignments'], clusters=inputs['clusters'],
                                  allowed_splits={'fixture'})
            recipient, donor = (encoded[key] for key in ('recipient', 'donor'))
            self.assertEqual({k: recipient[k] for k in inputs['collected_encoding'][recipient['id']]},
                             inputs['collected_encoding'][recipient['id']])
            self.assertEqual(recipient['label_ids'], donor['label_ids'])
            for position in ('recipient', 'donor'):
                self.assertEqual(encoded[position]['cluster_id'], pair['recipient']['problem_id'])
            source = recipient['sites']['b']['span']
            replacement = donor['sites']['b']['span']
            self.assertEqual([recipient['input_ids'][i] for i in source], [donor['input_ids'][i] for i in replacement])

    def test_oriented_ratio_and_zero_denominator(self):
        rows = [{'cluster_id': str(i), 'b_type': 'sure', 'role': 'a_final', 'layer': 0, 'a_first_sign': 1,
                 'screen': 'all', 'predicted_change': sign, 'baseline_gap': 0, 'patched_gap': patch_gap,
                 'input_swap_gap': input_gap} for i, (sign, patch_gap, input_gap) in enumerate([(1, 1, 1), (-1, -3, -9)])]
        value = screen.localization_table(rows, repetitions=20, seed=1)[0]
        self.assertAlmostEqual(value['estimate'], .4)
        self.assertIsNotNone(value['ci95'])
        self.assertIsNone(screen.pooled_ratio(rows, [1, 2], [1, -1], repetitions=20, seed=1)['estimate'])

    def test_shape_mixed_batched_interventions_match_serial(self):
        with TemporaryDirectory() as directory:
            from test_v26_drivers import ROOT
            state = Fixture(config(), Path(directory), ROOT)
            kernel = state.kernel
            recipients = [state.row(row(2)), state.row({**row(3), 'input_ids': [3, 7, 9, 31, 22], 'answer_position': 4})]
            donors = [state.row(row(5)), state.row(row(7))]
            site = Site('model.layers.0', 'a_final')
            cache = {}
            attention = ['model.layers.1.self_attn']
            serial = [kernel.baseline(r) for r in recipients]
            swaps = [kernel.patch(r, d, site) for r, d in zip(recipients, donors)]
            drops = [knockout(kernel, r, attention, [1]) for r in recipients]
            for expected, actual in [(serial, kernel.baseline_batch(recipients, pad_token_id=0)),
                                     (swaps, kernel.patch_batch(recipients, donors, site, pad_token_id=0, donor_cache=cache)),
                                     (drops, knockout_batch(kernel, recipients, attention, [[1], [1]], pad_token_id=0))]:
                for left, right in zip(expected, actual):
                    for key in left:
                        torch.testing.assert_close(left[key], right[key], atol=1e-5, rtol=0)
            self.assertEqual(len(cache), 2)
            kernel.patch_batch(recipients, donors, site, pad_token_id=0, donor_cache=cache)
            self.assertEqual(len(cache), 2)
            kernel.patch_batch(recipients, [{**donors[0], 'input_ids': [3, 7, 18, 31]}, donors[1]], site,
                               pad_token_id=0, donor_cache=cache)
            self.assertEqual(len(cache), 3)
            self.assertEqual(parity(kernel, 'model.layers.0', attention[0], gap_atol=1e-5,
                                    gradient_rtol=1e-5, seed=3)['decision'], 'PASS')

    def test_planted_layer_and_routing_widen_only_where_required(self):
        def input_row(index, gap, *, donor=False):
            prompt = row(index, 'donor' if donor else 'recipient')
            if donor and index == 0:
                prompt['sites']['a']['span'] = [2]
            return {**prompt, 'gap': gap}

        pairs = []
        for i in range(8):
            sign = (-1)**i
            pairs.append({'id': str(i), 'cell': 1 if i % 2 else 3, 'template': 'canonical', 'frame': 'canonical',
                          'cluster_id': str(i), 'b_type': 'sure', 'a_first_sign': 1 if i < 4 else -1,
                          'predicted_change': sign, 'recipient': input_row(i, .4),
                          'donor': input_row(i, .4+sign, donor=True)})

        class Planted:
            revision, fixture = 'planted', True

            def check(self, rows):
                pass

            def baseline(self, row):
                return {'gap': row['gap']}

            def capture_sites(self, row, sites):
                return dict.fromkeys(sites)

            def patch(self, recipient, donor, site, source=None):
                fraction = {'a_final': .65, 'a_span': .9, 'answer_position': .1}[site.role]
                if site.module == 'layer.1':
                    fraction = .1
                return {'gap': recipient['gap']+fraction*(donor['gap']-recipient['gap']), 'valid_mass': .99}

        kernel = Planted()
        settings = {'layers': ['layer.0', 'layer.1'], 'repetitions': 24, 'seed': 8, 'npe_min': .5}
        result = screen.localize(kernel, pairs, primary={'position': 'first_listed', 'template': 'canonical',
                                                        'frame': 'canonical'}, **settings)
        self.assertEqual(result['decision'], 'PASS')
        self.assertEqual([(s['layer'], s['role']) for s in result['candidates']], [(0, 'a_final')])
        self.assertEqual(result['span_drops_by_cell'], {'1': 0, '3': 1})
        with patch.object(screen, 'knockout', side_effect=lambda _, r, __, col: {'gap': r['gap']*(.5 if col == [1] else 1)}):
            routing = screen.route(kernel, pairs, result, attention_path='self_attn', cost_max=.2, count=3, **settings)
        self.assertEqual([(s['layer'], s['role']) for s in routing['sites']], [(0, 'a_span')])
        self.assertAlmostEqual(routing['knockouts'][0]['numbers']['estimate'], .5)

    def test_profile_reports_planted_peak_and_rejects_constant_signal(self):
        inputs = bundle()['job2']['inputs']
        rows = inputs['validation']
        result = grid_profile(**inputs['profiles']['curvature'], rows=rows, min_gain=.05, repetitions=20, seed=1)
        self.assertEqual(result['decision'], 'PASS')
        self.assertEqual(result['peak'], .5)
        phony = {**inputs['profiles']['curvature'], 'predictions': [[1.]*len(rows)]*3}
        self.assertEqual(grid_profile(**phony, rows=rows, min_gain=.05, repetitions=20, seed=1)['decision'], 'UNINFORMATIVE')
        rsa = rsa_power_curve(**{k: v for k, v in inputs['number_geometry'].items() if k != 'behavioral_draws'})
        self.assertEqual(rsa['peak'], .5)

    def test_subcommands_validate_chain_and_replay_archive(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output, cfg_file = root/'out', root/'input.json'
            settings = bundle()
            write_json(cfg_file, settings)
            args = ['driver', '--config', str(cfg_file), '--output', str(output)]
            site = {'layer': 0, 'role': 'a_final', 'screen': 'all', 'order': 1, 'estimate': .75}
            fake_screen = {'decision': 'PASS', 'branch_taken': 'candidates', 'candidates': [site]}
            fake_route = {'decision': 'PASS', 'sites': [site], 'knockouts': []}
            with patch('sys.argv', args), patch.object(screen, 'localize', return_value=fake_screen), \
                    patch.object(screen, 'route', return_value=fake_route):
                self.assertEqual(main(4), 0)
                self.assertEqual(main(5), 0)
                self.assertEqual(main(6), 0)
                report = read_json(output/'fixture-step06.json')
                self.assertFalse(report['scientific_pass'])
                self.assertEqual(report['result']['record_count'], 24)
                self.assertEqual(report['result']['profile_fixtures']['weighting']['peak'], .5)
                self.assertEqual(report['result']['sites'][0]['interpretation'], 'correlational')
                self.assertEqual(main(6), 0)
                self.assertEqual(report, read_json(output/'fixture-step06.json'))
                incomplete = deepcopy(settings)
                incomplete['job2']['inputs']['validation'][0]['split'] = 'test'
                incomplete['job2']['freeze']['inputs_sha256'] = digest(incomplete['job2']['inputs'])
                write_json(cfg_file, incomplete)
                with self.assertRaisesRegex(Blocked, 'protected'):
                    main(6)
                write_json(cfg_file, settings)
                report4 = read_json(output/'fixture-step04.json')
                write_json(output/'fixture-step04.json', {**report4, 'result': {}})
                with self.assertRaisesRegex(Blocked, 'Stale'):
                    main(5)

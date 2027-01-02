import unittest

from econ_interp.stage0.stimuli.pairs import DAS_POOL, digit_pattern, select
from econ_mechanistic.stage1.screen import deepest_span_block
from econ_mechanistic.stage2a.scoring import ev_cell3_equivalence, recovery
from test_job1_handoffs import GATES, fitted
from unittest.mock import patch


class Amendments(unittest.TestCase):
    def test_seven_layers_use_lower_bound_and_contiguity(self):
        sites = [{'layer': i, 'role': 'a_span', 'order': 1, 'screen': 'all',
                  'estimate': .8, 'ci95': [.70 if i != 8 else .69, .9]} for i in range(15)]
        chosen = deepest_span_block(sites, order=1, count=7, minimum=.70)
        self.assertEqual([s['layer'] for s in chosen], list(range(1, 8)))
        self.assertEqual(deepest_span_block(sites[4:], order=1, count=7, minimum=.70), [])

    def test_ev_null_uses_original_rows_without_changing_legacy_ratio(self):
        rows = [{'cluster_id': str(i), 'b_type': 'risky', 'baseline_gap': 0., 'patched_gap': .03,
                 'input_swap_gap': 1., 'predicted_change': 0., 'cell': 3} for i in range(3)]
        self.assertIsNone(recovery(rows, repetitions=10, seed=1)['estimate'])
        self.assertEqual(ev_cell3_equivalence(rows, GATES['cells']['cell2'],
                                               repetitions=10, seed=1)['decision'], 'PASS')
        for row in rows:
            row['patched_gap'] = .5
        self.assertEqual(ev_cell3_equivalence(rows, GATES['cells']['cell2'],
                                               repetitions=10, seed=1)['decision'], 'FAIL')

    def test_whole_line_pool_replaces_invalid_renderings_and_keeps_labels(self):
        rows = [{'split': 'train', 'template': 'one', 'frame': 'canonical', 'a_first_sign': 1,
                 'a_label_sign': sign, 'id': f'{sign}/{n}', 'problem_id': str(n), 'option_a_token_length': 8,
                 'a': {'outcomes': [['1/2', str(10+n)], ['1/2', '0']]}}
                for sign in (1, -1) for n in range(5)]
        with patch('econ_interp.stage0.stimuli.pairs.predicted_gap', return_value=0.):
            result = select(rows, rows, fitted(), GATES, cell=DAS_POOL, count=4, seed=2, iso_tolerance=.001,
                            validate_whole_line=lambda pair: pair['donor_problem_id'] != '1')
        self.assertEqual(result['status'], 'CONSTRUCTED')
        self.assertEqual(sorted(pair['recipient']['a_label_sign'] for pair in result['pairs']), [-1, -1, 1, 1])
        self.assertTrue(all(pair['donor_problem_id'] != '1' for pair in result['pairs']))

    def test_whole_line_pool_matches_payoff_digits_and_lets_the_chance_change(self):
        def option(chance, high):
            return {'outcomes': [[chance, str(high)], ['1/4' if chance == '3/4' else '1/2', '5']]}

        self.assertEqual(digit_pattern(option('1/2', 40)), digit_pattern(option('3/4', 25)))
        self.assertNotEqual(digit_pattern(option('1/2', 40)), digit_pattern(option('1/2', 100)))

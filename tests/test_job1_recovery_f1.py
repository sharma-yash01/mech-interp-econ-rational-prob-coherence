"""D74 recovery policy fixtures with synthetic pilot menus."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior import recovery_f1 as f1


ROOT = Path(__file__).resolve().parents[1]
POLICY = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
GATES = parse_data((ROOT/'config/gates.yaml').read_bytes())
SPECS = {s['id']: s for s in read_json(ROOT/POLICY['fit_specs'])}
LIMITS = POLICY['behavior']['recovery_numerical_tolerances']


def rows():
    return [{'id': str(i), 'split': 'pilot', 'family': 'gain', 'cluster_id': str(i),
             'frame': GATES['primary_analysis']['frame'], 'template': GATES['primary_analysis']['template'],
             'a_first_sign': 1, 'a_label_sign': (-1)**i, 'observed_probability': .4,
             'a': Lottery.two('1/3', 25+i, 0).as_dict(), 'b': Lottery.sure(10).as_dict()}
            for i in range(5)]


def optimizer(params, *, boundaries=()):
    return {'params': params, 'loss': .5, 'boundary_parameters': list(boundaries),
            'attempts': [{'params': params, 'loss': .5, 'success': True}]}


class FitRecoveryTests(unittest.TestCase):
    def test_midpoint_and_observed_boundary_rule(self):
        spec = SPECS['ev-contextual']
        truth = f1.midpoint(spec)
        self.assertAlmostEqual(truth['noise_scale'], .316227766, places=8)
        self.assertAlmostEqual(truth['lapse'], .1000005)
        self.assertEqual(truth['label'], 0.)
        observed = {**truth, 'lapse': spec['bounds']['lapse'][0]}
        with (patch.object(f1, 'fit', return_value=optimizer(observed, boundaries=('lapse',))),
              patch.object(f1, 'predictions', return_value=np.array([.5]*5))):
            accepted = f1.check_agent(rows(), spec, spec, GATES, observed, LIMITS, requirement='full')
        self.assertFalse(accepted['blocking'])
        self.assertEqual(accepted['status'], 'PASS')
        hard_to_recover = {**truth, 'lapse': spec['bounds']['lapse'][0], 'noise_scale': 5.}
        with (patch.object(f1, 'fit', return_value=optimizer(hard_to_recover, boundaries=('lapse',))),
              patch.object(f1, 'predictions', return_value=np.array([.5]*5))):
            selected = f1.check_agent(rows(), spec, spec, GATES, truth, LIMITS, requirement='full')
            rival = f1.check_agent(rows(), spec, spec, GATES, truth, LIMITS, requirement='predictions')
        self.assertTrue(selected['blocking'])
        self.assertIn('boundary', selected['blocking_failures'])
        self.assertIn('parameters', selected['blocking_failures'])
        self.assertEqual(rival['status'], 'FAIL')
        self.assertFalse(rival['blocking'])

    def test_unused_random_parameter_failure_is_recorded(self):
        spec = SPECS['crra-random_parameter']
        truth = f1.midpoint(spec)
        reference = f1.quadrature_spec(spec, 64)

        def predictions(design, candidate, gates, params):
            return np.array([.65 if len(candidate['noise']['standard_nodes']) == 64 else .45]*len(design))

        with (patch.object(f1, 'fit', return_value=optimizer(truth)),
              patch.object(f1, 'predictions', side_effect=predictions)):
            report = f1.check_agent(rows(), spec, reference, GATES, truth, LIMITS, requirement='diagnostic')
        self.assertEqual(report['status'], 'FAIL')
        self.assertIn('quadrature', report['failures'])
        self.assertFalse(report['blocking'])

    def test_64_point_winner_stops_affected_model(self):
        contextual, random = SPECS['crra-contextual'], SPECS['crra-random_parameter']
        design = rows()
        mapping = {row['cluster_id']: i for i, row in enumerate(design)}

        def predictions(loss):
            return [{'id': row['id'], 'loss': loss} for row in design]

        selection = {'best_by_family': {'crra': contextual['id']}}
        old = {contextual['id']: predictions(.4), random['id']: predictions(.6)}
        for loss, expected in [(.3, 'STOP_F2'), (.4, 'UNCHANGED'), (.6, 'UNCHANGED')]:
            with (self.subTest(loss=loss), patch.object(f1, 'fit', return_value=optimizer(f1.midpoint(random))),
                  patch.object(f1, 'cross_validate', return_value=predictions(loss)) as checked):
                report = f1.verify_family_selection(design, [contextual, random], GATES, selection, old, mapping, nodes=64)
                self.assertEqual(report['status'], expected)
                self.assertEqual(checked.call_args.args[-1], mapping)
                self.assertEqual(len(checked.call_args.args[1]['noise']['standard_nodes']), 64)
                if loss == .3:
                    self.assertEqual(report['changed_winners']['crra']['at_64'], random['id'])

    def test_missing_or_stale_boundary_review_blocks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = 'fixture'
            review = f'decisions/fit-boundary-{model}.yaml'
            boundaries = {'pilot': {'parameters': {'fit': ['lapse']}, 'sha256': 'a'*64}}
            self.assertEqual(f1.review_boundaries(root, model, review, boundaries)['status'], 'MISSING')
            fixture = {'kind': 'observed_fit_boundary_review', 'model': model, 'decision': 'ACCEPT',
                       'observed_sha256': 'stale', 'reviewed_by': 'fixture', 'reviewed_at': 'fixture',
                       'rationale': 'synthetic review record'}
            write_json(root/review, fixture)
            self.assertEqual(f1.review_boundaries(root, model, review, boundaries)['status'], 'STALE_OR_INVALID')
            write_json(root/review, {**fixture, 'observed_sha256': digest(boundaries)})
            self.assertEqual(f1.review_boundaries(root, model, review, boundaries)['status'], 'ACCEPTED')

    def test_missing_saved_prerequisites_do_not_start_or_move_recovery_outputs(self):
        entry = importlib.util.spec_from_file_location('recover_job1_f1', ROOT/'scripts/recover_job1_f1.py')
        driver = importlib.util.module_from_spec(entry)
        entry.loader.exec_module(driver)
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            model = 'gemma-2-9b-it'
            authority = root/f1.AUTHORITY
            authority.parent.mkdir()
            authority.write_bytes((ROOT/f1.AUTHORITY).read_bytes())
            prior = root/f'artifacts/job1/{model}/fit-recovery.json'
            write_json(prior, {'decision': 'FAIL', 'fixture': True})
            saved = prior.read_bytes()
            with patch.object(f1, 'run', side_effect=AssertionError('recovery started without old evidence')):
                with self.assertRaises(Blocked):
                    driver.run(root, 'recovery', model)
            self.assertEqual(prior.read_bytes(), saved)
            self.assertEqual(set(prior.parent.iterdir()), {prior})


if __name__ == '__main__':
    unittest.main()

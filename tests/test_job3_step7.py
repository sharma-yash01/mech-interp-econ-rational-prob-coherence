"""Serial Step 7 acceptance on formal and live synthetic fixtures."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, decision
from econ_interp.shared.io import digest, file_hash, read_json, write_json, write_parquet
from econ_interp.stage0.stimuli.development_pairs import load_view, publish_view, verify_view
from econ_mechanistic.shared.interventions import LiveInterventions, Site
from econ_mechanistic.shared.policy import REQUIRED, produce_transition
from econ_mechanistic.shared.study_job3 import user_rule
from econ_mechanistic.shared.study_job3_reports import publish
from econ_mechanistic.stage2a.step7 import SerialFits, measurements, run_grid, save_tensors, site_pool
from econ_mechanistic.stage2a.targets import predict, problem_permutation, rivals, same_choice_mapping
from test_mechanistic_kernels import TinyModel


ROOT = Path(__file__).resolve().parents[1]
POLICY = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
GATES = parse_data((ROOT/'config/gates.yaml').read_bytes())
TARGETS = ('ev', 'max_payoff', 'utility', 'min_payoff', 'probability_of_minimum', 'chance_of_winning')


def encoded(i, split):
    return {'id': str(i), 'problem_id': str(i), 'split': split, 'model_revision': 'tiny',
            'input_ids': [30, i, i, 31], 'answer_position': 3, 'label_ids': [65, 66],
            'sites': {'a': {'span': [1, 2], 'final': 2}}}


def pair(i, split, *, tie=False):
    expected = i % 2 == 0
    pred = {t: {'base_p_a': .9 if not expected else .1,
                'p_a': .9 if (expected if t in ('ev', 'min_payoff', 'probability_of_minimum', 'chance_of_winning')
                             or tie else not expected) else .1,
                'predicted_change': 4. if expected else -4.} for t in TARGETS}
    return {'id': f'{split}-{i}', 'recipient': encoded(i, split), 'donor': encoded(i ^ 1, split),
            'donor_problem_id': str(i ^ 1), 'cluster_id': str(i//2), 'b_type': 'risky', 'cell': i % 4 + 1,
            'template': 'canonical', 'primary': True, 'targets': pred}


def planted_kernel(width=4):
    class PoolOption(torch.nn.Module):
        def forward(self, x):
            answer = x[:, 3:4] + x[:, 1:3].sum(dim=1, keepdim=True)
            return torch.cat([x[:, :3], answer], dim=1)

    model = TinyModel(width=width).eval().requires_grad_(False)
    model.model.layers = torch.nn.ModuleList([torch.nn.Identity(), PoolOption()])
    model.model.norm = torch.nn.Identity()
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()
        model.lm_head.weight.zero_()
        model.lm_head.weight[65, 0] = 4.
        for token in range(1, 20):
            model.model.embed_tokens.weight[token, 0] = .5 if token % 2 else -.5
            model.model.embed_tokens.weight[token, 1] = (token % 7 - 3)/5
    return LiveInterventions(model, 'tiny', authorize=lambda _: None)


def gate_report(root, name, model, evidence):
    value = {'gate_id': name, 'step': 5, 'model': model, 'analysis': 'primary', 'inputs_sha256': digest(evidence),
             'statistic': None, 'ci95': None, 'threshold': {}, 'permuted_p95': None, 'decision': 'PASS',
             'branch_taken': 'synthetic_fixture', 'timestamp': '2026-12-30T00:00:00Z', 'git_commit': 'isolated-test'}
    filename = f'reports/gates/{model}.{name}.json'
    write_json(root/filename, value)
    return filename, value


def isolated_freeze(root, gates, model, split, output, *, assignments=None, extra_files=()):
    policy = deepcopy(POLICY)
    policy['coverage'].update(models=[model], main_primary_candidate=model)
    policy['authority'] = 'decisions/fixture-authority.yaml'
    policy['automation'].pop('execution_amendment', None)
    write_json(root/'config/scientific-spec.yaml', policy)
    write_json(root/'config/gates.yaml', gates)
    write_json(root/policy['authority'], {'instructions': {'automation_authority': 'accepted_for_HUMAN_1_through_5'}})
    write_json(root/split, {'assignments': assignments or {'synthetic': 'validation'}})
    evidence = {'scope': 'isolated synthetic workflow'}
    write_json(root/'evidence.json', evidence)
    write_json(root/'prereg/frozen.json', {
        **({'schema_version': 2} if extra_files else {}),
        'files': {name: file_hash(root/name) for name in ('config/gates.yaml', split, *extra_files)},
        'selections': {'eligibility': {'primary': model, 'models': {model: {'status': 'ELIGIBLE'}}}},
    })
    first = []
    transition_inputs = ['evidence.json']
    for name in REQUIRED['HUMAN-2']:
        blob = evidence
        if name == 'C2.certainty' and extra_files:
            blob = {'decision': 'PASS', 'risky_only': False}
            path = f'reports/{model}./{name}.evidence.json'
            write_json(root/path, blob)
            transition_inputs.append(path)
        first.append(gate_report(root, name, model, blob)[0])
    # Use the supported v1 evidence schema for the isolated predecessor; exercise the v2 producer for HUMAN-3/4.
    write_json(root/'decisions/HUMAN-2.json', {
        'schema_version': 1, 'kind': 'evidence_bound_policy_transition', 'fixture': False, 'gate_id': 'HUMAN-2',
        'model': None, 'decision': 'CONTINUE', 'policy_sha256': file_hash(root/'config/scientific-spec.yaml'),
        'authority_sha256': file_hash(root/policy['authority']), 'frozen_sha256': file_hash(root/'prereg/frozen.json'),
        'inputs': {name: file_hash(root/name) for name in transition_inputs},
        'outputs': {'prereg/frozen.json': file_hash(root/'prereg/frozen.json')},
        'gate_reports': {name: file_hash(root/name) for name in first},
    })
    sites = f'artifacts/job2/{model}/frozen-sites.json'
    write_json(root/sites, {'model': model, 'analysis': 'primary', 'sites': [
        {'layer': 0, 'role': 'a_span'}, {'layer': 0, 'role': 'a_final'}]})
    inputs = ['evidence.json']
    stage_evidence = evidence
    if extra_files:
        from econ_mechanistic.shared import fixture_drivers
        from test_v26_drivers import config, pairs, row

        settings = {**config(), 'pairs': pairs(), 'candidate_layer': 0, 'rows': [row(3)]}
        fixture = fixture_drivers.Fixture(settings, output, ROOT)
        stage_evidence = {'localization': fixture_drivers.localize(fixture), 'routing': fixture_drivers.route(fixture)}
        path = 'fixture-stage1-evidence.json'
        write_json(root/path, stage_evidence)
        inputs.append(path)
    site_reports = [gate_report(root, name, model, stage_evidence)[0] for name in REQUIRED['HUMAN-3']]
    produce_transition(root, gate='HUMAN-3', model=model, inputs=inputs, outputs=[sites],
                       gate_reports=site_reports, evaluation={'decision': 'CONTINUE', 'branch': 'sites_frozen'},
                       run_directory=output, run_id='synthetic-routing', predecessor='decisions/HUMAN-2.json')


class Step7Tests(unittest.TestCase):
    def test_recipient_presentation_applies_to_both_menus(self):
        import math

        fitting = {'spec': {'family': 'ev', 'noise': {'kind': 'contextual', 'link': 'logit'}},
                   'params': {'position': .25, 'label': .40, 'noise_scale': 1., 'lapse': 0.}}
        base = {'outcomes': [['1/2', '10'], ['1/2', '30']]}
        donor = {'outcomes': [['1/2', '20'], ['1/2', '40']]}
        b = {'outcomes': [['1', '25']]}
        for first in (-1, 1):
            for label in (-1, 1):
                result = predict({'a': base, 'b': b, 'a_first_sign': first, 'a_label_sign': label},
                                 donor, fitting, GATES)
                self.assertAlmostEqual(result['p_a'], 1/(1+math.exp(-(.25 + first*.25 + label*.40))))
                self.assertAlmostEqual(result['predicted_change'], .50)
        self.assertNotIn('utility', rivals('ev'))
        self.assertIn('utility', rivals('utility'))
        formal = pair(2, 'train')
        self.assertTrue(same_choice_mapping([formal], 'chance_of_winning', 'probability_of_minimum'))
        formal['targets']['chance_of_winning']['p_a'] = .6
        self.assertFalse(same_choice_mapping([formal], 'chance_of_winning', 'probability_of_minimum'))
        items = [pair(i, 'train') for i in range(2, 9)]
        assignment = problem_permutation([*items, items[0]], 4)
        self.assertEqual(set(assignment), set(assignment.values()))
        self.assertTrue(all(key != value for key, value in assignment.items()))

    def test_legacy_projection_and_split_guard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root/'pairs.parquet'
            rows = [{'id': split, 'recipient': {'split': split, 'problem_id': split},
                     'donor_problem_id': split, 'cell': 'das' if split == 'train' else 1}
                    for split in ('train', 'validation', 'test')]
            write_parquet(source, rows)
            publish_view(source, 'fixture')
            _, path, manifest = verify_view(source, 'fixture', source_hash=file_hash(source))
            self.assertEqual(load_view(path, manifest, {'train': 'train', 'validation': 'validation'}), rows[:2])
            with self.assertRaises(Blocked):
                load_view(path, manifest, {'train': 'train', 'validation': 'test'})
            write_parquet(path, rows)
            with self.assertRaises(Blocked):
                verify_view(source, 'fixture', source_hash=file_hash(source))

    def test_exploratory_authority_is_separate_from_job2_authority(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'decisions/old-job2.yaml'
            write_json(root/name, {'record_type': 'user_instruction_amendment', 'checkpoint_approval': False,
                                   'instructions': {'D75_job2_before_freeze': {'steps': [4, 5, 6]}}})
            for path in (None, name):
                with self.assertRaises(Blocked):
                    user_rule(root, path, 'K7_job3_step7_pre_freeze')

    def run_serial(self, output, *, tie=False, exploratory=False, branch='ev', control_seed=8,
                   ranks=(1, 2), utility_signal=False):
        gates = deepcopy(GATES)
        gates['bootstrap']['gate_B'] = 60
        gates['das'].update(ranks=list(ranks), random_subspaces_per_rank=2, permuted_fits=1)
        settings = deepcopy(POLICY['analysis']['das'])
        settings.update(epochs=20, batch_size=8)
        settings['optimizer']['lr'] = .05
        identity = {'analysis': 'exploratory' if exploratory else 'primary', 'model': 'tiny', 'model_revision': 'tiny',
                    'git_commit': 'isolated-test', 'causal_headline': 'causal_headline_unresolved'}
        width = max(4, max(ranks)+1)
        runner = SerialFits(planted_kernel(width), width, output, digest(identity), settings, 5, None, gates)
        sites = [Site('model.layers.0', 'a_span'), Site('model.layers.0', 'a_final')]
        training = [pair(i, 'train', tie=tie) for i in range(2, 10)]
        validation = [pair(i, 'validation', tie=tie) for i in range(10, 20)]
        if utility_signal:
            for example in [*training, *validation]:
                targets = example['targets']
                targets['utility'], targets['ev'] = targets['ev'], targets['utility']
        pools = {site: site_pool(training, site)[0] for site in sites}
        result = run_grid(runner, branch, sites, [], pools, validation, [4, 5, 6], list(ranks),
                          control_seeds=[control_seed], random_seeds={rank: [40+2*i, 41+2*i] for i, rank in enumerate(ranks)},
                          exploratory=exploratory)
        return result, identity, gates

    def test_b_final_timing_reuses_the_first_registered_fit(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            settings = deepcopy(POLICY['analysis']['das'])
            settings.update(epochs=1, batch_size=8)
            runner = SerialFits(planted_kernel(), 4, output, 'timing-fixture', settings, 5, None, GATES)
            site = Site('model.layers.0', 'b_final')
            training = [pair(i, 'train') for i in range(2, 10)]
            validation = [pair(i, 'validation') for i in range(10, 20)]
            for row in training + validation:
                for side in ('recipient', 'donor'):
                    row[side]['exploratory_sites'] = {'b_final': 2}
            args = (runner, 'ev', [], [site], {site: training}, validation, [4, 5, 6], [1])
            settings = {'control_seeds': [7], 'random_seeds': {1: [8]}, 'exploratory': True, 'grid_only': True}
            timing = run_grid(*args, **settings, time_first_fit=True)
            self.assertEqual(timing, run_grid(*args, **settings, time_first_fit=True))
            self.assertEqual(len(list((output/'fits').glob('*.pt'))), 1)
            self.assertEqual(run_grid(*args, **settings)['decision'], 'COMPLETE')
            self.assertEqual(file_hash(runner.complete_path(timing['job'])), timing['fit_sha256'])

    def test_serial_winner_and_frozen_transition(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            output = root/'artifacts/job3/tiny'
            result, identity, gates = self.run_serial(output)
            self.assertEqual(result['decision'], 'PASS', result['selection'])
            self.assertEqual(result['selection']['winner'], 'ev')
            self.assertEqual(result['selection']['site']['role'], 'a_span')
            self.assertEqual({r: len(v) for r, v in result['replay']['random'].items()}, {'1': 2, '2': 2})
            self.assertEqual(set(result['replay']['cues']), {'max_payoff', 'min_payoff', 'probability_of_minimum'})
            self.assertEqual(self.run_serial(output)[0], result)
            split = 'splits.json'
            isolated_freeze(root, gates, 'tiny', split, root/'artifacts/job2/tiny')
            path = output/'step07.json'
            write_json(path, result)
            payload = {'run_id': digest(identity), 'configuration': {'common': {'gates': gates}, 'step7': identity}}
            write_json(output/'run-config.json', {'payload': payload, 'snapshot_sha256': digest(payload)})
            args = dict(split_path=root/split, primary_model='tiny', snapshot_sha256=digest(payload))
            result = publish(root, output, path, identity, gates, confirmation_manifest=None, **args)
            self.assertEqual(result['human4'], 'pending_confirmation_manifest')
            with self.assertRaises(Blocked):
                decision(root, 'HUMAN-4', 'tiny')
            write_json(root/'procedure.json', {'scope': 'isolated synthetic confirmation'})
            units = [{'step': n, 'measurement': 'synthetic'} for n in (8, 9, 10)]
            write_json(root/'confirmation.json', {
                'schema_version': 1, 'model': 'tiny', 'freeze_sha256': file_hash(root/'prereg/frozen.json'),
                'winner_sha256': file_hash(root/'prereg/winner.json'), 'split_sha256': file_hash(root/split),
                'procedure': 'procedure.json', 'procedure_sha256': file_hash(root/'procedure.json'),
                'units': units, 'inventory_sha256': digest(units),
            })
            self.assertEqual(publish(root, output, path, identity, gates,
                                     confirmation_manifest='confirmation.json', **args)['human4'], 'CONTINUE')
            self.assertEqual(decision(root, 'HUMAN-4', 'tiny')['decision'], 'CONTINUE')
            write_json(root/'procedure.json', {'changed': True})
            with self.assertRaises(Blocked):
                decision(root, 'HUMAN-4', 'tiny')

    def test_exploratory_tie_and_output_isolation(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            output = root/'artifacts/job3/tiny/exploratory-pre-freeze'
            result, identity, gates = self.run_serial(output, tie=True, exploratory=True)
            self.assertEqual(result['decision'], 'UNRESOLVED')
            self.assertIsNone(result['selection']['winner'])
            path = output/'exploratory-step07.json'
            write_json(path, result)
            result = publish(root, output, path, identity, gates, split_path=root/'splits.json',
                             primary_model='tiny', confirmation_manifest=None, snapshot_sha256='synthetic')
            self.assertEqual(result['human4'], 'exploratory_only')
            self.assertFalse((root/'prereg/winner.json').exists())
            self.assertFalse((root/'decisions/HUMAN-4.tiny.json').exists())

    def test_unequal_span_and_test_rows(self):
        site = Site('model.layers.0', 'a_span')
        good = pair(2, 'train')
        bad = pair(3, 'train')
        bad['donor']['sites']['a']['span'] = [1]
        self.assertEqual(site_pool([good, bad], site)[0], [good])
        with TemporaryDirectory() as folder:
            output = Path(folder)
            runner = SerialFits(planted_kernel(), 4, output, 'synthetic', {}, 1, None, GATES)
            with self.assertRaisesRegex(Blocked, 'validation input pairs'):
                run_grid(runner, 'ev', [site], [], {site: [good]}, [pair(10, 'test')], [4, 5, 6], [1],
                         control_seeds=[8], random_seeds={1: [40]})

    def test_utility_grid_and_permuted_control_failure(self):
        # Supply the original targets for the control to make its validation IA tie
        # the selected fit exactly. The driver must record a failed C1 control.
        def unshuffled(pairs, target, *_):
            return [r['targets'][target]['p_a'] for r in pairs], {}

        with TemporaryDirectory() as folder, patch('econ_mechanistic.stage2a.step7.permuted_labels', unshuffled):
            root = Path(folder).resolve()
            output = root/'artifacts/job3/tiny'
            result, identity, gates = self.run_serial(output, branch='utility', control_seed=4)
            self.assertEqual({r['target'] for r in result['grid']}, {'utility', 'ev', 'max_payoff'})
            self.assertEqual(result['selection']['winner'], 'ev')
            self.assertEqual(result['permuted_decision'], 'FAIL')
            self.assertEqual(result['decision'], 'UNRESOLVED')
            self.assertNotIn('replay', result)
            write_json(root/'config/gates.yaml', gates)
            path = output/'step07.json'
            write_json(path, result)
            status = publish(root, output, path, identity, gates, split_path=root/'splits.json',
                             primary_model='tiny', confirmation_manifest=None, snapshot_sha256=None)
            self.assertEqual(status['human4'], 'blocked_at_C1')
            self.assertTrue((root/'decisions/NOGO-C1.permuted.tiny.yaml').is_file())
            self.assertFalse((root/'prereg/winner.json').exists())

    def test_serial_checkpoint_recovers_identical_rotation(self):
        site = Site('model.layers.0', 'a_span')
        kernel = planted_kernel()
        training = [pair(i, 'train') for i in range(2, 6)]
        validation = [pair(i, 'validation') for i in range(10, 14)]
        settings = {**POLICY['analysis']['das'], 'epochs': 3, 'batch_size': 2}
        baselines = measurements(kernel, validation)
        whole = [swap for _, swap in baselines]
        job = {'analysis': 'primary', 'kind': 'grid', 'target': 'ev', 'rank': 1, 'seed': 4, 'site': vars(site)}
        with TemporaryDirectory() as folder:
            output = Path(folder)
            resumed = SerialFits(kernel, 4, output/'resume', 'same-run', settings, 5, None, GATES)
            reference = SerialFits(kernel, 4, output/'reference', 'same-run', settings, 5, None, GATES)
            def interrupt(path, state):
                save_tensors(path, state)
                if path.suffixes[-2:] == ['.checkpoint', '.pt']:
                    raise RuntimeError('synthetic interrupted batch')
            with patch('econ_mechanistic.stage2a.step7.save_tensors', interrupt), self.assertRaises(RuntimeError):
                resumed.fit(job, site, training, validation, baselines, whole)
            actual, _ = resumed.fit(job, site, training, validation, baselines, whole)
            expected, _ = reference.fit(job, site, training, validation, baselines, whole)
            self.assertEqual(actual['losses'], expected['losses'])
            self.assertEqual(actual['rotation_sha256'], expected['rotation_sha256'])

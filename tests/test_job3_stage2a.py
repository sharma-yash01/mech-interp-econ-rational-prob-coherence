"""Synthetic closeout and live unrelated-corpus regression fixtures."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.stage0.stimuli.job3_inputs import cross_frame_pairs, cues, max_payoff_pairs
from econ_interp.shared.lotteries import Lottery
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.shared.measurements import ValidationRehearsal, require_unit
from econ_mechanistic.shared.stage2a_readiness import verify_completion
from econ_mechanistic.shared.study_confirmation import _publish
from econ_mechanistic.shared.study_stage2a import run_followup
from econ_mechanistic.stage2a.confirmation_plan import compile_units, index_pairs
from econ_mechanistic.stage2a.degradation import Degradation, donor_indices, judge
from econ_mechanistic.stage2a.followup_plan import declarations
from econ_mechanistic.stage2a.followup_scores import bridge, removed_share
from econ_mechanistic.stage2a.readouts import ROLES, fit_rows, load_records
from econ_mechanistic.stage2a.replay import control_bundle
from econ_mechanistic.stage2a.step8 import Confirmation
from support import TinyModel
from test_job3_step8 import PlantedKernel, design, lotto, winner


def replay(gates):
    gates['das'].update(permuted_fits=1, random_subspaces_per_rank=1)
    sealed = winner()
    entries = sealed['replay']
    site = entries['winner']['job']['site']

    def ref(target, seed, kind, rank=1):
        return {'job': {'target': target, 'site': site, 'rank': rank, 'seed': seed, 'kind': kind},
                'rotation_sha256': f'{target}-{rank}-{kind}'}

    entries['ranks'] = {str(rank): ref('utility', 1, 'grid', rank) for rank in (1, 2, 4, 8)}
    entries['winner'] = entries['ranks']['1']
    entries['permuted'] = [ref('utility', 2, 'permuted')]
    for cue in ('max_payoff', 'min_payoff', 'probability_of_minimum'):
        entries['cues'][cue] = {'fit': ref(cue, 1, 'cue'), 'permuted': [ref(cue, 2, 'permuted')]}
    return sealed


class Stage2a(unittest.TestCase):
    def test_d10_pool_preserves_the_other_cues_and_length_filter(self):
        formal, _, _ = design('validation')
        pairs = max_payoff_pairs(formal, 20, lambda _, donor: 4 if cues(Lottery.from_dict(donor))[2] != 20 else None)
        self.assertEqual(len(pairs), 2*len(formal))
        for row in pairs:
            base, donor = [cues(Lottery.from_dict(item)) for item in (row['recipient']['a'], row['donor_a'])]
            self.assertEqual(donor[:2], base[:2])
            self.assertIn(donor[2], (1, 19))
            self.assertEqual(row['donor_token_length'], 4)

    def test_train_receipts_bind_the_resolved_configuration(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {'model': 'tiny', 'fit_split': 'train', 'winner_sha256': 'w', 'rotation_sha256': 'r',
                      'train_ids_sha256': 'ids'}
            config = root/'run.json'
            write_json(config, record)
            refs = {}
            for role in ROLES:
                payload = root/f'{role}.payload.json'
                write_json(payload, {'fitted': role})
                path = root/f'{role}.json'
                write_json(path, {**record, 'role': role, 'files': {payload.name: file_hash(payload)},
                                  'run_config': {'path': config.name, 'sha256': file_hash(config)}})
                refs[role] = {'path': path.name, 'sha256': file_hash(path)}
            self.assertEqual(set(load_records(root, refs, 'tiny', 'w', 'r')), set(ROLES))
            write_json(config, {**record, 'train_ids_sha256': 'changed'})
            with self.assertRaisesRegex(Blocked, 'configuration changed'):
                load_records(root, refs, 'tiny', 'w', 'r')

    def test_train_readouts_and_non_estimable_summaries(self):
        rows = [{'split': 'train', 'id': f'{i}:{sign}', 'cluster_id': str(i),
                 'a_first_sign': sign, 'projection': [float(i)], 'value': 2.*i, 'gap': float(sign)}
                for i in range(5) for sign in (1, -1)]
        fits = fit_rows(rows, {'inner_folds': 2, 'alpha_grid': [.001, 1.]})
        self.assertEqual(fits['position_baseline']['mean_gap_by_listing_position'], {'1': 1., '-1': -1.})
        self.assertAlmostEqual(fits['value_readout_a_first']['weights'][0], np.sqrt(8), places=2)
        with self.assertRaisesRegex(Blocked, 'train rows only'):
            fit_rows([{**rows[0], 'split': 'test'}, *rows[1:]], {})
        row = {'baseline_gap': 0., 'patched_gap': 0., 'position_gap': 0., 'fitted_gap': 0.}
        self.assertIsNone(removed_share([row])['removed_share'])
        self.assertIsNone(bridge([{'cluster_id': '1', 'violation': False, 'disagrees': True}], (24, 1))['odds_ratio'])

    def test_live_degradation_uses_paired_corpora_and_same_layer(self):
        model = TinyModel()
        corpus = ([[4, 5, 6], [7, 8, 9]], [{'a'}, {'b'}],
                  [{'id': 'a', 'input_ids': [4, 5], 'label_ids': [65, 66], 'answer': 'A'},
                   {'id': 'b', 'input_ids': [7, 8, 9], 'label_ids': [65, 66], 'answer': 'B'}])
        limits = {'valid_label_mass_min': .95, 'ppl_rel_increase_max': .1, 'arc_easy_drop_max_pts': 2.}
        with TemporaryDirectory() as tmp:
            bench = Degradation(model, corpus, {'block_tokens': 3}, limits, 1, Path(tmp), {'model': 'tiny'})
            clean = bench.corpus_check('clean', (), None)
            altered = bench.corpus_check('whole', ('model.layers.0',), None)
            self.assertEqual(clean['wiki_tokens'], 4)
            self.assertEqual(altered['arc_questions'], 2)
            self.assertEqual(bench.corpus_check('whole', ('model.layers.0',), None), altered)
            self.assertEqual(judge(clean, altered, [.94], limits)['decision'], 'FAIL')
            self.assertEqual(judge(clean, altered, [], limits)['decision'], 'UNRESOLVED')
            self.assertFalse(model.model.layers[0]._forward_hooks)
        with self.assertRaisesRegex(Blocked, 'unrelated donor'):
            donor_indices([{'same'}, {'same'}], 1)

    def test_rehearsal_closeout_reuses_units_and_accounts_for_behavior_skip(self):
        formal, assignments, gates = design('validation')
        maximum = [{**row, 'id': f"max-{row['id']}", 'cell': 'max_payoff'} for row in formal[:2]]
        formal.extend([*cross_frame_pairs(formal), *maximum])
        index = index_pairs(formal, assignments, 'validation')
        sealed = replay(gates)
        bad_control = deepcopy(sealed)
        bad_control['replay']['cues']['max_payoff']['permuted'][0]['job']['rank'] = 2
        with self.assertRaisesRegex(Blocked, 'site/rank/target'):
            control_bundle(bad_control, gates, 'max_payoff')
        followup, omissions = declarations(index, sealed, gates, risky_only=False)
        units = compile_units(index, sealed, gates, split='validation', risky_only=False,
                              followup=followup, stage2a=True)
        manifest = {'units': units, 'inventory_sha256': digest(units), 'model': 'tiny', 'split': 'validation',
                    'winner_sha256': 'winner', 'procedure_sha256': 'procedure', 'omissions': omissions}
        raw = {pair['id']: pair for pair in formal}
        visits = []

        def load(unit):
            visits.append(digest(unit))
            for key in unit['pair_ids']:
                pair = raw[key]
                recipient = pair['recipient']
                problem = recipient['problem_id']
                sign = 1 if int(problem) % 2 else -1
                role = {**recipient, 'pair_id': key, 'sites': {'a': {'final': 1, 'span': [1]}}}
                donor_a = pair['donor_a'] if pair['cell'] != 2 or sign == 1 else lotto('.5', 5, 0)
                donor_gap = sign*.5
                if pair.get('donor_frame') == 'units':
                    donor_gap = -donor_gap
                targets = {target: {'predicted_change': float(sign), 'base_p_a': .5-sign*.2, 'p_a': .5+sign*.2}
                           for target in ('utility', 'max_payoff', 'ev')}
                yield {**pair, 'donor_a': donor_a, 'cluster_id': problem, 'b_type': 'risky', 'target_menu': recipient,
                       'a_first_sign': 1, 'targets': targets, 'recipient': {**role, 'gap': -sign*.5},
                       'donor': {**role, 'gap': donor_gap}, 'within_donor': {**role, 'gap': sign*.5}}

        class Kernel(PlantedKernel):
            def reverse_interchange(self, recipient, donor, sites, instrument):
                return {**super().reverse_interchange(recipient, donor, sites, instrument), 'valid_mass': .99}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root/'rehearsal'
            identity = {'run_id': 'fixture', 'model': 'exploratory-rehearsal-tiny', 'model_revision': 'tiny',
                        'freeze_sha256': 'freeze', 'winner_sha256': 'winner', 'split_sha256': 'split',
                        'procedure_sha256': 'procedure', 'human4_sha256': 'human4'}
            inventory = {'identity': identity, 'units': units}
            runner = ValidationRehearsal(Objects(root/'objects'), identity, inventory, digest(inventory),
                                         maximum_bytes=1<<20, directory=output/'receipts', authorize=lambda _: None)
            site = Site('model.layers.0', 'a_final')
            kernel = Kernel()
            instrument = lambda unit: unit['control']
            confirmer = Confirmation(runner, kernel, units, load_pairs=load, instrument=instrument,
                                     audit_projection=lambda *args: None, target='utility', site=site,
                                     last_layer=1, gates=gates, seed=4,
                                     degradation={'decision': 'UNRESOLVED', 'reason': 'pending_step10'})
            result = confirmer.execute()
            gate_dir = output/'reports/gates'
            write_json(gate_dir/'exploratory-tiny.C4.floor.json', {
                'gate_id': 'C4.floor', 'step': 8, 'model': 'tiny', 'analysis': 'exploratory',
                'decision': 'PASS', 'inputs_sha256': 'fixture', 'statistic': 1., 'ci95': [1., 1.],
                'branch_taken': 'rank_eligible', 'threshold': {}, 'permuted_p95': None,
                'timestamp': 'fixture', 'git_commit': None})
            _publish(root, output, 'tiny', manifest, result, gates, True, 'unresolved')
            write_json(root/'prereg/frozen.json', {'files': {}})
            write_json(root/'config/scientific-spec.yaml', {'analysis': {'degradation': {}}})

            class Benchmark:
                def __init__(self, *args):
                    pass

                def corpus_check(self, *args):
                    return {'mean_nll': 2., 'arc_accuracy': 1.}

            procedure = {'stage2a': {'readouts': {}, 'degradation': 'synthetic'}}
            reader = {'position_baseline': {'mean_gap_by_listing_position': {'1': 0.}}}
            model = SimpleNamespace(name='tiny', n_layers=2, revision='tiny', tokenizer_revision='tiny')
            fit = {'spec': {'family': 'ev', 'noise': {'kind': 'contextual', 'link': 'logit'}},
                   'params': {'position': 0., 'label': 0., 'lapse': 0., 'noise_scale': 1.}}
            for pair in formal:
                pair['recipient']['a_label_sign'] = 1
            options = {'runner': runner, 'kernel': kernel, 'load_pairs': load, 'instrument': instrument,
                       'apparatus': lambda: (SimpleNamespace(model=None), None), 'templates': {},
                       'winner': dict(sealed, causal_headline='unresolved'), 'spec': model,
                       'sub': {'seed': 4}, 'site': site, 'fits': {'ev': fit}, 'gates': gates,
                       'assignments': assignments, 'clusters': {}, 'behavioral_target': 'ev'}
            package = 'econ_mechanistic.shared.study_stage2a'
            with (patch(package+'.load_records', return_value=reader),
                  patch(package+'.load_assets', return_value=None),
                  patch(package+'.Degradation', Benchmark),
                  patch(package+'._supplements', return_value=([], {}, None, None))):
                run_followup(root, output, manifest, procedure, 9, **options)
                completed = run_followup(root, output, manifest, procedure, 10, **options)
                record = verify_completion(root, completed['completion'], 'tiny', analysis='exploratory')
                self.assertTrue(record['skipped'])
                self.assertFalse((root/'reports/gates').exists())
                forwards = len(visits)
                self.assertEqual(run_followup(root, output, manifest, procedure, 10, **options), completed)
                self.assertEqual(len(visits), forwards)
                completed_path = root/completed['completion']['path']
                self.assertEqual(file_hash(completed_path), completed['completion']['sha256'])
                with self.assertRaises(Blocked):
                    verify_completion(root, completed['completion'], 'tiny')
                with self.assertRaises(Blocked):
                    require_unit({'problem_id': '0', 'pair_id': '0', 'split': 'test'}, 'tiny')

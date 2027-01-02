from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from econ_interp.shared.checkpoint import Objects
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.stimuli.job3_inputs import arc_prompts, cross_frame_pairs, cues, degradation_bindings, heuristic_menus
from econ_mechanistic.shared.interventions import Site
from econ_mechanistic.shared.measurements import MeasurementRunner, ValidationRehearsal, require_unit
from econ_mechanistic.stage2a.confirmation_plan import compile_units, index_pairs
from econ_mechanistic.stage2a.scoring import recovery
from econ_mechanistic.stage2a.step8 import Confirmation

ROOT = Path(__file__).resolve().parents[1]


def lotto(p, high, low):
    return Lottery.two(p, high, low).as_dict()


def design(split):
    pairs = []
    for i in range(8):
        pair = str(i)
        pairs.append({'id': pair, 'cell': i//2+1, 'donor_problem_id': pair,
                      'donor_a': lotto('.5', 15, 0),
                      'recipient': {'id': pair, 'problem_id': pair, 'a': lotto('.5', 10, 0),
                                    'b': lotto('.5', 20, 0), 'split': split, 'a_first_sign': 1,
                                    'template': 'P0', 'frame': 'canonical', 'b_type': 'risky'}})
    gates = parse_data((ROOT/'config/gates.yaml').read_bytes())
    gates['primary_analysis'].update(template='P0', frame='canonical', position='first_listed')
    gates['bootstrap']['gate_B'] = 24
    return pairs, {row['id']: split for row in pairs}, gates


def winner(rank=1):
    site = {'module': 'model.layers.0', 'role': 'a_final'}
    refs = {str(k): {'job': {'rank': k, 'site': site}, 'rotation_sha256': f'learned-{k}'} for k in (1, 2, 4, 8)}
    return {'run_sha256': 'train', 'replay': {'winner': refs[str(rank)], 'ranks': refs,
             'permuted': [{'rotation_sha256': 'permuted'}],
             'random': {k: [{'seed': 77}] for k in refs},
             'cues': {'max_payoff': {'fit': refs['1']}}}}


class PlantedKernel:
    revision = 'tiny'
    floor = 1.

    def baseline(self, row):
        require_unit(row, self.revision)
        return {'gap': row['gap']}

    def patch(self, recipient, donor, site, *, instrument):
        require_unit(recipient, self.revision)
        require_unit(donor, self.revision)
        scale = self.floor if instrument is None else 0. if instrument.startswith(('permuted', 'random')) else 1.
        return {'gap': recipient['gap']+scale*(donor['gap']-recipient['gap']), 'valid_mass': .99}

    def reverse_interchange(self, recipient, donor, sites, instrument):
        require_unit(recipient, self.revision)
        require_unit(donor, self.revision)
        return {'gap': donor['gap'] if instrument != 'winner' else recipient['gap'] if len(sites) > 1 else 0.}


class Step8(unittest.TestCase):
    def executor(self, directory, *, split='validation', rank=1, frozen_units=None):
        rows, assignments, gates = design(split)
        index = index_pairs(rows, assignments, split)
        w = winner(rank)
        units = frozen_units or compile_units(index, w, gates, split=split, risky_only=False, followup=[])
        model = 'exploratory-rehearsal-tiny' if split == 'validation' else 'tiny'
        identifier = {'run_id': 'fixture', 'model': model, 'model_revision': 'tiny',
                      'freeze_sha256': 'freeze', 'winner_sha256': 'winner', 'split_sha256': 'split',
                      'procedure_sha256': 'procedure', 'human4_sha256': 'human4'}
        inventory = {'identity': identifier, 'units': units}
        objects = Objects(directory/'store')
        runner = ValidationRehearsal if split == 'validation' else MeasurementRunner
        self.runner = runner(objects, identifier, inventory, digest(inventory),
                             maximum_bytes=1<<20, directory=directory/'receipts',
                             authorize=lambda unit: self.assertEqual(unit['split'], split))
        self.loaded = []
        rows = {row['id']: row for row in rows}

        def load(unit):
            self.loaded.append(unit['measurement'])
            for pid in unit['pair_ids']:
                pair = rows[pid]
                direction = 1 if int(pid)%2 else -1
                menu = pair['recipient']
                donor_a = pair['donor_a'] if direction > 0 or pair['cell'] != 2 else lotto('.5', 5, 0)
                yield {**pair, 'donor_a': donor_a, 'cluster_id': pid, 'b_type': 'risky',
                       'target_menu': menu, 'recipient': {**menu, 'pair_id': pid, 'gap': -.6*direction},
                       'donor': {**menu, 'pair_id': pid, 'gap': .6*direction},
                       'targets': {'utility': {'predicted_change': float(direction), 'base_p_a': .25 if direction > 0 else .75,
                                               'p_a': .75 if direction > 0 else .25}}}

        self.kernel = PlantedKernel()
        self.units, self.identity, self.objects = units, identifier, objects
        return Confirmation(self.runner, self.kernel, units, load_pairs=load,
                            instrument=lambda unit: unit['control'], audit_projection=lambda *args: None,
                            target='utility', site=Site('model.layers.0', 'a_final'), last_layer=1,
                            gates=gates, seed=5, degradation={'decision': 'UNRESOLVED'})

    def test_floor_blocks_reads_and_reuses_only_committed_floor(self):
        with TemporaryDirectory() as folder:
            executor = self.executor(Path(folder))
            self.kernel.floor = .4
            result = executor.execute()[0]
            self.assertEqual(result['floor']['decision'], 'FAIL')
            self.assertFalse(result['ranks_read'])
            self.assertEqual(self.loaded, ['floor'])
            self.assertEqual(executor.execute()[0], result)
            self.assertEqual(self.loaded, ['floor'])

    def test_all_ranks_controls_and_both_audit_routes(self):
        for rank, key in [(1, 'rank_identity'), (2, 'content_audit')]:
            with self.subTest(rank=rank), TemporaryDirectory() as folder:
                executor = self.executor(Path(folder), rank=rank)
                results = executor.execute()
                actual = results[0]
                self.assertTrue(actual['ranks_read'])
                self.assertEqual(set(actual['rank_ia']), {'1', '2', '4', '8'})
                self.assertEqual(actual['reverse']['reverse_span']['mean'], 1.)
                self.assertEqual(actual['reverse']['self_repair_gap'], .5)
                self.assertEqual(actual['permuted']['decision'], 'PASS')
                self.assertTrue(actual['causal']['above_permuted_DAS_p95'])
                self.assertIn(key, actual)
                length = len(self.loaded)
                self.assertEqual(executor.execute(), results)
                self.assertEqual(len(self.loaded), length)

    def test_same_ledger_refuses_changed_winner_or_test_rehearsal(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            self.executor(directory)
            other = {**self.identity, 'winner_sha256': 'changed'}
            inventory = {'identity': other, 'units': self.units}
            with self.assertRaisesRegex(Blocked, 'second experiment'):
                ValidationRehearsal(self.objects, other, inventory, digest(inventory),
                                    maximum_bytes=1<<20, directory=directory/'another', authorize=lambda _: None)
            bad = {**self.units[0], 'split': 'test'}
            inventory = {'identity': self.identity, 'units': [bad]}
            with self.assertRaises(Blocked):
                ValidationRehearsal(self.objects, self.identity, inventory, digest(inventory),
                                    maximum_bytes=1<<20, directory=directory/'another', authorize=lambda _: None)
            with self.assertRaises(Blocked):
                MeasurementRunner(self.objects, self.identity, {'identity': self.identity, 'units': self.units},
                                  digest({'identity': self.identity, 'units': self.units}),
                                  maximum_bytes=1<<20, directory=directory/'another', authorize=lambda _: None)

    def test_compiled_inventory_crosses_human4_and_executes_protected_step8(self):
        from econ_interp.shared.guards import decision
        from econ_interp.shared.io import read_json
        from econ_mechanistic.shared.study_confirmation import compile_manifest
        from econ_mechanistic.shared.study_job3_reports import publish
        from econ_mechanistic.stage2a.confirmation_plan import FOLLOWUP
        from test_job3_step7 import Step7Tests, isolated_freeze

        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            pairs, assignments, gates = design('test')
            gates['stimuli']['splits']['test'] = len(assignments)
            output = root/'artifacts/job3/tiny'
            gates['das'].update(ranks=[1, 2, 4, 8], random_subspaces_per_rank=2, permuted_fits=1)
            index = index_pairs(pairs, assignments, 'test')
            for row in pairs:
                relative = f"design/{row['id']}.json"
                write_json(root/relative, row)
                index[row['id']].update(path=relative, file_sha256=file_hash(root/relative), equal_span=True)
            split = 'splits.json'
            write_json(root/split, {'assignments': assignments})
            write_json(root/'design.json', {'model': 'tiny', 'ledger': 's3://fixture/once', 'storage_policy': {},
                                            'split_sha256': file_hash(root/split), 'splits': {'test': index}})
            isolated_freeze(root, gates, 'tiny', split, root/'artifacts/job2/tiny', assignments=assignments,
                            extra_files=('design.json', *(r['path'] for r in index.values())))
            result, identity, study_gates = Step7Tests().run_serial(output, branch='utility',
                                                                      ranks=(1, 2, 4, 8), utility_signal=True)
            self.assertEqual(result['decision'], 'PASS', result['selection'])
            self.assertEqual(result['selection']['winner'], 'utility')
            self.assertEqual(gates['das'], study_gates['das'])
            replay = result['replay']
            path = output/'step07.json'
            write_json(path, result)
            payload = {'run_id': digest(identity), 'configuration': {'common': {'gates': gates}, 'step7': identity}}
            write_json(output/'run-config.json', {'payload': payload, 'snapshot_sha256': digest(payload)})
            options = dict(split_path=root/split, primary_model='tiny', snapshot_sha256=digest(payload))
            publish(root, output, path, identity, gates, confirmation_manifest=None, **options)
            followup = []
            for step, measurements in FOLLOWUP.items():
                for measurement in sorted(measurements):
                    if replay['winner']['job']['site']['role'] == 'a_span' and measurement.startswith('cross_frame'):
                        continue
                    rank = '1' if measurement in {'max_payoff', 'fixed_chance'} else str(replay['winner']['job']['rank'])
                    controls = ['baseline'] if measurement == 'cross_frame_behavior' else [
                        'winner', 'permuted:0', *(f'random:{rank}:{item["seed"]}' for item in replay['random'][rank])]
                    for control in controls:
                        ref = replay['permuted'][0] if control == 'permuted:0' else replay['winner']
                        if measurement == 'max_payoff' and control == 'winner':
                            ref = replay['cues']['max_payoff']['fit']
                        followup.append({'step': step, 'measurement': measurement, 'control': control, 'pair_ids': ['0'],
                                         'condition': 'fixture', 'instrument_sha256': ref['rotation_sha256'],
                                         'analysis': 'exploratory' if measurement == 'fixed_chance' else 'primary'})
            write_json(root/'procedure.json', {'design': 'design.json', 'ledger': 's3://fixture/once',
                                               'storage_policy': {}, 'followup': followup})
            manifest = compile_manifest(root, 'tiny', 'procedure.json')
            write_json(root/'confirmation.json', manifest)
            publish(root, output, path, identity, gates, confirmation_manifest='confirmation.json', **options)
            self.assertEqual(decision(root, 'HUMAN-4', 'tiny')['decision'], 'CONTINUE')
            executor = self.executor(root, split='test', frozen_units=manifest['units'])
            self.assertTrue(executor.execute()[0]['ranks_read'])
            self.assertEqual(read_json(root/'confirmation.json'), manifest)

    def test_d33_same_orientation_in_numerator_and_denominator(self):
        rows = [dict(cluster_id=str(i), b_type='risky', cell=cell, predicted_change=0 if cell == 2 else direction,
                     max_payoff_change=direction, baseline_gap=0, input_swap_gap=2*direction,
                     patched_gap=direction) for i, (direction, cell) in enumerate([(-1, 1), (1, 2)])]
        result = recovery(rows, repetitions=24, seed=1)
        self.assertEqual(result['estimate'], .5)
        self.assertEqual(result['ci95'], [.5, .5])


class Inputs(unittest.TestCase):
    def test_cross_frame_keeps_exact_formal_content(self):
        pairs, assignments, _ = design('test')
        rows = cross_frame_pairs(pairs)
        by_id = {row['id']: row for row in pairs}
        self.assertEqual(len(rows), 8)
        for row in rows:
            within = by_id[row['within_frame_pair_id']]
            self.assertEqual(row['recipient'], within['recipient'])
            self.assertEqual(row['donor_a'], within['donor_a'])
        index = index_pairs(pairs+rows, assignments, 'test')
        self.assertFalse(index[rows[0]['id']]['within_frame'])
        rounded = deepcopy(pairs[0])
        rounded['donor_a'] = lotto('1/3', 100, 0)
        with self.assertRaisesRegex(Blocked, 'rounds'):
            cross_frame_pairs([rounded])

    def test_heuristic_menu_donor_changes_only_operative_cue(self):
        pairs, assignments, gates = design('train')
        a, b = lotto('.5', 10, 0), lotto('.4', 30, 0)
        row = {**pairs[0]['recipient'], 'a': a, 'b': b, 'a_label_sign': 1}
        context = {'position': 0, 'label': 0, 'lapse': 0, 'noise_scale': 1, 'sensitivity': 1}
        noise = {'kind': 'contextual', 'link': 'logit', 'cue_scaling': 'none', 'position_clip_epsilon': 1e-8}
        # A is preferred by the fitted heuristic at the probability-of-minimum stage; B has greater EV.
        common = {'params': context, 'fit_splits': ['pilot', 'train']}
        result = heuristic_menus([row], [lotto('.6', 10, 0), lotto('.6', 11, 0)],
                                 assignments=assignments, value_fit={**common, 'spec': {'family': 'ev', 'noise': noise}},
                                 priority_fit={**common, 'spec': {'family': 'priority', 'noise': noise}},
                                 gates=gates, check_pair=lambda *_: True, source_splits=['train'], risky_only=True)
        self.assertEqual(result['distinct_menus'], 1)
        self.assertEqual(len(result['rows']), 1)
        selected = result['rows'][0]
        self.assertEqual(selected['cue'], 'probability_of_minimum')
        self.assertGreater(selected['priority_p_a'], .5)
        self.assertLess(selected['value_p_a'], .5)
        self.assertEqual(cues(Lottery.from_dict(selected['donor_a']))[::2], cues(Lottery.from_dict(a))[::2])

    def test_asset_hashes_and_arc_labels(self):
        policy = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())['analysis']['degradation']
        with TemporaryDirectory() as folder:
            root = Path(folder)
            datasets = {}
            for key, prefix in [('text', 'text'), ('arc', 'QA')]:
                name = f'{key}.json'
                write_json(root/name, [])
                datasets[key] = {k: policy[f'{prefix}_{k}'] for k in ('dataset', 'configuration', 'split')}
                datasets[key].update(revision='a'*40, files={name: file_hash(root/name)})
            write_json(root/'manifest.json', {'schema_version': 1, 'datasets': datasets})
            self.assertEqual(len(degradation_bindings(root, 'manifest.json', policy)), 3)
            write_json(root/'arc.json', [1])
            with self.assertRaisesRegex(Blocked, 'hash mismatch'):
                degradation_bindings(root, 'manifest.json', policy)
        arc = [{'id': '1', 'question': 'Q?', 'choices': {'label': ['1', '2'], 'text': ['one', 'two']}, 'answerKey': '2'}]
        self.assertEqual(next(arc_prompts(arc, lambda _, x: [ord(x)]))['answer'], 'B')
        with self.assertRaises(Blocked):
            list(arc_prompts(arc, lambda _, x: [ord(x), 0] if x == 'E' else [ord(x)]))


class LiveReverse(unittest.TestCase):
    def test_single_layer_agrees_with_swapped_patch_arguments(self):
        from pyvene import LowRankRotatedSpaceIntervention
        from econ_mechanistic.shared.fixture_drivers import Fixture
        from test_v26_drivers import config, pairs

        with TemporaryDirectory() as folder:
            test = Fixture({**config(), 'pairs': pairs()}, Path(folder), ROOT)
            pair = test.pairs()[0]
            recipient, donor = pair['recipient'], pair['donor']
            site = test.site()
            instrument = LowRankRotatedSpaceIntervention(embed_dim=test.width, low_rank_dimension=1)
            expected = test.kernel.patch(donor, recipient, site, instrument=instrument)['gap']
            single = test.kernel.reverse_interchange(recipient, donor, [site], instrument)['gap']
            self.assertAlmostEqual(float(single), float(expected), places=6)
            span = test.kernel.reverse_interchange(recipient, donor, [site, Site('model.layers.1', site.role)], instrument)
            self.assertTrue(-100. < float(span['gap']) < 100.)


class Audits(unittest.TestCase):
    def test_projection_content_detects_embedded_max_payoff(self):
        import numpy as np
        from econ_mechanistic.stage2a.confirmation_audit import content_audit

        rng = np.random.default_rng(41)
        rows = [dict(cluster_id=str(i), b_type='risky', utility=x[0], max_payoff=x[1], min_payoff=x[2],
                     probability_of_minimum=x[3], chance_of_winning=x[4], projection=[x[1]])
                for i, x in enumerate(rng.normal(size=(50, 5)))]
        _, _, gates = design('validation')
        result = content_audit(rows, gates['bottleneck']['content_audit'], repetitions=48, seed=2)
        self.assertEqual(result['decision'], 'FAIL')
        self.assertAlmostEqual(result['cues']['max_payoff']['partial_r2'], 1.)

    def test_rank_one_reports_correlations_and_undefined_strata(self):
        import numpy as np
        from econ_mechanistic.stage2a.confirmation_audit import rank_identity

        rng = np.random.default_rng(42)
        rows = [dict(cluster_id=str(i), b_type='risky', utility=x[0], ev=x[1], max_payoff=i%2, min_payoff=x[2],
                     probability_of_minimum=x[3], chance_of_winning=x[4], projection=[x[0]])
                for i, x in enumerate(rng.normal(size=(60, 5)))]
        _, _, gates = design('validation')
        limits = gates['bottleneck']['rank1_identity']
        result = rank_identity(rows, limits, repetitions=48, seed=2)
        self.assertEqual(result['decision'], 'PASS')
        self.assertEqual(result['positions'][0]['utility_spearman'], 1.)
        self.assertEqual(rank_identity(rows[:1], limits, repetitions=48, seed=2)['decision'], 'UNRESOLVED')


class Inventory(unittest.TestCase):
    def test_test_plan_requires_frozen_followup_controls_and_keeps_frame_pairs_out_of_c4(self):
        from econ_mechanistic.stage2a.confirmation_plan import FOLLOWUP

        pairs, assignments, gates = design('test')
        cross = cross_frame_pairs(pairs)
        index = index_pairs([*pairs, *cross], assignments, 'test')
        w = winner()
        followup = []
        for step, measurements in FOLLOWUP.items():
            for name in sorted(measurements):
                controls = ['baseline'] if name == 'cross_frame_behavior' else ['winner', 'permuted:0', 'random:1:77']
                ids = sorted(row['id'] for row in cross) if name.startswith('cross_frame') else ['0']
                for control in controls:
                    sha = 'permuted' if control == 'permuted:0' else 'learned-1'
                    followup.append({'step': step, 'measurement': name, 'control': control,
                                     'instrument_sha256': sha, 'pair_ids': ids, 'condition': 'synthetic',
                                     'analysis': 'exploratory' if name == 'fixed_chance' else 'primary'})
        units = compile_units(index, w, gates, split='test', risky_only=False, followup=followup)
        self.assertEqual({unit['step'] for unit in units}, {8, 9, 10})
        self.assertTrue(all(unit['pair_ids'] == sorted(assignments) for unit in units if unit['step'] == 8))
        self.assertEqual(units[0]['measurement'], 'floor')
        with self.assertRaisesRegex(Blocked, 'controls'):
            compile_units(index, w, gates, split='test', risky_only=False,
                          followup=[u for u in followup if u['control'] != 'random:1:77'])
        changed = deepcopy(followup)
        for row in changed:
            row['pair_ids'] = ['foreign']
        with self.assertRaisesRegex(Blocked, 'unknown'):
            compile_units(index, w, gates, split='test', risky_only=False, followup=changed)

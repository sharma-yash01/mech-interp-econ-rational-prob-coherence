"""D75: exploratory Job 2 before the freeze, on fixtures. No study response or checkpoint is read."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, no_go
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.stage0.stimuli import fixed_chance, probe_selections
from econ_interp.stage0.stimuli.probe_inputs import prepare
from econ_mechanistic.shared import pre_freeze, study_job2
from econ_mechanistic.stage1.study_probe import load_design
from tests.test_job2_probe_inputs import MODEL as PROBE_MODEL, build_root, study_config


ROOT = Path(__file__).resolve().parents[1]
MODEL = 'gemma-2-9b-it'
OUT = f'artifacts/job2/{MODEL}/{pre_freeze.NAME}'


class PreFreeze(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for name in ('config', 'decisions'):
            shutil.copytree(ROOT/name, self.root/name, ignore=shutil.ignore_patterns('NOGO-*', 'HUMAN-*', Path(pre_freeze.CONTINUATION_AUTHORITY).name))
        self.config = parse_data((ROOT/f'job2-config/{MODEL}.yaml').read_bytes())
        names = [self.config[k] for k in ('pairs', 'clusters', 'split_manifest')]
        names += [f'{d}/complete.json' for d in self.config['score_directories']]
        names += [f'{self.config[k]}/design_manifest.json' for k in ('stimuli', 'swapped_stimuli')]
        names += [f'artifacts/job1/{MODEL}/train-fit/{n}.json' for n in ('selected.fit', 'selection')]
        for name in names:
            write_json(self.root/name, {'fixture': name})
        write_json(self.root/f'artifacts/job1/{MODEL}/fit-recovery.json', {'decision': 'FAIL'})
        for gate in pre_freeze.GATES:
            self.gate(gate, 'FAIL' if gate in {'C7', 'C2.utility_gate'} else 'PASS')
        for target in ('econ_interp.stage0.cohort_freeze.repaired_stimulus_bindings',
                       'econ_interp.stage0.stimuli.fixed_chance.freeze_bindings'):
            mocked = patch(target, return_value=[])
            mocked.start()
            self.addCleanup(mocked.stop)

    def gate(self, gate, decision, branch='branch'):
        evidence = {'gate': gate, 'decision': decision}
        write_json(self.root/f'reports/{MODEL}./{gate}.evidence.json', evidence)
        write_json(self.root/f'reports/gates/{MODEL}.{gate}.json', {
            'gate_id': gate, 'step': 3, 'model': MODEL, 'analysis': 'primary', 'inputs_sha256': digest(evidence),
            'statistic': None, 'ci95': None, 'threshold': {}, 'permuted_p95': None, 'decision': decision,
            'branch_taken': branch, 'timestamp': '2026-12-29T00:00:00+00:00', 'git_commit': 'a'*40})

    def handoff(self, create=True):
        return pre_freeze.handoff(self.root, self.config, create=create)

    def test_a_failed_recovery_and_c7_are_recorded_and_do_not_block(self):
        with self.assertRaisesRegex(Blocked, 'Step 4 first'):
            self.handoff(create=False)
        value = self.handoff()
        self.assertEqual(value['fit_recovery']['decision'], 'FAIL')
        self.assertEqual((value['eligibility']['target_branch'], value['eligibility']['causal_headline']),
                         ('ev', 'unresolved_C7_failed'))
        # A later recovery rerun must not invalidate a run already under way.
        write_json(self.root/f'artifacts/job1/{MODEL}/fit-recovery.json', {'decision': 'PASS'})
        self.assertEqual(self.handoff(create=False), value)

    def test_screens_unresolved_gates_and_unbound_evidence_still_block(self):
        for gate, decision, branch, message in (
                ('C3', 'FAIL', 'repairs_exhausted', 'ineligible'), ('C3', 'FAIL', 'repair', 'NO-GO'),
                ('C3.confounds', 'FAIL', 'x', 'ineligible'), ('C2.coherence', 'FAIL', 'x', 'ineligible'),
                ('C2.utility_gate', 'UNRESOLVED', 'x', 'unresolved'), ('C7', 'UNRESOLVED', 'x', 'unresolved')):
            with self.subTest(gate=gate, decision=decision):
                original = read_json(self.root/f'reports/gates/{MODEL}.{gate}.json')['decision']
                self.gate(gate, decision, branch)
                with self.assertRaisesRegex(Blocked, message):
                    self.handoff()
                self.gate(gate, original)
        write_json(self.root/f'reports/{MODEL}./C3.evidence.json', {'changed': True})
        with self.assertRaisesRegex(Blocked, 'Unbound'):
            self.handoff()
        self.assertFalse((self.root/pre_freeze.snapshot_path(MODEL)).exists())

    def test_changed_inputs_other_models_and_a_finished_freeze_block(self):
        with self.assertRaisesRegex(Blocked, 'not authorized'):
            pre_freeze.authorize(self.root, 'qwen2.5-7b-instruct')
        write_json(self.root/'prereg/frozen.json', {'files': {}})
        with self.assertRaisesRegex(Blocked, 'without --pre-freeze'):
            self.handoff()
        (self.root/'prereg/frozen.json').unlink()
        self.handoff()
        write_json(self.root/self.config['clusters'], {'changed': True})
        with self.assertRaisesRegex(Blocked, 'Changed pre-freeze input'):
            self.handoff(create=False)
        (self.root/pre_freeze.AUTHORITY).unlink()
        with self.assertRaises(Blocked):
            self.handoff(create=False)

    def run_step(self, step, result, *, output=OUT, pre=True):
        import torch
        receipt = {'target': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'transformers': 'v'},
                   'backend': {'version': 'v'}, 'tolerances': {'gap_atol': 1e-3}}
        write_json(self.root/self.config['target_receipt'], receipt)
        localized = {**result, 'exploratory_sites': {'zero_effect_controls': [{'pass': False}]},
                     'span_drops_by_cell': {}}
        with (patch.object(study_job2, 'check_receipt'),
              patch.object(study_job2, '_pairs', return_value=([], None)) as pairs,
              patch.object(study_job2, 'load_model', return_value=(None, None)),
              patch.object(study_job2, 'LiveInterventions', return_value=SimpleNamespace()),
              patch.object(study_job2.screen, 'localize', return_value=localized),
              patch.object(study_job2.screen, 'route', return_value=dict(result)),
              patch.object(study_job2.screen, 'cross_label_diagnostic', return_value={}),
              patch.object(study_job2.screen, 'route_handoff', return_value={'sites': result.get('exploratory', [])}),
              patch('importlib.metadata.version', return_value='v'),
              patch.object(torch.cuda, 'is_available', return_value=True),
              patch.object(torch.cuda, 'get_device_capability', return_value=(10, 3))):
            value = study_job2.run(self.root, self.config, self.root/output, step=step, pre_freeze=pre)
        if pairs.called:
            self.assertIn('config/gates.yaml', pairs.call_args.kwargs['bound_files'])
        return value

    def test_steps_4_and_5_run_unfrozen_and_stay_out_of_the_frozen_route(self):
        site = {'layer': 4, 'role': 'a_final'}
        main = f'artifacts/job2/{MODEL}/main'
        with self.assertRaisesRegex(Blocked, 'HUMAN-2'):
            self.run_step(4, {}, output=main, pre=False)
        for output, pre in ((main, True), (OUT, False)):
            with self.assertRaisesRegex(Blocked, 'only those'):
                self.run_step(4, {}, output=output, pre=pre)
        self.assertEqual(self.run_step(4, {'decision': 'PASS', 'candidates': [{'estimate': .8}]})['decision'], 'PASS')
        done = self.run_step(5, {'decision': 'PASS', 'sites': [site],
                                 'knockouts': [{'candidate': site, 'numbers': {'estimate': .1}}]})
        self.assertEqual((done['decision'], done['branch']), ('CONTINUE', 'sites_frozen'))
        for step in (4, 5):
            value = read_json(self.root/OUT/f'step{step:02d}.json')
            self.assertEqual((value['analysis'], value['before_freeze'], value['fit_recovery']),
                             ('exploratory', True, 'FAIL'))
        report = read_json(self.root/f'reports/{pre_freeze.NAME}/gates/{MODEL}.C2.routing.json')
        self.assertEqual(report['analysis'], 'exploratory')
        self.assertFalse(list((self.root/'reports/gates').glob('*C2.localization*')))
        self.assertFalse(list((self.root/'decisions').glob('HUMAN-*')))
        self.assertEqual(pre_freeze.sites(self.root, self.root/OUT, MODEL)[1], [site])
        write_json(self.root/OUT/'step05.json', {})
        with self.assertRaisesRegex(Blocked, 'differs'):
            pre_freeze.sites(self.root, self.root/OUT, MODEL)

    def test_unresolved_localization_stops_only_the_pre_freeze_run(self):
        self.assertEqual(self.run_step(4, {'decision': 'UNRESOLVED', 'candidates': []})['decision'], 'UNRESOLVED')
        self.assertTrue((self.root/f'reports/{pre_freeze.NAME}/stops/NOGO-C2.localization.{MODEL}.yaml').is_file())
        no_go(self.root)
        self.assertEqual(self.run_step(5, {})['decision'], 'UNRESOLVED')
        with self.assertRaises(Blocked):
            pre_freeze.sites(self.root, self.root/OUT, MODEL)

    def test_o29_binds_unresolved_verdicts_and_keeps_the_probe_prerequisite_local(self):
        source = ROOT/pre_freeze.CONTINUATION_AUTHORITY
        shutil.copyfile(source, self.root/pre_freeze.CONTINUATION_AUTHORITY)
        with self.assertRaisesRegex(Blocked, 'inputs.json'):
            self.handoff()
        spec = parse_data((self.root/'config/scientific-spec.yaml').read_bytes())
        rule = spec['pairs']['exact_option_a_span_rebuild']
        binding = {'policy': rule, 'authority_sha256': file_hash(self.root/rule['authority'])}
        inputs = self.root/f'artifacts/job1/{MODEL}/pair-inputs/inputs.json'
        write_json(inputs, {'exact_option_a_span_rebuild': binding})
        write_json(self.root/fixed_chance.manifest_path(inputs.relative_to(self.root)),
                   {'splits': {split: {'count': 200} for split in ('train', 'validation')}})
        pairs = (self.root/self.config['pairs']).parent
        write_json(pairs/'supply.json', {})
        write_json(pairs/'manifest.json', {'model': MODEL, 'exact_option_a_span_rebuild': binding,
            'pair_input_manifest_sha256': file_hash(inputs),
            'files': {name: file_hash(pairs/name) for name in ('pairs.parquet', 'clusters.json', 'supply.json')}})
        self.assertTrue(self.run_step(4, {'decision': 'UNRESOLVED', 'candidates': []})['completed'])
        routed = self.run_step(5, {})
        self.assertEqual((routed['decision'], routed['completed'], routed['probe']),
                         ('UNRESOLVED', True, 'blocked_missing_site'))
        path, record = pre_freeze.verify_continuation(self.root, self.root/OUT, MODEL)
        self.assertEqual({r['decision'] for r in record['verdicts'].values()}, {'UNRESOLVED'})
        with self.assertRaisesRegex(Blocked, 'routed site'):
            pre_freeze.sites(self.root, self.root/OUT, MODEL)
        write_json(path, {**record, 'sites': [{'layer': 0, 'role': 'answer_position'}]})
        with self.assertRaisesRegex(Blocked, 'differs'):
            pre_freeze.verify_continuation(self.root, self.root/OUT, MODEL)

    def test_a_localization_fail_ends_behavior_only(self):
        self.assertEqual(self.run_step(4, {'decision': 'FAIL', 'candidates': []})['decision'], 'FAIL')
        self.assertEqual(self.run_step(5, {})['branch'], 'behavioral_only')
        with self.assertRaisesRegex(Blocked, 'routed site'):
            pre_freeze.sites(self.root, self.root/OUT, MODEL)


class PreFreezeInputs(unittest.TestCase):
    def test_step6_inputs_are_sealed_and_changes_refused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            cfg, _ = build_root(root)
            self.assertIsNone(pre_freeze.seal_probe(root, PROBE_MODEL, step=4))
            probe_selections.selections(root, cfg)
            prepare(root, probe_selections.inputs_config(cfg))
            sealed = pre_freeze.seal_probe(root, PROBE_MODEL, step=4)
            self.assertEqual(sealed['sealed_at_step'], 4)
            self.assertEqual(pre_freeze.seal_probe(root, PROBE_MODEL, step=6), sealed)
            bundle = load_design(root, study_config(cfg), load(root/'config/models/fixture.yaml', ModelConfig),
                                 parse_data((root/'config/gates.yaml').read_bytes()), freeze=sealed['files'])
            self.assertEqual((len(bundle['train']), len(bundle['validation'])), (48, 48))
            write_json(root/cfg['selections_output']/'geometry-draws.json', [])
            with self.assertRaisesRegex(Blocked, 'Changed pre-freeze input'):
                pre_freeze.seal_probe(root, PROBE_MODEL, step=6)

    def test_a_snapshot_never_opens_the_test_inventory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            name = 'inputs/manifest.json'
            write_json(root/name, {})
            files = {name: file_hash(root/name)}
            for step, message in ((4, 'test-only at Step 8'), (8, 'HUMAN-4')):
                with self.assertRaisesRegex(Blocked, message):
                    fixed_chance.read_pairs(root, 'fixture', name, step=step, split='test', bound_files=files)


if __name__ == '__main__':
    unittest.main()

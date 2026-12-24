# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.guards, econ_interp.shared.io via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Production scope, phase ordering and interrupted/resumed orchestration."""
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import yaml

from econ_interp.shared.config import StimuliConfig, load
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, write_json, read_json, write_parquet
from econ_interp.shared.sweep import Sweep, jobs, execute, inspect, preflight, resolve_models
from econ_interp.shared.joint import schedule_from_baseline

ROOT = Path(__file__).resolve().parents[1]


class FullSweep(unittest.TestCase):
    def setUp(self):
        self.spec = load(ROOT/'config/experiment/full-sweep.yaml', Sweep)

    def test_full_cartesian_scope_and_distinct_paths(self):
        expanded = jobs(ROOT, self.spec)
        self.assertEqual(len(expanded), 36)
        self.assertEqual(len({j['run'].output_path for j in expanded}), 36)
        for model in self.spec.models:
            selected = [j for j in expanded if j['model'] == model.id]
            self.assertEqual(len(selected), 6)
            self.assertEqual({j['condition'] for j in selected}, {'independent', 'joint'})
        for j in expanded:
            self.assertEqual(j['run'].purpose, 'study')
            self.assertIsNone(j['run'].subset_count)
            self.assertEqual(j['run'].precision, 'bfloat16')
            self.assertEqual(j['run'].capture, 'off')

    def test_missing_arm_phase_or_scale_member_is_not_a_full_sweep(self):
        for change in ('conditions', 'phases', 'models'):
            value = self.spec.model_dump()
            value[change].pop(0)
            with self.subTest(change=change), self.assertRaises(ValueError):
                Sweep.model_validate(value)
        with self.assertRaises(ValueError): jobs(ROOT, self.spec, 'test-inference')

    def test_no_query_when_any_prerequisite_is_missing(self):
        with tempfile.TemporaryDirectory() as d, \
                patch('econ_interp.shared.sweep.inspect', return_value={'gaps': [{'reason': 'missing final model'}]}), \
                patch('econ_interp.shared.collection.execute') as collect:
            with self.assertRaises(Blocked): execute(d, self.spec, 'pilot-inference')
            collect.assert_not_called()

    def test_local_rehearsal_template_cannot_enter_production_sweep(self):
        value = self.spec.model_dump()
        value['run_template'] = 'config/experiment/exploratory-local-independent.yaml'
        with self.assertRaisesRegex(ValueError, '[Ee]xploratory'):
            jobs(ROOT, Sweep.model_validate(value))

    def fixture(self, directory):
        root = Path(directory)
        shutil.copytree(ROOT/'config', root/'config')
        (root/'requirements').mkdir()
        (root/'requirements/linux-nvidia.lock').write_text('fixture-lock')
        write_json(root/'artifacts/stimuli/design_manifest.json', {'fixture': True})
        p = root/'config/joint/pilot-inference.yaml'
        p.parent.mkdir(exist_ok=True)
        p.write_text(yaml.safe_dump({'schema_version': 1, 'group_by': 'problem_id',
            'sort_by': ['item_index', 'frame', 'order'], 'maximum_turns': 100,
            'maximum_context_tokens': 8192, 'analysis_grouping': 'fixture'}))
        return root

    def test_pilot_input_check_ignores_tracking_files(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            (root/'requirements/linux-nvidia.lock').unlink()
            design = load(root/self.spec.study_design, StimuliConfig)
            inputs = root/'artifacts/stimuli'
            write_json(inputs/'prompts.json', [])
            write_json(inputs/'design_manifest.json', {
                'purpose': 'study', 'config_sha256': digest(design.model_dump()),
                'files': {'prompts.json': file_hash(inputs/'prompts.json'),
                          'construction_acceptance.json': 'optional'},
                'prompt_files': ['prompts.json'],
            })
            with patch('econ_interp.shared.collection.inputs') as validate:
                clean = inspect(root, self.spec, 'pilot-inference', target=True)
                self.assertEqual(clean['status'], 'COLLECTION_INPUTS_VERIFIED')
                self.assertEqual(validate.call_count, 6)
                for path in ('decisions/HUMAN-1.json', 'decisions/NOGO-profile.power.yaml',
                             'reports/readiness/local-software.json',
                             'artifacts/stimuli/construction_acceptance.json'):
                    write_json(root/path, {'status': 'FAIL', 'decision': 'STOP'})
                self.assertEqual(inspect(root, self.spec, 'pilot-inference', target=True), clean)

    def test_order_resume_and_identity_change_refusal(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            calls = []
            def collect(root, run, preflight=False):
                calls.append((run.model_config_path, run.context_mode, preflight))
                write_json(Path(root)/run.output_path/'complete.json', {
                    'status': 'PASS', 'identity': run.output_path, 'results_sha256': {'scores.parquet': 'fixed'},
                    'seconds': len(calls)})
                return {'status': 'PASS'}
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.joint.schedule_from_baseline', return_value={'fixture': True}), \
                    patch('econ_interp.shared.collection.execute', side_effect=collect):
                result = execute(root, self.spec, 'pilot-inference')
                self.assertEqual(result['jobs'], 12)
                self.assertEqual(len(calls), 24)
                self.assertEqual([(c[1], c[2]) for c in calls[:4]],
                                 [('independent', True), ('independent', False), ('joint', True), ('joint', False)])
                execute(root, self.spec, 'pilot-inference')
                self.assertEqual(len(calls), 48)  # Re-enter collectors to verify/reuse records.
                model = root/self.spec.models[-1].model_config_path
                model.write_text(model.read_text()+'\n# changed checkpoint input\n')
                with self.assertRaisesRegex(ValueError, 'identity mismatch'):
                    execute(root, self.spec, 'pilot-inference')
                self.assertEqual(len(calls), 48)

    def test_failure_never_skips_a_model_and_continues(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.collection.execute', side_effect=RuntimeError('target failed')) as collect:
                with self.assertRaisesRegex(RuntimeError, 'target failed'):
                    execute(root, self.spec, 'pilot-inference')
                self.assertEqual(collect.call_count, 1)

    def test_preflight_does_not_collect_or_fabricate_joint_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.collection.execute', return_value={'status': 'PASS'}) as collect, \
                    patch('econ_interp.shared.joint.schedule_from_baseline') as schedule:
                result = preflight(root, self.spec, 'pilot-inference')
            self.assertEqual(result['status'], 'INDEPENDENT_PREFLIGHT_PASSED_JOINT_DEFERRED')
            self.assertEqual(len(result['checked']), 6)
            self.assertEqual(len(result['deferred']), 6)
            schedule.assert_not_called()
            self.assertEqual(collect.call_count, 6)
            self.assertTrue(all(c.kwargs == {'preflight': True} for c in collect.call_args_list))
            self.assertFalse((root/'artifacts/full-sweep/_sweep').exists())

    def test_preflight_checks_joint_only_with_completed_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            for job in jobs(root, self.spec, 'pilot-inference'):
                if job['condition'] == 'independent':
                    write_json(root/job['run'].output_path/'complete.json', {'fixture': True})
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.collection.execute', return_value={'status': 'PASS'}) as collect, \
                    patch('econ_interp.shared.joint.schedule_from_baseline', return_value={'fixture': True}) as schedule:
                result = preflight(root, self.spec, 'pilot-inference')
            self.assertEqual(result['status'], 'PHASE_PREFLIGHT_PASSED')
            self.assertEqual(collect.call_count, 12)
            self.assertEqual(schedule.call_count, 6)
            self.assertTrue(all(c.kwargs == {'preflight': True} for c in collect.call_args_list))

    def test_preflight_failure_stops_before_next_model(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.collection.execute', return_value={'status': 'FAILED'}) as collect:
                with self.assertRaises(Blocked): preflight(root, self.spec, 'pilot-inference')
                self.assertEqual(collect.call_count, 1)

    def test_production_refuses_failed_preflight_without_collecting(self):
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            with patch('econ_interp.shared.sweep.inspect', return_value={'gaps': []}), \
                    patch('econ_interp.shared.collection.execute', return_value={'status': 'FAILED'}) as collect:
                with self.assertRaises(Blocked): execute(root, self.spec, 'pilot-inference')
                self.assertEqual(collect.call_count, 1)
                self.assertTrue(collect.call_args.kwargs['preflight'])

    def test_missing_tokenizer_assets_report_every_model_without_pinning(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root = self.fixture(d)
            original = {m.id: (root/m.model_config_path).read_bytes() for m in self.spec.models}
            with patch('huggingface_hub.HfApi.model_info', return_value=SimpleNamespace(sha='a'*40)), \
                    patch('transformers.AutoConfig.from_pretrained'), \
                    patch('transformers.AutoTokenizer.from_pretrained', side_effect=TypeError('missing tokenizer file')):
                report = resolve_models(root, self.spec, leading_space=False)
            self.assertEqual(report['status'], 'BLOCKED')
            self.assertEqual(len(report['models']), 6)
            for m in self.spec.models:
                self.assertEqual((root/m.model_config_path).read_bytes(), original[m.id])

    def test_schedule_is_bound_to_complete_uncorrupted_baseline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = [{'id': str(i), 'prompt': {'id': str(i), 'problem_id': 'problem',
                    'split': 'pilot', 'item_index': i}} for i in range(12)]
            sha = write_parquet(root/'scores.parquet', rows)
            write_json(root/'complete.json', {'condition': 'independent', 'status': 'PASS',
                       'results_sha256': {'scores.parquet': sha}})
            kwargs = dict(group_by='problem_id', sort_by=['item_index'], maximum_turns=12,
                          maximum_context_tokens=8192, analysis_grouping='fixture')
            value = schedule_from_baseline(root, 'artifacts/baseline', **kwargs)
            self.assertEqual(value['sequences'][0]['prompt_ids'], [str(i) for i in range(12)])
            with self.assertRaises(ValueError):
                schedule_from_baseline(root, 'artifacts/baseline', **{**kwargs, 'maximum_turns': 2})
            (root/'scores.parquet').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError, 'integrity'):
                schedule_from_baseline(root, 'artifacts/baseline', **kwargs)

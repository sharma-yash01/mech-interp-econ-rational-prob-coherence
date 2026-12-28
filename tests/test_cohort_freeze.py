"""Isolated synthetic assembly tests; no repository freeze or scientific PASS."""
from pathlib import Path
import tempfile
import unittest
import shutil

from econ_interp.shared.io import write_json, read_json, digest, file_hash
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.run_snapshot import resolve_configuration
from econ_interp.stage0.cohort_freeze import prepare, prepare_cli, finalize, ARTIFACTS, PRIMARY_FAILURE_AUTHORITY
from econ_interp.shared.guards import Blocked
from econ_mechanistic.shared.policy import produce_transition, REQUIRED

ROOT = Path(__file__).parents[1]


class CohortFreeze(unittest.TestCase):
    def fixture(self, root):
        policy = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
        policy['profile'].pop('acceptance_schema', None)  # Exercise the historical evidence contract.
        policy['analysis'].pop('job2', None)
        gates = parse_data((ROOT/'config/gates.yaml').read_bytes())
        write_json(root/'config/scientific-spec.yaml', policy)
        write_json(root/'config/gates.yaml', gates)
        write_json(root/'config/source_manifest.json', {})
        shutil.copytree(ROOT/'decisions', root/'decisions', ignore=shutil.ignore_patterns('NOGO-*'))
        for name in ('requirements.lock', 'PLAN.md', 'AGENTS.md'):
            (root/name).write_text('isolated assembly fixture\n')
        write_json(root/'environment.json', {'status': 'RESOLVED', 'requirements_sha256': file_hash(root/'requirements.lock')})
        configuration = dict(schema_version=1, kind='y1_combined_run_configuration',
            common={'scientific_policy': policy, 'gates': gates}, system={}, inference={}, interpretability={},
            persistence={'filename': 'run-config.json'}, required_paths=[])
        write_json(root/'config/run/joint-job.yaml', configuration)
        payload = {'run_id': 'assembly-fixture', **resolve_configuration(root)}
        snapshot = {'payload': payload, 'snapshot_sha256': digest(payload)}
        write_json(root/'run/run-config.json', snapshot)
        evidence = {'source': 'isolated synthetic validator input; not scientific measurements'}
        write_json(root/'evidence.json', evidence)
        write_json(root/'output.json', {'status': 'TIMING_RECORDED'})
        def report(gate, model=None, state='PASS'):
            return dict(gate_id=gate, step=2, model=model, analysis='primary', inputs_sha256=digest(evidence),
                        statistic=1., ci95=None, threshold={}, permuted_p95=None, decision=state, branch_taken='isolated_test',
                        timestamp='2026-12-10T00:00:00Z', git_commit='isolated-assembly-test')
        write_json(root/'benchmark.json', report('technical_benchmark'))
        produce_transition(root, gate='HUMAN-1', model=None, inputs=['evidence.json'], outputs=['output.json'],
            gate_reports=['benchmark.json'], evaluation={'decision': 'CONTINUE', 'branch': 'technical_feasibility'},
            run_directory=root/'human1', run_id='assembly-fixture')
        reports = []
        for model in policy['coverage']['models']:
            for gate in sorted(REQUIRED['HUMAN-2'] | {'C3.confounds'}):
                name = 'gate-evidence/'+model+'.'+gate+'.json'
                write_json(root/name, report(gate, model)); reports.append(name)
        write_json(root/'synthetic.json', report('profile.power')); reports.append('synthetic.json')
        write_json(root/'losses.json', {'gemma-2-9b-it': .2})
        (root/'prereg-text.md').write_text('Isolated synthetic preregistration fixture.\n')
        models = {}
        for model in policy['coverage']['models']:
            path = 'config/models/'+model+'.yaml'
            write_json(root/path, {'name': model})
            artifacts = {}
            for kind in ARTIFACTS:
                name = 'model-artifacts/'+model+'/'+kind+'.json'
                write_json(root/name, {'model': model, 'snapshot_sha256': snapshot['snapshot_sha256']})
                artifacts[kind] = name
            models[model] = {'model_config': path, 'artifacts': artifacts}
        return dict(schema_version=2, run_snapshot='run/run-config.json', models=models, gate_reports=reports,
                    inputs=['evidence.json'], validation_losses='losses.json', human1='decisions/HUMAN-1.json',
                    environment_lock='environment.json', prereg_text='prereg-text.md',
                    def_resolutions={f'DEF-{i}': 'existing recorded fixture resolution' for i in range(1,25)})

    def test_snapshot_publication_without_review_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = self.fixture(root)
            for path in [*config['gate_reports'], config['human1'], config['environment_lock']]:
                (root/path).unlink()
            result = prepare(root, config)
            self.assertEqual(len(result['models']), 3)
            self.assertEqual(result['eligibility']['decision'], 'UNRESOLVED')
            first = finalize(root)
            self.assertEqual(first, finalize(root))
            self.assertFalse((root/'decisions/HUMAN-2.json').exists())
            self.assertTrue((root/'prereg/frozen.json').is_file())

    def test_changed_data_cannot_finalize_an_existing_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            prepare(root, self.fixture(root))
            write_json(root/'evidence.json', {'changed': True})
            with self.assertRaisesRegex(Blocked, "Candidate input changed"):
                finalize(root)
            self.assertFalse((root/'prereg/frozen.json').exists())


    def test_measured_cli_preparation_binds_gate_outcomes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = self.fixture(root)
            result = prepare_cli(root, config)
            self.assertEqual(result["eligibility"]["primary"], "exploratory-qwen2.5-72b-instruct")
            self.assertEqual(result["eligibility"]["decision"], "CONTINUE")
            frozen = read_json(root/"prereg/frozen_candidate.json")
            self.assertIn(PRIMARY_FAILURE_AUTHORITY, frozen["files"])
            self.assertIn("decisions/USER-2026-12-27-roster-and-screening.yaml", frozen["files"])
            self.assertIn("decisions/USER-2026-12-27-primary-model-amendment.yaml", frozen["files"])
            self.assertEqual(set(frozen["transition"]["gate_reports"]), set(config["gate_reports"]))
            finalized = finalize(root)
            self.assertEqual(finalized["decision"], "CONTINUE")
            self.assertTrue((root/"decisions/HUMAN-2.json").is_file())

"""Job 2 launch configuration, B300 receipt binding and the Stage 1 stop handoff."""
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked, decision, execution_scope, no_go
from econ_interp.shared.io import digest, read_json, source_hash, write_json
from econ_interp.stage0.stimuli.generate import derived_seed
from econ_mechanistic.shared import job2_configs, study_job2
from econ_mechanistic.shared.study_job2_reports import publish
from econ_mechanistic.shared.target_acceptance import GAP_QUANTITIES, accept, parity_tiers, tolerances


ROOT = Path(__file__).resolve().parents[1]


def receipt(**changes):
    value = {'decision': 'PASS', 'informative': True, 'tolerances': tolerances(ROOT), 'fixture_prompts': True,
             'architecture': 'qwen2', 'source_sha256': source_hash(), 'git_commit': 'a'*40,
             'target': {'capability': [10, 3], 'dtype': 'bfloat16', 'attention': 'eager'}}
    value.update(changes)
    value.setdefault('gap_errors', dict.fromkeys(GAP_QUANTITIES, 0.))
    value.setdefault('gradient_relative', 0.)
    value.setdefault('gradient_max_abs', 0.)
    value['reporting_tiers'] = parity_tiers(ROOT, value)
    return value


class Job2Configs(unittest.TestCase):
    def test_status_uses_the_cohort_freeze_for_promoted_qwens(self):
        loader = spec_from_file_location('job2_status', ROOT/'scripts/job2_status.py')
        cli = module_from_spec(loader)
        loader.loader.exec_module(cli)
        primary, secondary, _ = job2_configs.roster(ROOT)[0]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in (cli.ROSTER, 'config/scientific-spec.yaml'):
                (root/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT/name, root/name)
            without_freeze = {row['model']: row for row in cli.status(root)}
            self.assertEqual(without_freeze[primary]['eligibility'], 'PENDING')
            write_json(root/'prereg/frozen.json', {'files': {'config/gates.yaml': 'stub'}, 'selections': {'eligibility': {
                'models': {primary: {'status': 'ELIGIBLE'}, secondary: {'status': 'INELIGIBLE'}}}}})
            with patch.object(cli, 'frozen', return_value=True):
                rows = {row['model']: row for row in cli.status(root)}
            self.assertEqual(rows[primary]['eligibility'], 'ELIGIBLE')
            self.assertEqual(rows[secondary]['job2'], 'EXCLUDED')
            self.assertEqual(rows['exploratory-qwen3-14b']['eligibility'], 'BEHAVIOR_ONLY')

    def test_committed_configs_match_the_generator(self):
        configs = job2_configs.generate(ROOT)
        for name, value in configs.items():
            self.assertEqual(parse_data((ROOT/name).read_bytes()), value, name)
        core, expansion = job2_configs.roster(ROOT)
        self.assertNotIn('llama-3.1-8b-instruct', core)
        policy = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
        self.assertEqual(core, policy['coverage']['models'])
        self.assertEqual(expansion, [])
        for model in core+expansion:
            study = configs[f'job2-config/{model}.yaml']
            operator = configs[f'job2-config/operator/{model}.yaml']
            architecture = parse_data((ROOT/study['model_config']).read_bytes())['architecture']
            self.assertEqual(study['target_receipt'], f'reports/validation/job2-target-{architecture}.json')
            self.assertEqual(operator['seed'], derived_seed(policy['seeds']['analysis_master'], model, 'job2', 'steps_4_to_6', 0))
            self.assertEqual(study['probe']['archive']['dtype'], 'bfloat16')
            self.assertEqual(study['expansion_freeze'], f'prereg/expansion/{model}.json' if model in expansion else None)
            self.assertEqual(set(study), {'purpose', 'model_config', 'model', 'device', 'target_receipt', 'pairs', 'clusters',
                                          'split_manifest', 'stimuli', 'swapped_stimuli', 'score_directories', 'seed',
                                          'expansion_freeze', 'probe'})
        for architecture in ('qwen2', 'qwen3', 'gemma2'):
            target = configs[f'job2-config/target-acceptance/{architecture}.yaml']
            self.assertEqual({k: target[k] for k in ('gap_atol', 'gradient_rtol')}, tolerances(ROOT))
            self.assertEqual(target['seed'], policy['seeds']['das'][0])

    def test_generator_never_overwrites_a_changed_config(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('config', 'decisions', 'job1-config'):
                shutil.copytree(ROOT/name, root/name)
            configs = job2_configs.generate(root)
            job2_configs.write(root, configs)
            self.assertEqual(job2_configs.write(root, configs), sorted(configs))
            name = 'job2-config/operator/exploratory-qwen2.5-72b-instruct.yaml'
            changed = {**configs, name: {**configs[name], 'seed': 1}}
            with self.assertRaisesRegex(Blocked, 'already exists'):
                job2_configs.write(root, changed)
            with self.assertRaisesRegex(Blocked, 'does not allow'):
                job2_configs.resolve(root, 'llama-3.1-8b-instruct', configs[name])

    def test_accept_binds_recorded_tolerances_before_hardware(self):
        config = parse_data((ROOT/'job2-config/target-acceptance/qwen2.yaml').read_bytes())
        with self.assertRaisesRegex(Blocked, 'requires a B300'):
            accept(ROOT, {**config, 'device': 'cpu'})
        for key in ('gap_atol', 'gradient_rtol'):
            with self.assertRaisesRegex(Blocked, 'differ'):
                accept(ROOT, {**config, key: config[key]*2})
        with self.assertRaises(ValueError):
            accept(ROOT, {**{k: v for k, v in config.items() if k != 'gradient_rtol'}, 'gradient_atol': .01})

    def test_admission_rejects_stale_or_differently_tolerated_receipts(self):
        spec = SimpleNamespace(architecture='qwen2')
        with patch.object(study_job2, 'git_revision', return_value='a'*40):
            self.assertEqual(study_job2.check_receipt(ROOT, receipt(), spec)['decision'], 'PASS')
            for change in ({'tolerances': {'gap_atol': .1, 'gradient_rtol': .01}}, {'informative': False},
                           {'decision': 'FAIL'}, {'architecture': 'gemma2'}, {'source_sha256': '0'*64},
                           {'git_commit': 'b'*40}, {'target': {'capability': [9, 0], 'dtype': 'bfloat16', 'attention': 'eager'}}):
                with self.subTest(change=change), self.assertRaises(Blocked):
                    study_job2.check_receipt(ROOT, receipt(**change), spec)
        with patch.object(study_job2, 'git_revision', return_value=None), self.assertRaises(Blocked):
            study_job2.check_receipt(ROOT, receipt(git_commit=None), spec)

    def test_admission_rejects_a_tier_two_only_result(self):
        near = receipt(gap_errors={**dict.fromkeys(GAP_QUANTITIES, 0.), 'knockout': .015})
        self.assertEqual(near['reporting_tiers']['quantities']['knockout']['passes'], [False, True, True])
        with patch.object(study_job2, 'git_revision', return_value='a'*40), self.assertRaisesRegex(Blocked, 'tier 1'):
            study_job2.check_receipt(ROOT, near, SimpleNamespace(architecture='qwen2'))

class Job1ToJob2Chain(unittest.TestCase):
    """Every Step 6 recipe and Job 2 study input is a tracked file, a registered collection or an earlier Job 1 output."""

    def recipes(self, model, expansion):
        folder = ROOT/'job1-config'/('expansion' if expansion else '')/model
        return {path.stem: parse_data(path.read_bytes()) for path in folder.glob('*.yaml')}

    def available(self, recipes, model):
        written = {r['output'] for r in recipes.values() if isinstance(r.get('output'), str)}
        collected = {'artifacts/stimuli', 'artifacts/stimuli-label-swap', f'artifacts/job1-train-validation/{model}/independent',
                     f'artifacts/label-swap/{model}/train-validation-independent'}
        return written, collected

    def reachable(self, value, written, collected):
        parents = {value, *map(str, Path(value).parents)}
        return (ROOT/value).is_file() or bool(parents & (written | collected))

    def test_probe_recipe_and_study_config_read_only_earlier_outputs(self):
        from econ_interp.stage0.stimuli import probe_selections
        core, expansion = job2_configs.roster(ROOT)
        for model in core+expansion:
            with self.subTest(model=model):
                recipes = self.recipes(model, model in expansion)
                probe = recipes.pop('probe')
                written, collected = self.available(recipes, model)
                self.assertEqual(set(probe), probe_selections.PROBE_KEYS)
                prepared = probe_selections.inputs_config(probe)
                for key, value in prepared.items():
                    if key == 'output':
                        continue
                    for item in value if isinstance(value, list) else [value]:
                        own = item.startswith(probe['selections_output']+'/')
                        self.assertTrue(own or self.reachable(item, written, collected), (key, item))
                # The selections read the fits, the pair inputs and the analysis clusters this model's Job 1 wrote.
                self.assertEqual(probe['pilot_fit'], recipes['pilot-fit']['output'])
                self.assertEqual(probe['train_fit'], recipes['train-fit']['output'])
                self.assertEqual(probe['pair_inputs'], recipes['pair-inputs']['output'])
                self.assertEqual(probe['analysis_clusters'], recipes['analysis-clusters']['output'])
                self.assertEqual(probe['split_manifest'], recipes['split']['output'])
                self.assertEqual(probe['collections'], sorted(collected - {'artifacts/stimuli', 'artifacts/stimuli-label-swap'}))
                self.assertEqual(probe['model_config'], recipes['pair-inputs']['model_config'])
                self.assertNotIn(probe['output'], written)
                self.assertNotIn(probe['selections_output'], written | {probe['output']})

                study = parse_data((ROOT/f'job2-config/{model}.yaml').read_bytes())
                self.assertEqual(study['probe']['design'], probe['output']+'/probe-design.json')
                self.assertEqual(study['pairs'], recipes['pairs']['output']+'/pairs.parquet')
                self.assertEqual(study['clusters'], recipes['pairs']['output']+'/clusters.json')
                self.assertEqual(study['split_manifest'], probe['split_manifest'])
                self.assertEqual(sorted(study['score_directories']), probe['collections'])
                for key in ('model_config', 'stimuli', 'swapped_stimuli', 'split_manifest'):
                    self.assertTrue(self.reachable(study[key], written, collected), (key, study[key]))


class Stage1StopHandoff(unittest.TestCase):
    def test_unresolved_localization_writes_a_model_stop_that_scopes_cleanly(self):
        model, other = 'qwen2.5-1.5b-instruct', 'qwen2.5-7b-instruct'
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root/'config').mkdir()
            shutil.copy(ROOT/'config/gates.yaml', root/'config/gates.yaml')
            gates = parse_data((root/'config/gates.yaml').read_bytes())
            output = root/f'artifacts/job2/{model}/main'
            value = {'step': 4, 'model': model, 'identity_sha256': 'x'*64,
                     'result': {'decision': 'UNRESOLVED', 'branch_taken': 'localization_unresolved', 'candidates': []}}
            write_json(output/'step04.json', value)
            config = {'expansion_freeze': None, 'target_receipt': 'reports/validation/job2-target-qwen2.json'}
            result = publish(root, output, config, value, gates)
            self.assertEqual(result['decision'], 'UNRESOLVED')
            stop = yaml.safe_load((root/f'decisions/NOGO-C2.localization.{model}.yaml').read_text())
            self.assertEqual((stop['gate_id'], stop['model'], stop['decision']), ('C2.localization', model, 'STOP'))
            # Republishing the same evidence is idempotent; changed evidence is refused.
            self.assertEqual(publish(root, output, config, value, gates), result)
            with self.assertRaisesRegex(Blocked, 'differs'):
                publish(root, output, config, {**value, 'identity_sha256': 'y'*64}, gates)
            # The next guarded command for another model proceeds; this model's Stage 1 stops.
            with execution_scope('job2.step04', other):
                no_go(root)
            with execution_scope('job2.step05', model), self.assertRaisesRegex(Blocked, 'Unresolved stop'):
                no_go(root)
            with self.assertRaisesRegex(Blocked, 'Missing signed'):
                decision(root, 'HUMAN-2')
            # Step 5 for the stopped model cannot use a different Step 4 result.
            write_json(output/'step04.json', {**value, 'identity_sha256': 'z'*64})
            routed = {'step': 5, 'model': model, 'identity_sha256': 'x'*64, 'localization_sha256': 'unused',
                      'result': {'decision': 'UNRESOLVED', 'sites': [], 'knockouts': []}}
            with self.assertRaisesRegex(Blocked, 'bound Step 4'):
                publish(root, output, config, routed, gates)


if __name__ == '__main__':
    unittest.main()

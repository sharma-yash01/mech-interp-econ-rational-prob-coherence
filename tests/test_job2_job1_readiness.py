from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.stage0.behavior.recovery import check, quadrature_spec
from econ_interp.stage0.benchmark import certify, prepare_pairs, timing_summary
from econ_interp.stage0.stimuli.probe_inputs import number_features
from econ_interp.shared.lotteries import Lottery


ROOT = Path(__file__).resolve().parents[1]


class Job1Readiness(unittest.TestCase):
    def test_benchmark_pairs_only_use_pilot_and_repeat_deterministically(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            prompts = [{'id': str(i), 'problem_id': str(i), 'split': split, 'formal': {'kind': 'choice'},
                        'labels': ['A', 'B'], 'template': 'canonical', 'frame': 'canonical', 'order': 'forward'}
                       for i, split in enumerate(['pilot']*5+['test', 'validation'])]
            write_json(root/'prompts.json', prompts)
            cfg = {'prompts': 'prompts.json', 'seed': 1, 'output': 'artifacts/benchmark/pairs.json'}
            gates = {'stimuli': {'das_train_pairs': 10}}
            result = prepare_pairs(root, cfg, gates)
            self.assertEqual(result, prepare_pairs(root, cfg, gates))
            pairs = read_json(root/cfg['output'])
            self.assertEqual(len(pairs), 10)
            self.assertTrue(all(p[r]['split'] == 'pilot' for p in pairs for r in ('recipient', 'donor')))

    def test_human1_checks_the_selected_models_and_rejects_a_short_timing_sample(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for folder in ("config", "job1-config"):
                shutil.copytree(ROOT/folder, root/folder)
            cfg = parse_data((root/"job1-config/shared/benchmark-certify.yaml").read_bytes())
            pairs = [{"recipient": {"split": "pilot"}, "donor": {"split": "pilot"}}]*32
            for model, evidence in cfg["runs"].items():
                settings = parse_data((root/evidence["config"]).read_bytes())
                spec = parse_data((root/settings["model_config"]).read_bytes())
                write_json(root/settings["pairs"], pairs)
                write_json(root/evidence["measurement"], {
                    "status": "TIMED", "apparatus": {"dtype": "bfloat16", "attention": "eager", "cuda": "13.0"},
                    "model": model, "revision": spec["revision"], "config_sha256": digest(settings),
                    "pairs_sha256": digest(pairs), "source_sha256": "fixture", "git_commit": "fixture",
                    "steps": 10, "gpu": "fixture", "peak_memory_bytes": 8, "capacity_bytes": 16,
                    "seconds_per_fit": 21.0})
            gates = {"stimuli": {"das_train_pairs": 32}}
            opts = dict(run_directory=root/"fixture", run_id="synthetic-timing")
            with patch("econ_interp.stage0.benchmark.source_hash", return_value="fixture"), \
                    patch("econ_interp.stage0.benchmark.git_revision", return_value="fixture"), \
                    patch("econ_mechanistic.shared.policy.produce_transition", return_value={"decision": "CONTINUE"}) as transition:
                certify(root, cfg, gates, **opts)
                self.assertTrue(transition.called)
                primary = root/cfg["runs"]["exploratory-qwen2.5-72b-instruct"]["measurement"]
                measured = read_json(primary)
                measured.update(status="TIMING_SAMPLE", steps=2, **timing_summary(4., 2, 10, estimate=True))
                write_json(primary, measured)
                with self.assertRaisesRegex(Blocked, "stale DEF-18"):
                    certify(root, cfg, gates, **opts)
                self.assertEqual(transition.call_count, 1)

    def test_quad_recovery_invokes_both_orders_and_requires_acceptance_tolerances(self):
        policy = parse_data((ROOT/'config/scientific-spec.yaml').read_bytes())
        gates = parse_data((ROOT/'config/gates.yaml').read_bytes())
        spec = next(s for s in read_json(ROOT/policy['fit_specs']) if s['family'] == 'crra' and s['noise']['kind'] == 'random_parameter')
        self.assertEqual(len(quadrature_spec(spec, 64)['noise']['standard_nodes']), 64)
        rows = [{'id': str(i), 'family': 'gain', 'split': 'pilot', 'a': Lottery.two('1/3', 25+i, 0).as_dict(),
                 'b': Lottery.sure(10).as_dict(), 'a_first_sign': (-1)**i, 'a_label_sign': (-1)**i}
                for i in range(4)]
        orders = []

        def recover(rows, declared, gates, **kw):
            orders.append(len(declared['noise']['standard_nodes']))
            params = {**declared['fixed'], **{key: (lo+hi)/2 for key, (lo, hi) in declared['bounds'].items()}}
            return {'params': params, 'attempts': [], 'boundary_parameters': []}

        with patch('econ_interp.stage0.behavior.recovery.fit', side_effect=recover):
            report = check(rows, [spec], gates, primary_nodes=32, verification_nodes=64, tolerances={})
        self.assertEqual(orders, [32, 64])
        self.assertEqual({value['status'] for value in report[spec['id']]['comparisons'].values()}, {'UNRESOLVED'})
        with self.assertRaisesRegex(Blocked, 'pilot'):
            check([{**rows[0], 'split': 'test'}], [spec], gates, primary_nodes=32, verification_nodes=64, tolerances={})

    def test_probe_baseline_has_same_width_for_sure_and_risky_options(self):
        self.assertEqual(len(number_features(Lottery.sure(25))), len(number_features(Lottery.two('1/2', 50, 0))))

    def test_recovery_tolerances_accept_reference_control_and_flag_quadrature_difference(self):
        policy = parse_data((ROOT/"config/scientific-spec.yaml").read_bytes())
        gates = parse_data((ROOT/"config/gates.yaml").read_bytes())
        spec = next(s for s in read_json(ROOT/policy["fit_specs"]) if s["id"] == "crra-random_parameter")
        seed = policy["behavior"]["recovery_fixture_basis"]["seed"]
        rng = np.random.default_rng(seed)
        rows = []
        for i in range(80):
            options = []
            for side in ("a", "b"):
                high = int(rng.integers(6, 100))
                low = int(rng.integers(0, high))
                probability = int(rng.integers(1, 20))/20
                option = Lottery.sure(high) if i % 5 == 0 and side == "b" else Lottery.two(probability, high, low)
                options.append(option.as_dict())
            for order in (-1, 1):
                for label in (-1, 1):
                    rows.append(dict(id=f"{i}-{order}-{label}", split="pilot", family="gain", a=options[0],
                                     b=options[1], a_first_sign=order, a_label_sign=label))
        block = check(rows, [spec], gates, primary_nodes=32, verification_nodes=64,
                      tolerances=policy["behavior"]["recovery_numerical_tolerances"])[spec["id"]]["comparisons"]
        self.assertEqual(block["verification"]["status"], "PASS")
        self.assertEqual(block["configured"]["status"], "FAIL")
        self.assertGreater(block["configured"]["quadrature_probability_max_abs"],
                           policy["behavior"]["recovery_numerical_tolerances"]["quadrature_probability_abs"])

    def test_expansion_recipe_paths_match_the_approved_roster(self):
        roster = parse_data((ROOT/'decisions/USER-2026-12-24-model-roster.yaml').read_bytes())['instructions']
        base = ROOT/'job1-config/expansion'
        self.assertEqual({path.name for path in base.iterdir()}, {'exploratory-'+n for n in roster['expansion_causal_if_gates_pass']})
        for folder in base.iterdir():
            recipes = {p.stem: parse_data(p.read_bytes()) for p in folder.glob('*.yaml')}
            self.assertEqual(recipes['pilot-fit']['scores'], recipes['pilot-valid-mass']['scores'])
            self.assertEqual(recipes['pilot-fit']['swapped_scores'], recipes['pilot-label-swap-valid-mass']['scores'])
            self.assertEqual(recipes['freeze']['output'], f'prereg/expansion/{folder.name}.json')

    def test_core_added_recipes_match_the_generator_and_the_core_set(self):
        from econ_interp.stage0.expansion_configs import BASE, CORE_ADDED, prepare_core_added
        written = prepare_core_added(ROOT)
        core = {p.name for p in (ROOT/'job1-config'/BASE).glob('*.yaml')}
        core.update(('close-call-repair.yaml', 'close-call-clusters.yaml', 're-emit-roster-gates.yaml'))
        for name in CORE_ADDED:
            model = 'exploratory-'+name
            folder = ROOT/'job1-config'/model
            self.assertEqual({p.name for p in folder.glob('*.yaml')}, core)
            self.assertEqual(set(written[model]), core)
            for path in folder.glob('*.yaml'):
                self.assertNotIn(BASE, path.read_text())

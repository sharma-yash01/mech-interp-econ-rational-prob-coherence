"""Fixture-only resize, fencing and timing checks."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from econ_interp.shared.config import load
from econ_interp.shared.fleet import Ledger, plan
from econ_interp.shared.io import digest, write_json
from econ_interp.shared.sweep import Sweep
from econ_interp.stage0.stimuli.subset import select_units

ROOT = Path(__file__).resolve().parents[1]


class ElasticFleet(unittest.TestCase):
    def test_eight_three_six_preserves_plan_shards_launch_and_commits(self):
        from econ_interp.shared.checkpoint_contract import launch_identity
        from econ_interp.shared.fleet_cli import initialize

        roster = load(ROOT/"config/experiment/full-sweep.yaml", Sweep)
        rows = [{"id": str(i), "problem_id": str(i), "matched_set_id": str(i), "split": "pilot",
                 "body": "fixture", "labels": ["A", "B"], "candidates": []} for i in range(33)]
        _, selection = select_units(rows)

        def inputs(root, run):
            return None, rows, {"run": run.model_dump(), "selection": selection}

        with tempfile.TemporaryDirectory() as d, patch("econ_interp.shared.sweep.inspect", return_value={"gaps": []}), \
             patch("econ_interp.shared.collection.inputs", side_effect=inputs):
            root = Path(d)
            for index, capacity in enumerate((8, 3, 6)):
                value = plan(ROOT, roster, "pilot-inference", capacity)
                write_json(root/"candidate.json", value)
                args = SimpleNamespace(action="collect", phase="pilot-inference", parallel=True,
                                       gpus=capacity, fleet_plan="candidate.json")
                contract = launch_identity(root, args, roster, args.phase)
                ledger = initialize(root, value)
                identity = (value["plan_sha256"], digest(value["tasks"]), contract, ledger.path)
                if index == 0:
                    saved = identity
                    collected = ledger.claim("first", kinds=["collect"])
                    output = {"result_sha256": digest(["known-fixture-output", collected["id"]])}
                    ledger.finish(collected["id"], "first", collected["attempt"], output)
                self.assertEqual(identity, saved)
                self.assertEqual(ledger.result(collected["id"]), output)
                self.assertEqual(value["gpus"], capacity)

    def test_device_refresh_drains_and_never_restarts_busy_device(self):
        from econ_interp.shared.fleet_cli import refresh_slots

        class Worker:
            done = False
            def poll(self):
                return 0 if self.done else None

        slots = {}
        drained = []
        for count in (8, 3, 6):
            devices = [str(i) for i in range(count)]
            refresh_slots(slots, devices, lambda device: Worker(), lambda device, process: drained.append(device))
        self.assertEqual(set(drained), {"3", "4", "5", "6", "7"})
        first = slots["3"][0]
        first.done = True
        refresh_slots(slots, [str(i) for i in range(6)], lambda device: Worker(), lambda device, process: None)
        self.assertIsNot(slots["3"][0], first)
        self.assertEqual(len(slots), 8)

    def test_fixture_benchmark_executes_bf16_and_pyvene(self):
        from econ_interp.stage0.benchmark import fixture_smoke

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            result = fixture_smoke(root, {"device": "cpu", "target": "local", "dependency_lock": None,
                                          "output": "reports/fixtures/benchmark.json"})
            self.assertTrue(result["fixture"])
            self.assertFalse(result["scientific_gate_evidence"])
            self.assertGreater(result["forwards_per_second"], 0)
            self.assertTrue(result["intervention_changed_logits"])

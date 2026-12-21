# Wiring: Exercises econ_interp.shared.lotteries, econ_interp.stage0.stimuli.pairs, econ_interp.stage0.stimuli.splits via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from pathlib import Path
import tempfile
import unittest
import yaml
from econ_interp.shared.lotteries import Lottery as L
from econ_interp.stage0.stimuli.pairs import cell_relation, uncertainty_filter
from econ_interp.stage0.stimuli.splits import make_manifest
from econ_interp.stage0.freeze import safe_path, finalize
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import write_json
from econ_interp.stage0.benchmark import budget


class PairAndFreezeContracts(unittest.TestCase):
    def test_worked_cells(self):
        recipient = L.two("1/2", 100, 0).as_dict()
        donors = [L.two("4/5", 100, 0), L.two("1/4", 64, 16), L.two("1/2", 64, 36), L.two("1/5", 250, 0)]
        for cell, donor in enumerate(donors, 1):
            self.assertTrue(cell_relation(recipient, donor.as_dict(), cell, "crra", {"alpha": .5}, iso_tolerance=1e-10))
        self.assertFalse(cell_relation(recipient, donors[0].as_dict(), 2, "crra", {"alpha": .5}, iso_tolerance=1e-10))

    def test_seeded_splits_balance_B_type(self):
        problems = [{"id": f"fixture-{i}", "family": "gain", "split": "unassigned", "relations": {"b_type": "sure" if i % 2 else "risky"}} for i in range(12)]
        fixture_gates = {"stimuli": {"splits": {"train": 8, "validation": 2, "test": 2}}}
        first = make_manifest(problems, fixture_gates, 13)
        self.assertEqual(first, make_manifest(problems, fixture_gates, 13))
        for split in ("train", "validation", "test"):
            selected = [p for p in problems if first["assignments"][p["id"]] == split]
            self.assertEqual(sum(p["relations"]["b_type"] == "sure" for p in selected), len(selected)//2)

    def test_missing_cancellation_setting_cannot_pass(self):
        with self.assertRaises(ValueError): uncertainty_filter([], {}, [], {}, pair_tail_limit=None)

    def test_freeze_refuses_outside_paths_and_unsigned_decisions(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(Blocked): safe_path(root, "../outside")
            write_json(root/"prereg/frozen_candidate.json", {"files": {}})
            write_json(root/"decisions/HUMAN-2.yaml", {"gate_id": "HUMAN-2", "decision": "APPROVE"})
            with self.assertRaises(Blocked): finalize(root)
            self.assertFalse((root/"prereg/frozen.json").exists())

    def test_no_H100_to_A100_conversion(self):
        gates = yaml.safe_load((Path(__file__).parents[1]/"config/gates.yaml").read_text())
        result = budget({"a100_hours_per_fit": None}, {"a100_hours_per_fit": None}, gates, overhead_a100_hours=21, include_def9=False)
        self.assertEqual(result["decision"], "UNRESOLVED")
        result = budget({"a100_hours_per_fit": .5}, {"a100_hours_per_fit": .5}, gates, overhead_a100_hours=21, include_def9=False)
        self.assertEqual(result["primary_fits"]+result["replication_fits"], 74)
        self.assertEqual(result["a100_hours"], 58)

    def test_current_projection_is_native_timing_without_financial_gate(self):
        from econ_interp.stage0.benchmark import technical_projection
        measurement={'m':{'seconds_per_unit':3600,'model_revision':'revision',
                         'operation':'das','apparatus':'H100','peak_memory_bytes':100}}
        tasks=[{'measurement_id':'m','model_revision':'revision','operation':'das','units':1000}]
        report=technical_projection(measurement,tasks)
        self.assertEqual(report['serial_seconds'],3600000)
        self.assertEqual(report['status'],'TIMING_RECORDED')
        self.assertFalse(report['scope_reduced'])
        self.assertNotIn('decision',report)
        with self.assertRaises(Blocked):
            technical_projection(measurement,[{**tasks[0],'model_revision':'another'}])

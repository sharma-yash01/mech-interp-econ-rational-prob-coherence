import shutil
import tempfile
import unittest
from pathlib import Path

from econ_interp.shared.collection import inputs
from econ_interp.shared.guards import Blocked
from test_response_protocol import fixture


class CollectionPhaseScope(unittest.TestCase):
    def test_recorded_stop_does_not_gate_inputs_but_split_boundaries_remain(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pilot, _, _ = fixture(root)
            original = Path(__file__).resolve().parent / "fixtures/profile-power-stop.json"
            stop = root / "decisions/NOGO-profile.power.yaml"
            shutil.copyfile(original, stop)
            _, records, _ = inputs(root, pilot)
            self.assertTrue(records)
            self.assertEqual({row["split"] for row in records}, {"pilot"})
            with self.assertRaisesRegex(ValueError, "empty|[Ss]ubset|[Ss]elect"):
                inputs(root, pilot.model_copy(update={"phase": "profile-inference"}))
            self.assertEqual(stop.read_bytes(), original.read_bytes())

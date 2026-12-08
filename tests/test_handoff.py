# Wiring: Exercises econ_interp.shared.handoff, econ_interp.shared.io via scripts/validate_local.py and unittest discovery;
# checks this part of the experiment before target acceptance.
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from econ_interp.shared.handoff import Artifact, HandoffManifest, verify_handoff, write_handoff
from econ_interp.shared.io import file_hash


def manifest(root):
    artifacts = []
    for role in ("resolved_config", "provenance", "model", "design", "splits", "transcripts", "scores", "positions"):
        path = root/(role+".json")
        path.write_text("{}\n")
        artifacts.append({"role": role, "path": path.name, "sha256": file_hash(path), "size_bytes": path.stat().st_size})
    return dict(schema_version=1, kind="y1.collection_handoff", run_identity="a"*64,
                model_revision="b"*40, tokenizer_revision="c"*40,
                condition="independent", analysis="primary", phase="pilot-inference",
                expected_units=["p1"], completed_units=["p1"], unit_splits={"p1": "pilot"},
                status="complete", requested_components=[], captured_components=[],
                requested_trajectories=[], captured_trajectories=[], sites=[],
                behavioral_fits="pending", early_archives_sequestered=True, artifacts=artifacts)


class HandoffIntegrity(unittest.TestCase):
    def test_integrity_is_not_analysis_authorization_or_payload_acceptance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = manifest(root)
            report = write_handoff(root, value)
            self.assertFalse(report["analysis_authorized"])
            self.assertEqual(report["status"], "INTEGRITY_VERIFIED")
            self.assertEqual(report, write_handoff(root, value))
            (root/"scores.json").write_text("modified")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                verify_handoff(root, value)

    def test_missing_partial_test_and_secondary_are_not_primary_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            value = manifest(Path(directory))
            for changes in ({"completed_units": []}, {"condition": "joint"},
                            {"unit_splits": {"p1": "test"}}, {"unit_splits": {"p1": "train"}},
                            {"artifacts": value["artifacts"][:-1]},
                            {"captured_components": ["residual"]}):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    HandoffManifest.model_validate({**value, **changes})
            partial = {**value, "completed_units": [], "status": "partial"}
            self.assertEqual(verify_handoff(directory, partial)["collection_status"], "partial")

    def test_path_traversal_and_symlink_escape_are_rejected(self):
        for path in ("../outside", "/outside", "x/../outside", "x\\outside", "./x", "", "C:/x"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                Artifact(path=path, role="scores", sha256="a"*64, size_bytes=0)
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            root = Path(directory)
            value = manifest(root)
            target = Path(outside)/"scores.json"
            target.write_text("{}\n")
            (root/"scores.json").unlink()
            (root/"scores.json").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "escaping artifact"):
                verify_handoff(root, value)

    def test_completed_handoff_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            value = manifest(root)
            write_handoff(root, value)
            changed = deepcopy(value)
            changed["run_identity"] = "d"*64
            with self.assertRaisesRegex(ValueError, "replace"):
                write_handoff(root, changed)

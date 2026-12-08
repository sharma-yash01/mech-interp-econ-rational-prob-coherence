# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.io, econ_interp.cli via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Configuration equivalence, immutable identity and fail-closed dispatch."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from econ_interp.shared.config import add_collection_arguments, resolve_run, run_from_arguments
from econ_interp.shared.io import RecordStore


def settings():
    return {"schema_version": 1, "phase": "pilot-inference",
            "model_config_path": "config/models/fixture.yaml", "stimuli_path": "inputs",
            "output_path": "outputs", "batch_size": 2, "candidate_batch_size": 4,
            "device": "cuda:0", "capture": "off", "split_manifest": None}


class RunConfiguration(unittest.TestCase):
    def test_python_file_cli_equivalence_and_roundtrip(self):
        expected, provenance = resolve_run(defaults=settings())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"config.yaml"
            path.write_text(yaml.safe_dump(settings()))
            from_file, p = resolve_run(path, defaults={})
            from_cli, q = resolve_run(overrides=settings(), defaults={})
            self.assertEqual(expected, from_file)
            self.assertEqual(expected, from_cli)
            self.assertEqual(provenance["resolved_sha256"], p["resolved_sha256"])
            self.assertEqual(p["resolved_sha256"], q["resolved_sha256"])
            path.write_text(yaml.safe_dump(expected.model_dump(mode="json")))
            self.assertEqual(resolve_run(path, defaults={})[0], expected)

    def test_unspecified_flags_do_not_erase_file_or_nested_values(self):
        parser = argparse.ArgumentParser()
        add_collection_arguments(parser)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"config.yaml"
            document = {**settings(), "capture": "residual", "batch_size": 1, "candidate_batch_size": 1,
                        "recording": {"components": ["residual"], "shard_bytes": 4096}}
            path.write_text(yaml.safe_dump(document))
            args = parser.parse_args(["--config", str(path), "--batch-size", "1",
                                      "--set", "recording.storage_dtype=float32"])
            run, _ = run_from_arguments(args)
            self.assertEqual(run.batch_size, 1)
            self.assertEqual(run.candidate_batch_size, 1)
            self.assertEqual(run.recording.components, ["residual"])
            self.assertEqual(run.recording.storage_dtype, "float32")
            self.assertEqual(run.recording.shard_bytes, 4096)

    def test_invalid_overrides_never_coerce_or_introduce_gates(self):
        for overrides in ({"batch_size": True}, {"batch_size": 1.5},
                          {"resume": "false"}, {"gates": {}}, {"device": "auto"},
                          {"context_mode": "joint"}, {"capture": "residual"},
                          {"phase": "test-inference"}):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                resolve_run(overrides=overrides, defaults=settings())
        for dotted in (["missing=1"], ["recording.unknown=true"],
                       ["batch_size=1", "batch_size=2"],
                       ["recording={}", "recording.shard_bytes=10"]):
            with self.subTest(dotted=dotted), self.assertRaises(ValueError):
                resolve_run(dotted=dotted, defaults=settings())

    def test_equivalent_config_resumes_but_changed_recording_does_not(self):
        run, _ = resolve_run(defaults=settings())
        equivalent, _ = resolve_run(overrides=settings())
        with tempfile.TemporaryDirectory() as directory:
            RecordStore(directory, run.model_dump(exclude={"resume"})).put("a", {"value": 1})
            self.assertEqual(RecordStore(directory, equivalent.model_dump(exclude={"resume"})).get("a"), {"value": 1})
            changed, _ = resolve_run(defaults=settings(), overrides={"recording": {"storage_dtype": "float32"}})
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                RecordStore(directory, changed.model_dump(exclude={"resume"}))

    def test_print_config_needs_no_study_inputs_or_model_loading(self):
        from econ_interp.cli import main
        with tempfile.TemporaryDirectory() as directory:
            output = StringIO()
            with patch("econ_interp.shared.config.COLLECTION_DEFAULTS", settings()), \
                    patch("sys.argv", ["step02_behavior.py", "--root", directory, "--print-config"]), \
                    patch("econ_interp.shared.collection.execute") as execute, redirect_stdout(output):
                self.assertEqual(main("collect"), 0)
                execute.assert_not_called()
            self.assertEqual(yaml.safe_load(output.getvalue())["batch_size"], 2)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_unsupported_collection_cannot_dispatch(self):
        from econ_interp.shared.collection import execute
        from econ_interp.shared.guards import Blocked
        for overrides in ({"precision": "float32"},
                          {"context_mode": "joint", "sequence_manifest": "sequences.json"},
                          {"capture": "components", "batch_size": 1, "candidate_batch_size": 1,
                           "recording": {"components": ["attention"], "shard_bytes": 4096}}):
            run, _ = resolve_run(defaults=settings(), overrides=overrides)
            with self.subTest(overrides=overrides), patch("econ_interp.shared.collection.inputs") as inputs:
                with self.assertRaises(Blocked):
                    execute(".", run)
                inputs.assert_not_called()

    def test_dry_run_reports_blockers_without_writing(self):
        from econ_interp.shared.collection import execute
        run, _ = resolve_run(defaults=settings(), overrides={"device": "mps"})
        with tempfile.TemporaryDirectory() as directory:
            with patch("econ_interp.shared.collection.load_model") as loader, patch("econ_interp.shared.collection.load_tokenizer") as tokenizer:
                result = execute(directory, run, dry_run=True)
                loader.assert_not_called()
                tokenizer.assert_not_called()
            self.assertEqual(result["status"], "DRY_RUN")
            self.assertGreaterEqual(len(result["blockers"]), 2)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_no_resume_refuses_before_loading_inputs(self):
        from econ_interp.shared.collection import execute
        from econ_interp.shared.guards import Blocked
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/"outputs").mkdir()
            (root/"outputs/existing.json").write_text("{}")
            run, _ = resolve_run(defaults=settings(), overrides={"resume": False})
            with patch("econ_interp.shared.collection.inputs") as inputs:
                with self.assertRaisesRegex(Blocked, "empty output"):
                    execute(root, run)
                inputs.assert_not_called()

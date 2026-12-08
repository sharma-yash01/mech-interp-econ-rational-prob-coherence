# Wiring: Exercises econ_interp.shared.guards, econ_interp.cli, econ_interp.stage0.runner via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Execution switches must stop work without substituting for input evidence."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from econ_interp.shared import config
from econ_interp.shared.guards import Blocked


class ExecutionConfig(unittest.TestCase):
    def test_unknown_disabled_and_nonboolean_switches_fail(self):
        with patch.dict(config.ENABLED_STEPS, {"setup": False}):
            with self.assertRaisesRegex(Blocked, "disabled"):
                config.require_step("setup")
        with patch.dict(config.ENABLED_STEPS, {"setup": "true"}):
            with self.assertRaisesRegex(Blocked, "Python bool"):
                config.require_step("setup")
        with self.assertRaisesRegex(Blocked, "Unknown"):
            config.require_step("not-a-step")

    def test_disabled_setup_does_not_dispatch(self):
        from econ_interp.cli import main
        with patch.dict(config.ENABLED_STEPS, {"setup": False}), \
                patch("sys.argv", ["step00_setup.py"]), \
                patch("econ_interp.cli.setup") as setup, redirect_stderr(StringIO()):
            self.assertEqual(main("setup"), 2)
            setup.assert_not_called()

    def test_disabled_action_stops_even_dry_run_before_reading_inputs(self):
        from econ_interp.stage0.runner import main
        with tempfile.TemporaryDirectory() as directory:
            argv = ["step02_behavior.py", "--root", directory, "--action", "pilot-fit",
                    "--config", str(Path(directory)/"missing.yaml"), "--dry-run"]
            with patch.dict(config.ENABLED_STEPS, {"behavior.pilot-fit": False}), \
                    patch("sys.argv", argv), patch("econ_interp.stage0.runner.verify_sources") as sources, \
                    redirect_stderr(StringIO()), redirect_stdout(StringIO()):
                self.assertEqual(main("behavior"), 2)
                sources.assert_not_called()
            report = (Path(directory)/"reports/behavior-pilot-fit-blocked.json").read_text()
            self.assertIn("disabled", report)

    def test_disabled_collection_does_not_read_inputs(self):
        from econ_interp.shared.collection import execute
        with patch.dict(config.ENABLED_STEPS, {"collect.pilot-inference": False}), \
                patch("econ_interp.shared.collection.inputs") as inputs:
            with self.assertRaisesRegex(Blocked, "disabled"):
                execute(".", SimpleNamespace(phase="pilot-inference"), dry_run=True)
            inputs.assert_not_called()

    def test_model_selection_is_still_required(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(config, "ADDITIONAL_MODEL_CONFIGS", ()):
            with self.assertRaisesRegex(Blocked, "ADDITIONAL_MODEL_CONFIGS"):
                config.stage0_requirements(directory)

    def test_study_owned_scorer_replaces_obsolete_vendor_requirement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/"config/models/extra.yaml"
            path.parent.mkdir(parents=True)
            path.write_text("fixture: true\n")
            model = SimpleNamespace(hf_id="fixture/instruct", chat_template="instruct",
                                    model_dump=lambda: {"hf_id": "fixture/instruct"})
            with patch.object(config, "ADDITIONAL_MODEL_CONFIGS", ("config/models/extra.yaml",)), \
                    patch.object(config, "load", return_value=model):
                owned = config.stage0_requirements(root)
                self.assertEqual(owned["scorer"]["implementation"], "study_owned")
                self.assertFalse(owned["scorer"]["template_runtime_dependency"])
                with patch("econ_interp.stage0.profile.vendor.verify", return_value={"sha256": "fixture"}) as verify:
                    result = config.stage0_requirements(root)
                    verify.assert_called_once_with(root.resolve())
                self.assertEqual(result["scorer"]["sha256"], "fixture")
                self.assertFalse((root/"decisions/HUMAN-0.yaml").exists())

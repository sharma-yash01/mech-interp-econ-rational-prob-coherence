"""Relocation must preserve CLI roots and complete source provenance."""
from contextlib import redirect_stdout, chdir
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from econ_interp.shared import io
from econ_interp import stage0
from econ_interp.shared import io as shared_io


ROOT = Path(__file__).resolve().parents[1]


class PackageLayout(unittest.TestCase):
    def test_default_cli_root_still_reads_package_contracts(self):
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.yaml"
            config.write_text("{}\n")
            argv = ["step02_behavior.py", "--action", "pilot-fit",
                    "--config", str(config), "--dry-run"]
            with chdir(directory), patch("sys.argv", argv), patch("econ_interp.stage0.runner.verify_sources") as verify, \
                    redirect_stdout(StringIO()):
                self.assertEqual(stage0.main("behavior"), 0)
            verify.assert_called_once_with(ROOT)

    def test_source_identity_includes_collection_and_mechanistic_code(self):
        seen = []

        def record(path):
            seen.append(path.relative_to(ROOT / "src").as_posix())
            return "fixture-file-hash"

        with patch("econ_interp.shared.io.file_hash", side_effect=record):
            io.source_hash()
        self.assertIn("econ_interp/stage0/runner.py", seen)
        self.assertIn("econ_interp/shared/io.py", seen)
        self.assertIn("econ_mechanistic/shared/path_patching.py", seen)
        self.assertIn("econ_mechanistic/stage2a/__init__.py", seen)

    def test_source_hash_ignores_other_installed_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for namespace in ("econ_interp", "econ_mechanistic"):
                (root / namespace).mkdir()
                (root / namespace / "__init__.py").write_text("# fixture\n")
            with patch("econ_interp.shared.io.source_root", return_value=root):
                before = io.source_hash()
                (root / "unrelated.py").write_text("# other distribution\n")
                self.assertEqual(before, io.source_hash())
                (root / "econ_mechanistic" / "__init__.py").write_text("# changed\n")
                self.assertNotEqual(before, io.source_hash())

    def test_record_store_reads_legacy_records_and_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            old = io.RecordStore(directory, {"run": "fixture"})
            old.put("prompt-1", {"score": 0.5})
            new = shared_io.RecordStore(directory, {"run": "fixture"})
            self.assertEqual(new.get("prompt-1"), {"score": 0.5})
            with self.assertRaisesRegex(ValueError, "Resume identity mismatch"):
                shared_io.RecordStore(directory, {"run": "changed"})


if __name__ == "__main__":
    unittest.main()

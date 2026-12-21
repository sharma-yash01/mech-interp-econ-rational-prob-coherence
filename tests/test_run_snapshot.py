"""A data run keeps one complete, immutable, nonexecutable configuration record."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.run_snapshot import resolve_configuration, save_snapshot, canonical, sha256


ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    config = {"schema_version": 1, "kind": "y1_combined_run_configuration",
              "common": {"settings": {"$file": "values.yaml"}},
              "system": {}, "inference": {"$file": "values.yaml", "$key": "inference"},
              "interpretability": {"$file": "values.yaml", "$key": "interpretability"},
              "persistence": {"filename": "run-config.json"}, "required_paths": ["inference.batch_size"]}
    (root / "job.yaml").write_text(yaml.safe_dump(config))
    (root / "values.yaml").write_text("inference: {batch_size: 2}\ninterpretability: {rank: 1}\n")
    return config


class RunSnapshot(unittest.TestCase):
    def test_real_entry_resolves_all_six_models_and_pending_operator_inputs(self):
        value = resolve_configuration(ROOT)
        cfg = value["configuration"]
        self.assertEqual(len(cfg["common"]["models"]), 6)
        self.assertEqual(cfg["inference"]["capture"], "off")
        self.assertEqual(cfg["interpretability"]["settings"]["das"]["backend"], "pyvene")
        self.assertEqual(cfg["inference"]["behavior_fitting"], cfg["common"]["scientific_policy"]["behavior"])
        self.assertNotIn("system.operator.spending_cap", value["unresolved"])
        self.assertNotIn("spending_cap", cfg["system"]["operator"])
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                save_snapshot(ROOT, output, "unlaunched")
            self.assertFalse(output.exists())

    def test_atomic_once_idempotent_and_changed_configuration_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root); out = root / "run"
            with ThreadPoolExecutor(max_workers=4) as pool:
                records = list(pool.map(lambda _: save_snapshot(root, out, "run1", "job.yaml"), range(4)))
            self.assertEqual(len({r["snapshot_sha256"] for r in records}), 1)
            saved = (out / "run-config.json").read_bytes()
            record = json.loads(saved)
            self.assertEqual(record["snapshot_sha256"], sha256(canonical(record["payload"])))
            self.assertEqual(record["payload"]["configuration"]["inference"]["batch_size"], 2)
            self.assertFalse(record["payload"]["execution_authorized"])
            self.assertEqual(len(list(out.iterdir())), 1)
            (root / "values.yaml").write_text("inference: {batch_size: 4}\ninterpretability: {rank: 1}\n")
            with self.assertRaisesRegex(ValueError, "differs"):
                save_snapshot(root, out, "run1", "job.yaml")
            self.assertEqual((out / "run-config.json").read_bytes(), saved)

    def test_missing_nested_input_cannot_seal_and_environment_is_not_exported(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); fixture(root)
            with patch.dict("os.environ", {"AWS_SECRET_ACCESS_KEY": "do-not-export", "Y1_FLEET_TOKEN": "private"}):
                result = resolve_configuration(root, "job.yaml")
            self.assertNotIn("do-not-export", json.dumps(result))
            (root / "values.yaml").unlink()
            with self.assertRaises(ValueError):
                save_snapshot(root, root / "run", "run1", "job.yaml")

    def test_duplicate_keys_python_tags_recursive_aliases_and_nonfinite_rejected(self):
        for raw in ("x: 1\nx: 2", "x: !!python/name:os.system", "x: &a [*a]", "x: .nan", "true: 1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_data(raw)

    def test_malformed_entry_fails_before_creating_run_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for raw in ("null", "[]", "schema_version: true\nkind: y1_combined_run_configuration"):
                (root / "job.yaml").write_text(raw)
                with self.subTest(raw=raw), self.assertRaisesRegex(ValueError, "Unsupported"):
                    save_snapshot(root, root / "run", "run1", "job.yaml")
                self.assertFalse((root / "run").exists())

    def test_executable_traversal_and_cyclic_references_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); config = fixture(root)
            for ref in ("../secret.yaml", "logic.py", "job.yaml"):
                config["common"] = {"$file": ref}
                (root / "job.yaml").write_text(yaml.safe_dump(config))
                with self.subTest(ref=ref), self.assertRaises(ValueError):
                    resolve_configuration(root, "job.yaml")

    def test_symlink_escape_and_changed_run_identity_rejected(self):
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as external:
            root = Path(folder); fixture(root)
            save_snapshot(root, root / "run", "run1", "job.yaml")
            with self.assertRaisesRegex(ValueError, "differs"):
                save_snapshot(root, root / "run", "run2", "job.yaml")
            (root / "values.yaml").unlink()
            target = Path(external) / "values.yaml"; target.write_text("{}")
            (root / "values.yaml").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "escapes"):
                resolve_configuration(root, "job.yaml")


if __name__ == "__main__":
    unittest.main()

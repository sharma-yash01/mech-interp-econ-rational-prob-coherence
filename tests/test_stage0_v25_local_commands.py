"""Step 02 and 02b CLI fixtures with an isolated profile STOP."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import yaml

from econ_interp.shared.io import digest, file_hash, read_json, write_json
from test_stage0_v25_grid import source

ROOT = Path(__file__).resolve().parents[1]


def configure(root):
    for name in ("config/gates.schema.json", "config/scientific-spec.yaml",
                 "config/analysis/profile-bindings.json",
                 "reports/gates/profile.power.json"):
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, root/name)
    stop = root/"decisions/NOGO-profile.power.yaml"
    stop.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/"tests/fixtures/profile-power-stop.json", stop)
    write_json(root/"config/source_manifest.json", {})
    gates = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
    gates["profile"].update(random_choosers=3, sampled_datasets=2)
    write_json(root/"config/gates.yaml", gates)
    policy = yaml.safe_load((root/"config/scientific-spec.yaml").read_text())
    policy["seeds"]["synthetic_agents"]["count"] = 2
    write_json(root/"config/scientific-spec.yaml", policy)


def manifest(root, rows, *, name="stimuli/prompts.json"):
    write_json(root/name, rows)
    write_json(root/"stimuli/design_manifest.json", {"purpose": "fixture",
        "files": {Path(name).name: file_hash(root/name)}, "prompt_files": [Path(name).name]})


def command(root, script, action, config, *, fixture=True):
    write_json(root/"action.json", config)
    args = [sys.executable, str(ROOT/"scripts"/script), "--root", str(root), "--action", action,
            "--config", str(root/"action.json")]
    if fixture:
        args.append("--fixture")
    return subprocess.run(args, capture_output=True, text=True, timeout=50)


class LocalFixtures(unittest.TestCase):
    def test_synthetic_command_uses_manifest_and_cannot_write_study_reports(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configure(root)
            rows = [{**source(k, w), "split": "fixture"} for k, w in (
                ("afriat", 0), ("seu", 0), ("seu", 2), ("belief", 0))]
            manifest(root, rows)
            config = {"rows": "stimuli/prompts.json", "policy": "config/scientific-spec.yaml",
                      "bindings": "config/analysis/profile-bindings.json",
                      "design_manifest": "stimuli/design_manifest.json", "output": "reports/fixtures/power/evidence.json"}
            result = command(root, "step02b_profile.py", "synthetic", config)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            evidence = read_json(root/config["output"])
            self.assertTrue(evidence["fixture"])
            self.assertEqual(set(evidence["families"]), {"afriat", "seu", "belief"})
            for family in evidence["families"]:
                report = root/"reports/fixtures/power/reports/gates"/f"profile.power.{family}.json"
                self.assertEqual(read_json(report)["git_commit"], "fixture")
            self.assertEqual(file_hash(root/"decisions/NOGO-profile.power.yaml"),
                             file_hash(ROOT/"tests/fixtures/profile-power-stop.json"))
            self.assertEqual(file_hash(root/"reports/gates/profile.power.json"),
                             file_hash(ROOT/"reports/gates/profile.power.json"))
            denied = command(root, "step02b_profile.py", "synthetic", config, fixture=False)
            self.assertEqual(denied.returncode, 2)
            self.assertIn("Formal acceptance output", denied.stderr)
            write_json(root/config["rows"], rows[:-1])
            denied = command(root, "step02b_profile.py", "synthetic", config)
            self.assertEqual(denied.returncode, 2)
            self.assertRegex(denied.stderr, "integrity|checksum|hash")

    def test_cluster_builder_emits_fit_map_checks_links_and_provenance(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            configure(root)
            rows = [{"id": f"prompt-{p}", "problem_id": p, "split": "fixture"} for p in ("c", "b", "a")]
            manifest(root, rows)
            assignments = {"a": "train", "b": "train", "c": "validation"}
            write_json(root/"splits.json", {"assignments": assignments, "sha256": digest(assignments)})
            write_json(root/"links.json", [["b", "a"]])
            cfg = {"stimuli": "stimuli", "split_manifest": "splits.json", "dependency_links": "links.json",
                   "output": "reports/fixtures/clusters.json"}
            result = command(root, "step02_behavior.py", "build-cluster-manifest", cfg)
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
            self.assertEqual(read_json(root/cfg["output"]), {"a": "a", "b": "a", "c": "c"})
            provenance = read_json(root/"reports/fixtures/clusters.inputs.json")
            self.assertEqual(provenance["inputs_sha256"]["dependency_links"], file_hash(root/"links.json"))
            for links, reason in [([["a", "c"]], "cross"), ([["a", "missing"]], "missing")]:
                write_json(root/"links.json", links)
                denied = command(root, "step02_behavior.py", "build-cluster-manifest", cfg)
                self.assertEqual(denied.returncode, 2)
                self.assertIn(reason, denied.stderr)

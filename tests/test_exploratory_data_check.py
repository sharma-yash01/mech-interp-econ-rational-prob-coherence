# Wiring: Exercises scripts/exploratory_data_check.py on synthetic collections via unittest discovery.
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest

from econ_interp.shared.collection import inputs
from econ_interp.shared.config import RunConfig, load
from econ_interp.shared.io import digest, write_json, write_parquet

ROOT = Path(__file__).resolve().parents[1]
MODEL = "qwen2.5-7b-instruct"


def first_listed_chooser(row):
    if row["formal"]["kind"] != "choice":
        return {"candidates": row["candidates"], "probabilities": [], "steps": [{"valid_label_mass": .98}]}
    first = [role == row["listing_order"][0] for role in row["label_roles"]]
    return {"label_logits": [8. if x else 0. for x in first], "valid_label_mass": .97,
            "conditional_probabilities": [.9997 if x else .0003 for x in first]}


class DataCheck(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()/"checkout"
        (self.root/"artifacts").mkdir(parents=True)
        (self.root/"artifacts/stimuli").symlink_to(ROOT/"artifacts/stimuli")

    def collect(self):
        run = load(ROOT/"config/experiment/stage0.yaml", RunConfig)
        model, records, identity = inputs(ROOT, run)
        out = self.root/f"artifacts/full-sweep-grid-v2-parallel-x/{MODEL}/pilot-inference/independent"
        rows = [{"id": r["id"], "problem_id": r["problem_id"], "ledger_id": r["ledger_id"], "split": r["split"],
                 "model_revision": model.revision, "prompt": r, "readout": first_listed_chooser(r)} for r in records]
        identity = json.loads(json.dumps(identity))
        write_json(out/"records/identity.json", {"hash": digest(identity), "inputs": identity})
        checksum = write_parquet(out/"scores.parquet", rows)
        write_json(out/"complete.json", {"status": "PASS", "condition": "independent", "identity": digest(identity),
                   "prompt_count": len(rows), "results_sha256": {"scores.parquet": checksum}, "model": model.model_dump()})
        return out

    def run_tool(self):
        code = subprocess.run([sys.executable, str(ROOT/"scripts/exploratory_data_check.py"), "--root", str(self.root),
                               "--sets", "pilot", "--workers", "2"], stdout=subprocess.DEVNULL).returncode
        summary = json.loads((self.root.parent/"exploratory-data-check/exploratory-summary.json").read_text())
        return code, {r["model"]: r for r in summary["collections"]}

    def test_verified_partial_missing_and_corrupt_collections(self):
        out = self.collect()
        partial = self.root/"artifacts/full-sweep-grid-v2-parallel-x/gemma-2-9b-it/pilot-inference/independent"
        write_json(partial/"progress.json", {"status": "RUNNING", "completed": 5, "requested": 7350, "error": None})
        code, found = self.run_tool()
        self.assertEqual(code, 1)
        self.assertEqual(found[MODEL]["status"], "COMPLETE_VERIFIED", found[MODEL])
        self.assertEqual(found[MODEL]["prompts"], 7350)
        self.assertEqual(found[MODEL]["binary"]["choices"], 7200)
        self.assertEqual(found[MODEL]["binary"]["order_flip_rate"], 1.0)
        self.assertGreater(found[MODEL]["binary"]["p_first_listed"], .99)
        self.assertEqual((found["gemma-2-9b-it"]["status"], found["gemma-2-9b-it"]["completed"]), ("INCOMPLETE", 5))
        self.assertEqual(found["llama-3.1-8b-instruct"]["status"], "NOT_STARTED")
        with tarfile.open(self.root.parent/"exploratory-data-check.tar.gz") as archive:
            self.assertIn(f"exploratory-data-check/exploratory-pilot-{MODEL}.jsonl.gz", archive.getnames())
        with (out/"scores.parquet").open("ab") as stream:
            stream.write(b"x")
        self.assertEqual(self.run_tool()[1][MODEL]["status"], "VERIFICATION_FAILED")


if __name__ == "__main__":
    unittest.main()

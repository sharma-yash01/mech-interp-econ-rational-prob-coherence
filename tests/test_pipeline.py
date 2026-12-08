# Wiring: Exercises econ_interp.stage0.stimuli.generate, econ_interp.shared.models.adapters, econ_interp.shared.readout.choice via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from support import fixture_config,ByteTokenizer,TinyModel
from econ_interp.stage0.stimuli.generate import build
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.readout.choice import batch_score
from econ_interp.shared.readout.teacher_forced import encode_candidates,score
from econ_interp.shared.io import RecordStore,read_json,digest,write_parquet


class Pipeline(unittest.TestCase):
    def test_seed_to_prompt_to_scores_to_durable_join(self):
        cfg=fixture_config(); model=TinyModel(); tokenizer=ByteTokenizer()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); first=build(cfg,root/"stimuli")
            prompts=read_json(root/"stimuli/prompts.json")
            store=RecordStore(root/"scores",{"invocation":first["invocation_id"],"model":"local-fixture"})
            rows=[]
            for p in prompts:
                e=tokenize(tokenizer,p,SimpleNamespace(chat_template="base",leading_space=False))
                if p["labels"]:value=batch_score(model,[e],0,"cpu")[0]
                else:value=score(model,encode_candidates(tokenizer,e["text"],p["candidates"],False),4,0,"cpu")
                row={"id":p["id"],"ledger_id":p["ledger_id"],"problem_id":p["problem_id"],"readout":value}
                store.put(p["id"],row);rows.append(row)
            write_parquet(root/"scores.parquet",rows)
            regenerated=build(cfg,root/"stimuli")
            self.assertEqual(first["invocation_id"],regenerated["invocation_id"])
            ledger_ids={r["id"] for r in first["ledger"] if r["status"]=="accepted"}
            self.assertTrue(all(row["ledger_id"] in ledger_ids for row in rows))
            self.assertEqual([store.get(p["id"]) for p in prompts],rows)

# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.collection, econ_interp.shared.cache.estimate via scripts/validate_local.py
# and unittest discovery; checks this part of the experiment before target acceptance.
"""User-run regressions; no downloads or study-model observations."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from support import TinyModel, ByteTokenizer, fixture_config, merging_label_tokenizer
from econ_interp.shared.config import RunConfig
from econ_interp.shared.collection import execute, implementation_blockers, selected_response
from econ_interp.shared.cache.estimate import estimate
from econ_interp.shared.guards import archive_permission, Blocked
from econ_interp.shared.io import read_json
from econ_interp.shared.readout.choice import batch_score
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.stage0.stimuli.subset import select_units
from econ_interp.shared.templates import variants


def run_settings():
    return dict(schema_version=1,purpose="exploratory",phase="pilot-inference",
        model_config_path="model.yaml",stimuli_path="inputs",output_path="exploratory-run",
        batch_size=1,candidate_batch_size=1,device="cpu",precision="float32",
        capture="residual",split_manifest=None,minimum_free_memory_bytes=1,
        readout_atol=0.0001,readout_rtol=0.0001,
        recording=dict(components=["residual"],trajectories="all_candidates",
            storage_dtype="float32",shard_bytes=1048576,metadata_bytes=4096,
            temporary_bytes=1048576,io_bytes_per_second=1000000.0))


class LocalCollection(unittest.TestCase):
    def test_whole_units_and_cross_split_refusal(self):
        records=[dict(id=f"{p}-{i}",problem_id=p,matched_set_id=group,split="pilot")
                 for p,group in [("a","linked"),("b","linked"),("c","single")] for i in range(3)]
        subset,manifest=select_units(records,1,43)
        ids={r["problem_id"] for r in subset}
        self.assertIn(ids,[{"a","b"},{"c"}])
        self.assertEqual(manifest,select_units(list(reversed(records)),1,43)[1])
        records[0]["split"]="test"
        with self.assertRaisesRegex(ValueError,"crosses splits"):
            select_units(records,1,43)

    def test_early_archive_storage_does_not_open_protected_splits(self):
        with tempfile.TemporaryDirectory() as root:
            archive_permission(root,[{"split":"pilot"}],collection_phase="pilot-inference",sequestered=True)
            for split in ("test","unassigned","train","fixture"):
                with self.subTest(split=split),self.assertRaises(Blocked):
                    archive_permission(root,[{"split":split}],collection_phase="pilot-inference",sequestered=True)
            with self.assertRaises(Blocked):
                archive_permission(root,[{"split":"pilot"}],collection_phase="pilot-inference")

    def test_storage_estimate_counts_dtype_and_all_rows(self):
        a=estimate([3,5],["a","b"],8,128,1000,128,1000,dtype="float16")
        b=estimate([3,5],["a","b"],8,128,1000,128,1000,dtype="float32")
        self.assertEqual(2*a["residual_bytes"],b["residual_bytes"])
        self.assertEqual(b["residual_bytes"],8*2*8*4)

    def test_complete_units_keep_existing_numerical_menus(self):
        cfg=fixture_config()
        cfg=cfg.model_copy(update={"purpose":"exploratory","families":[f.model_copy(update={"split":"pilot"}) for f in cfg.families]})
        records=[r for p in generate(cfg)["problems"] for r in variants(p,cfg)]
        selected,_=select_units(records,1,43)
        self.assertEqual(len(selected),9)
        self.assertEqual(sum(bool(r["labels"]) for r in selected),8)
        self.assertEqual([len(r["candidates"]) for r in selected if r["candidates"]],[21])
        self.assertTrue(all(r["analysis"]=="exploratory" for r in selected))

    def test_mps_and_residual_configuration_are_no_longer_placeholder_blockers(self):
        run=RunConfig.model_validate({**run_settings(),"device":"mps"})
        self.assertEqual(implementation_blockers(run),[])
        self.assertTrue(implementation_blockers(run.model_copy(update={"context_mode":"joint"})))

    def test_ties_remain_recorded(self):
        response=selected_response({"label_logits":[1.0,1.0],"conditional_probabilities":[0.5,0.5]},
                                   {"labels":["A","B"],"candidates":[]})
        self.assertEqual(response["answer"],"A")
        self.assertEqual(response["tied_indices"],[0,1])
        self.assertFalse(response["unique_highest_score"])

    def test_invalid_prompt_labels_and_candidates_fail_before_weights(self):
        class InvalidContinuation(ByteTokenizer):
            def decode(self,ids,**kwargs):
                return super().decode(ids,**kwargs).replace(":A",": A")
        class InvalidCandidate(ByteTokenizer):
            def decode(self,ids,**kwargs):
                return super().decode(ids,**kwargs).replace(":10",": 10")
        config=SimpleNamespace(chat_template="base",leading_space=False,
            label_sets={"binary":["A","B"]},verified_label_ids={"binary":[65,66]})
        for tokenizer,labels,candidates,error in (
                (InvalidContinuation(),["A","B"],[],"exact next-token continuation"),
                (InvalidCandidate(),[],["10"],"exact continuation")):
            record={"body":"Example\nAnswer:","spans":{},"labels":labels,"candidates":candidates}
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory, \
                    patch("econ_interp.shared.collection.inputs",return_value=(config,[record],{"fixture":True})), \
                    patch("econ_interp.shared.collection.inspect_runtime",return_value={"fixture":"cpu"}), \
                    patch("econ_interp.shared.collection.load_tokenizer",return_value=tokenizer), \
                    patch("econ_interp.shared.collection.load_model") as loader:
                run=RunConfig.model_validate(run_settings())
                with self.assertRaisesRegex(ValueError,error):
                    execute(directory,run,preflight=True)
                loader.assert_not_called()
                reports=list((Path(directory)/"reports/preflight").glob("*.json"))
                self.assertEqual(len(reports),1)
                report=read_json(reports[0])
                self.assertEqual(report["status"],"FAILED")
                self.assertIn(error,report["reason"])
                self.assertFalse((Path(directory)/run.output_path).exists())

    def test_capture_preflight_interruption_resume_and_corruption(self):
        cfg=fixture_config()
        cfg=cfg.model_copy(update={"purpose":"exploratory","families":[f.model_copy(update={"split":"pilot"}) for f in cfg.families]})
        records,selection=select_units([r for p in generate(cfg)["problems"] for r in variants(p,cfg)],1,43)
        run=RunConfig.model_validate(run_settings())
        model=TinyModel()
        tokenizer=merging_label_tokenizer()
        model.config=SimpleNamespace(max_position_embeddings=4096,final_logit_softcapping=None)
        config=SimpleNamespace(revision="a"*40,tokenizer_revision="b"*40,architecture="llama",
            n_layers=2,d_model=8,layer_module_path="model.layers",chat_template="base",leading_space=False,
            model_dump=lambda:{"revision":"a"*40,"name":"fixture"})
        identity={"run":run.model_dump(exclude={"resume"}),"selection":selection,"fixture":True,"stimuli_manifest":"c"*64}
        with tempfile.TemporaryDirectory() as directory, \
                patch("econ_interp.shared.collection.inputs",return_value=(config,records,identity)), \
                patch("econ_interp.shared.collection.inspect_runtime",return_value={"fixture":"cpu"}), \
                patch("econ_interp.shared.collection.load_tokenizer",return_value=tokenizer), \
                patch("econ_interp.shared.collection.load_model",return_value=(model,tokenizer)), \
                patch("econ_interp.shared.collection.validate_labels"), redirect_stdout(StringIO()):
            root=Path(directory)
            self.assertEqual(execute(root,run,preflight=True)["status"],"PASS")
            calls=0
            def interrupt(*args,**kwargs):
                nonlocal calls
                calls+=1
                if calls==2: raise KeyboardInterrupt("fixture interruption")
                return batch_score(*args,**kwargs)
            with patch("econ_interp.shared.collection.batch_score",side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):execute(root,run)
            out=root/run.output_path
            self.assertFalse((out/"complete.json").exists())
            self.assertEqual(read_json(out/"progress.json")["status"],"INTERRUPTED")
            complete=execute(root,run)
            self.assertEqual(complete["status"],"COMPLETE_EXPLORATORY")
            self.assertEqual(complete["prompt_count"],len(records))
            positions=read_json(out/"handoff/positions.json")
            numerical=[p for p in positions if p["candidate_encodings"]]
            self.assertEqual(len(numerical),1)
            self.assertEqual(len(numerical[0]["candidate_encodings"]),21)
            e=numerical[0]["encoding"]
            menus=numerical[0]["candidate_encodings"]
            self.assertTrue(any(t["input_ids"]!=tokenizer.encode(t["rendered_text"]) for t in menus))
            for t in menus:
                k=t["prefix_length"]
                self.assertEqual(t["input_ids"][:k],e["input_ids"])
                self.assertEqual(t["offsets"][:k],e["offsets"])
                self.assertEqual(tokenizer.decode(t["input_ids"],clean_up_tokenization_spaces=False),t["rendered_text"])
            self.assertEqual(execute(root,run)["prompt_count"],len(records))
            shard=next((out/"residuals/shards").glob("*.safetensors"))
            shard.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError,"corrupt residual"):
                execute(root,run)
            self.assertFalse((out/"complete.json").exists())

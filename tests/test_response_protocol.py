# Wiring: Exercises econ_interp.stage0.behavior.data, econ_interp.shared.collection, econ_interp.shared.config via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Main-path protocol integration: actual inputs, preflight, capture and exports."""
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import yaml

from support import TinyModel, fixture_config
from test_empty_assistant_diagnostic import ChatTokenizer
from test_local_collection import run_settings
from econ_interp.stage0.behavior.data import join
from econ_interp.shared.collection import execute, inputs
from econ_interp.shared.config import RunConfig
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, read_parquet, write_json, write_parquet
from econ_interp.shared.response_protocol import PROTOCOL, transform_prompt
from econ_interp.stage0.stimuli.generate import build


def fixture(root, *, capture="off"):
    package=Path(__file__).resolve().parents[1]
    cfg=fixture_config()
    cfg=cfg.model_copy(update={"purpose":"exploratory","families":[f.model_copy(update={"split":"pilot"}) for f in cfg.families]})
    build(cfg,root/"exploratory-inputs")
    write_json(root/"config/source_manifest.json",{})
    (root/"config/gates.yaml").write_bytes((package/"config/gates.yaml").read_bytes())
    (root/"fixture.lock").write_text("fixture-only")
    name="decisions/USER-2026-11-22-response-protocol-adoption.yaml"
    (root/"decisions").mkdir()
    (root/name).write_bytes((package/name).read_bytes())
    mc=yaml.safe_load((package/"config/models/exploratory-qwen2.5-7b-instruct.yaml").read_text())
    mc.update(name="synthetic",architecture="llama",n_layers=2,d_model=8,n_heads=2,head_dim=4,cache_layers=[0,1],
              layer_module_path="model.layers",attn_module_path="attn",o_proj_path="attn",leading_space=False,
              verified_label_ids={k:[ord(v) for v in labels] for k,labels in mc["label_sets"].items()})
    write_json(root/"model.yaml",mc)
    settings={**run_settings(),"stimuli_path":"exploratory-inputs","dependency_lock_path":"fixture.lock",
              "response_protocol":PROTOCOL,"capture":capture}
    if capture=="off":settings["recording"]={}
    run=RunConfig.model_validate(settings)
    model=TinyModel();model.config=SimpleNamespace(max_position_embeddings=4096,final_logit_softcapping=None)
    return run,model,ChatTokenizer()


class ResponseProtocol(unittest.TestCase):
    def test_legacy_serialization_and_new_protocol_identity_are_distinct(self):
        old=RunConfig.model_validate(run_settings())
        serialized=old.model_dump(exclude={"resume"})
        self.assertNotIn("response_protocol",serialized)
        self.assertEqual(RunConfig.model_validate(serialized).model_dump(exclude={"resume"}),serialized)
        new=RunConfig.model_validate({**run_settings(),"response_protocol":PROTOCOL})
        self.assertNotEqual(digest(new.model_dump(exclude={"resume"})),digest(serialized))
        self.assertEqual(new.model_dump()["response_protocol"],PROTOCOL)

    def test_real_input_path_preserves_whole_units_and_source_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run,model,tok=fixture(root)
            before={str(p):p.read_bytes() for p in (root/run.stimuli_path).iterdir()}
            config,rows,identity=inputs(root,run)
            self.assertEqual(len(rows),18)
            self.assertEqual(len(identity["selection"]["units"]),2)
            self.assertEqual(set(identity["selection"]["selected_prompt_ids"]),{r["id"] for r in rows})
            self.assertEqual(len(identity["response_protocol"]["source_to_prompt_ids"]),18)
            self.assertTrue(all(r["source_prompt_id"]!=r["id"] for r in rows))
            self.assertEqual(before,{str(p):p.read_bytes() for p in (root/run.stimuli_path).iterdir()})
            legacy=run.model_copy(update={"response_protocol":"legacy"})
            _,old,old_identity=inputs(root,legacy)
            self.assertNotIn("response_protocol",old_identity)
            self.assertEqual({r["source_prompt_id"] for r in rows},{r["id"] for r in old})
            for row in old:
                bad={**row,"split":"test"}
                with self.assertRaises(Blocked):transform_prompt(bad,PROTOCOL)
            with self.assertRaises(Blocked):transform_prompt(rows[0],PROTOCOL)
            (root/"decisions/USER-2026-11-22-response-protocol-adoption.yaml").unlink()
            with self.assertRaisesRegex(Blocked,"adoption"):inputs(root,run)

    def test_numerical_profile_format_is_preserved(self):
        row={"labels":[],"formal":{"kind":"afriat"},"split":"profile","candidates":["0","5","10"]}
        self.assertEqual(transform_prompt(row,PROTOCOL),row)

    def test_main_preflight_collection_resume_handoff_and_code_amounts(self):
        for capture in ("off","residual"):
            with self.subTest(capture=capture),tempfile.TemporaryDirectory() as d,ExitStack() as stack:
                root=Path(d);run,model,tok=fixture(root,capture=capture)
                stack.enter_context(patch("econ_interp.shared.collection.inspect_runtime",return_value={"fixture":"cpu"}))
                stack.enter_context(patch("econ_interp.shared.collection.load_tokenizer",return_value=tok))
                stack.enter_context(patch("econ_interp.shared.collection.load_model",return_value=(model,tok)))
                stack.enter_context(redirect_stdout(StringIO()))
                self.assertEqual(execute(root,run,preflight=True)["status"],"PASS")
                result=execute(root,run)
                self.assertEqual(result["prompt_count"],18)
                self.assertEqual(result["handoff"]["status"],"INTEGRITY_VERIFIED")
                out=root/run.output_path
                rows=list(read_parquet(out/"scores_exploratory.parquet"))
                ce=[r for r in rows if r["prompt"]["formal"]["kind"]=="ce"]
                self.assertEqual(len(ce),2)
                for row in rows:
                    self.assertIsNone(row["encoding"]["prefill_start"])
                    self.assertTrue(row["encoding"]["text"].endswith("<assistant>"))
                for row in ce:
                    self.assertEqual(row["readout"]["candidates"],list("ABCDEFGHIJKLMNOPQRSTU"))
                    self.assertEqual(len(row["candidate_encodings"]),21)
                    self.assertTrue(all(len(t["input_ids"])-t["prefix_length"]==1 for t in row["candidate_encodings"]))
                    self.assertTrue(all(len(v)==1 for v in row["readout"]["token_log_probabilities"]))
                    self.assertAlmostEqual(row["readout"]["conditional_mean_dollars"],sum(5*i*p for i,p in enumerate(row["readout"]["probabilities"])))
                    self.assertEqual(row["selected_response"]["amount_dollars"],5*row["selected_response"]["index"])
                    self.assertGreater(row["readout"]["allowed_answer_mass"],0)
                    self.assertEqual(len(row["archive_records"]),22 if capture=="residual" else 0)
                summary=read_json(out/"exploratory-response-format-summary.json")
                self.assertEqual(summary["choice_mass"]["count"],16)
                self.assertEqual(summary["ce_answer_mass"]["count"],2)
                self.assertEqual(summary["other_numerical_count"],0)
                self.assertEqual(execute(root,run)["reused_prompts"],18)
                # A protocol change cannot reuse the previous preflight or scores.
                with self.assertRaisesRegex(Blocked,"preflight"):
                    execute(root,run.model_copy(update={"response_protocol":"legacy"}))

    def test_split_code_fails_in_main_preflight_before_weights(self):
        class SplitCode(ChatTokenizer):
            def encode(self,text,**kwargs):
                return [85,85] if text=="U" else super().encode(text,**kwargs)
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            root=Path(d);run,_,_=fixture(root)
            stack.enter_context(patch("econ_interp.shared.collection.inspect_runtime",return_value={"fixture":"cpu"}))
            stack.enter_context(patch("econ_interp.shared.collection.load_tokenizer",return_value=SplitCode()))
            loader=stack.enter_context(patch("econ_interp.shared.collection.load_model"))
            with self.assertRaisesRegex(ValueError,"exact continuation|exactly one token"):
                execute(root,run,preflight=True)
            loader.assert_not_called()

    def test_behavior_join_reconstructs_protocol_and_rejects_wrong_prompt(self):
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            root=Path(d);run,model,tok=fixture(root)
            stack.enter_context(patch("econ_interp.shared.collection.inspect_runtime",return_value={"fixture":"cpu"}))
            stack.enter_context(patch("econ_interp.shared.collection.load_tokenizer",return_value=tok))
            stack.enter_context(patch("econ_interp.shared.collection.load_model",return_value=(model,tok)))
            stack.enter_context(redirect_stdout(StringIO()))
            execute(root,run,preflight=True);execute(root,run)
            out=root/run.output_path
            with self.assertRaisesRegex(Blocked,"incomplete"):join(root/run.stimuli_path,out)
            # Synthetic formal-completion fixture only; never changes real evidence.
            complete=read_json(out/"complete.json");complete["status"]="PASS"
            write_json(out/"complete.json",complete)
            rows=join(root/run.stimuli_path,out)
            self.assertEqual(len(rows),18)
            self.assertTrue(all(r.get("source_prompt_id") for r in rows))
            scores=list(read_parquet(out/"scores_exploratory.parquet"))
            scores[0]["prompt"]["body"]="tampered"
            complete["results_sha256"]["scores_exploratory.parquet"]=write_parquet(out/"scores_exploratory.parquet",scores)
            write_json(out/"complete.json",complete)
            with self.assertRaisesRegex(Blocked,"reconstructed"):join(root/run.stimuli_path,out)


if __name__=="__main__":unittest.main()

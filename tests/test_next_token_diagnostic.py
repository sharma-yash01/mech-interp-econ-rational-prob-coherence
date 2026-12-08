# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.diagnostics, econ_interp.shared.guards via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Offline synthetic apparatus tests; no checkpoint downloads or study inference."""
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

from support import ByteTokenizer, TinyModel, fixture_config
from test_local_collection import run_settings
from econ_interp.shared.config import RunConfig, add_collection_arguments
from econ_interp.shared.diagnostics import execute, from_arguments, prepare, select_prompts
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, digest, read_json, write_json
from econ_interp.shared.models.adapters import tokenize
from econ_interp.shared.readout.choice import batch_score, next_token_logits, vocabulary_diagnostic
from econ_interp.shared.readout.teacher_forced import encode_candidates, score
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.stage0.stimuli.subset import select_units
from econ_interp.shared.templates import variants


def fixture(root, *, chat_template="base", tokenizer=None):
    cfg=fixture_config()
    cfg=cfg.model_copy(update={"purpose":"exploratory","families":[f.model_copy(update={"split":"pilot"}) for f in cfg.families]})
    records,selection=select_units([r for p in generate(cfg)["problems"] for r in variants(p,cfg)],2,43)
    reference=root/"exploratory-reference"
    original=RunConfig.model_validate({**run_settings(),"output_path":str(reference),"subset_count":2,"subset_seed":43})
    model_data={"hf_id":"synthetic","revision":"a"*40,"tokenizer_revision":"b"*40}
    model_config=SimpleNamespace(**model_data,chat_template=chat_template,leading_space=False,
                                label_sets={"binary":["A","B"],"numeric":["1","2"]},
                                verified_label_ids={"binary":[65,66],"numeric":[49,50]},
                                model_dump=lambda:model_data)
    identity={"run":original.model_dump(exclude={"resume"}),"model":model_data,
              "runtime":{"fixture":"cpu"},"selection":selection,"source_sha256":"old-source",
              "git_commit":"old-commit","stimuli_manifest":"stimuli-hash","dependency_lock_sha256":"lock-hash",
              "gates_sha256":"gates-hash","splits_sha256":None}
    store=RecordStore(reference/"records",identity)
    class FullByteTokenizer(ByteTokenizer):
        def decode(self,ids,**kwargs):
            return bytes(ids).decode("latin1")
    tok=tokenizer if tokenizer is not None else FullByteTokenizer(); model=TinyModel()
    model.config=SimpleNamespace(max_position_embeddings=4096)
    for row in records:
        e=tokenize(tok,row,model_config)
        menus=encode_candidates(tok,e["text"],row["candidates"],False) if row["candidates"] else []
        readout=batch_score(model,[e],0,"cpu")[0] if row["labels"] else score(model,menus,1,0,"cpu")
        store.put(row["id"],{"id":row["id"],"prompt":row,"encoding":e,"candidate_encodings":menus,
                            "readout":readout,"split":"pilot","model_revision":model_config.revision,
                            "tokenizer_revision":model_config.tokenizer_revision})
    write_json(reference/"resolved_config.json",original.model_dump(exclude={"resume"}))
    write_json(reference/"complete.json",{"identity":digest(identity),"status":"COMPLETE_EXPLORATORY","prompt_count":len(records)})
    def current_inputs(root,run):
        current={**identity,"run":run.model_dump(exclude={"resume"}),"source_sha256":"new-source","git_commit":"new-commit"}
        current.pop("runtime")
        return model_config,records,current
    return reference,model_config,records,selection,model,tok,current_inputs


class NextTokenDiagnostic(unittest.TestCase):
    @unittest.skipUnless(torch.backends.mps.is_available(), "Requires native MPS")
    def test_mps_logits_are_audited_in_cpu_float64(self):
        logits=torch.full((128,),-30.0,dtype=torch.float32)
        logits[32]=10; logits[65]=-10; logits[66]=-20
        expected=vocabulary_diagnostic(logits,ByteTokenizer(),[65,66],[36],10,atol=1e-5,rtol=1e-5)
        actual=vocabulary_diagnostic(logits.to("mps"),ByteTokenizer(),[65,66],[36],10,atol=1e-5,rtol=1e-5)
        self.assertEqual(actual["normalization_audit_dtype"],"cpu/float64")
        for key in ("valid_label_mass","log_valid_mass","logsumexp_all_logits","total_softmax_sum"):
            self.assertEqual(actual[key],expected[key])
        self.assertEqual(actual["top_tokens"][0]["id"],32)
        self.assertTrue(actual["normalization_audit"]["log_mass_agrees"])

    def test_missing_mass_and_conditional_confidence_are_distinct(self):
        logits=torch.full((128,),-30.0)
        logits[ord(" ")]=10; logits[ord("A")]=-10; logits[ord("B")]=-20
        result=vocabulary_diagnostic(logits,ByteTokenizer(),[65,66],[36],10,atol=1e-5,rtol=1e-5)
        self.assertEqual(result["top_tokens"][0]["id"],32)
        self.assertGreater(result["top_k_mass"],0.99)
        self.assertLess(result["valid_label_mass"],1e-8)
        self.assertGreater(result["labels"][0]["conditional_probability"],0.99)
        self.assertEqual(result["labels"][0]["rank"],2)
        self.assertTrue(result["normalization_audit"]["log_mass_agrees"])
        self.assertAlmostEqual(result["total_softmax_sum"],1)
        self.assertEqual(result["candidate_first_tokens"][0]["id"],36)

    def test_independent_audit_catches_shared_production_error(self):
        logits=torch.arange(128,dtype=torch.float32)
        with patch("econ_interp.shared.readout.choice.summarize",return_value={"valid_label_mass":1.0,"conditional_probabilities":[0.5,0.5]}):
            result=vocabulary_diagnostic(logits,ByteTokenizer(),[65,66],[],10,atol=1e-5,rtol=1e-5)
        self.assertFalse(result["normalization_audit"]["mass_agrees"])

    def test_nonfinite_and_bad_ids_or_top_k_fail(self):
        for logits,ids,k in [(torch.tensor([float("nan"),0]),[0,1],1),
                             (torch.zeros(128),[65,65],10),(torch.zeros(128),[65,200],10),
                             (torch.zeros(128),[65,66],0),(torch.zeros(128),[65,66],129)]:
            with self.subTest(ids=ids,k=k),self.assertRaises(ValueError):
                vocabulary_diagnostic(logits,ByteTokenizer(),ids,[],k,atol=1e-5,rtol=1e-5)

    def test_final_position_mask_and_one_prompt_only_forward(self):
        encoding={"input_ids":[1,2,3],"attention_mask":[1,1,1],"answer_position":2}
        expected=torch.arange(12).reshape(1,3,4).float()
        model=Mock(return_value=SimpleNamespace(logits=expected))
        torch.testing.assert_close(next_token_logits(model,encoding,"cpu"),expected[0,2])
        self.assertEqual(model.call_count,1)
        self.assertFalse(model.call_args.kwargs["use_cache"])
        self.assertEqual(model.call_args.kwargs["input_ids"].tolist(),[[1,2,3]])
        for bad in ({**encoding,"answer_position":1},{**encoding,"attention_mask":[1,1,0]}):
            model.reset_mock()
            with self.assertRaises(ValueError):next_token_logits(model,bad,"cpu")
            model.assert_not_called()

    def test_selection_is_answer_independent_and_keeps_linked_prompts(self):
        cfg=fixture_config()
        cfg=cfg.model_copy(update={"purpose":"exploratory","families":[f.model_copy(update={"split":"pilot"}) for f in cfg.families]})
        records,selection=select_units([r for p in generate(cfg)["problems"] for r in variants(p,cfg)],2,43)
        chosen,details=select_prompts(records,selection)
        self.assertEqual(details,select_prompts(list(reversed(records)),selection)[1])
        self.assertEqual([r["labels"] for r in chosen],[["A","B"],["1","2"],[]])
        self.assertEqual(len({r["problem_id"] for r in chosen}),1)
        self.assertEqual(len(chosen[-1]["candidates"]),21)
        protected=deepcopy(records); protected[0]["split"]="test"
        with self.assertRaises(Blocked):select_prompts(protected,selection)
        with self.assertRaisesRegex(Blocked,"incomplete"):
            select_prompts([r for r in records if r["id"]!=chosen[0]["id"]],selection)

    def test_cli_rejects_mode_conflicts_and_baseline_overrides(self):
        parser=argparse.ArgumentParser()
        parser.add_argument("--root",default=Path("."))
        add_collection_arguments(parser)
        base=["--diagnose-next-token","--reference-run","exploratory-reference","--output-path","exploratory-result"]
        for override in (["--device","cpu"],["--config","other.yaml"],["--set","capture=off"]):
            with self.subTest(override=override),self.assertRaisesRegex(ValueError,"inherits"):
                from_arguments(parser.parse_args(base+override))
        with redirect_stdout(StringIO()),patch("sys.stderr",StringIO()),self.assertRaises(SystemExit):
            parser.parse_args(base+["--preflight"])
        with patch("econ_interp.shared.diagnostics.execute",return_value={}) as run:
            from_arguments(parser.parse_args(base+["--diagnostic-plan-only"]))
            self.assertTrue(run.call_args.kwargs["plan_only"])
            self.assertEqual(run.call_args.kwargs["top_k"],10)

    def test_end_to_end_three_forwards_no_collection_or_archive(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            original={str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()}
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.diagnostics.inspect_runtime",return_value={"fixture":"cpu"}))
            tokenizer_loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_tokenizer",return_value=tok))
            loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_model",return_value=(model,tok)))
            stack.enter_context(redirect_stdout(StringIO()))
            out=root/"exploratory-result"
            preview=execute(root,reference,out,plan_only=True)
            self.assertEqual(preview["status"],"DIAGNOSTIC_PLAN_ONLY")
            self.assertFalse(out.exists()); loader.assert_not_called(); tokenizer_loader.assert_not_called()
            forward=stack.enter_context(patch.object(model,"forward",wraps=model.forward))
            result=execute(root,reference,out)
            self.assertEqual(result["status"],"EXPLORATORY_DIAGNOSTIC_COMPLETE")
            self.assertEqual(forward.call_count,3)
            report=read_json(out/"exploratory-report.json")
            self.assertFalse(report["complete_collection"])
            self.assertFalse(report["scientific_gate_evidence"])
            self.assertEqual(report["conclusion"],"unresolved")
            self.assertTrue(all(r["baseline_comparison"]["label_logits_agree"] for r in report["results"][:2]))
            self.assertEqual(len(report["results"][-1]["candidate_first_token_mapping"]),21)
            self.assertTrue(all(c["agrees"] for c in report["results"][-1]["baseline_comparison"]["ce_first_token_comparisons"]))
            self.assertFalse((out/"complete.json").exists()); self.assertFalse((out/"residuals").exists())
            self.assertEqual(original,{str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()})
            with self.assertRaisesRegex(Blocked,"already exists"):
                execute(root,reference,out)
            with self.assertRaisesRegex(Blocked,"separate"):
                execute(root,reference,reference/"exploratory-nested")

    def test_changed_inputs_tokens_and_runtime_stop_before_weight_loading(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory)
            reference,config,records,selection,model,tok,current_inputs=fixture(root)
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=current_inputs))
            stack.enter_context(patch("econ_interp.shared.diagnostics.load_tokenizer",return_value=tok))
            loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_model"))
            stack.enter_context(redirect_stdout(StringIO()))
            with patch("econ_interp.shared.diagnostics.inspect_runtime",return_value={"fixture":"changed"}):
                with self.assertRaisesRegex(Blocked,"Runtime differs"):
                    execute(root,reference,root/"exploratory-runtime")
            with patch("econ_interp.shared.diagnostics.inspect_runtime",return_value={"fixture":"cpu"}),patch("econ_interp.shared.diagnostics.tokenize",return_value={"text":"changed"}):
                # First selected prompt is a choice, so candidates stay empty.
                with self.assertRaisesRegex(Blocked,"Retokenized"):
                    execute(root,reference,root/"exploratory-tokens")
            loader.assert_not_called()
            for name in ("exploratory-runtime","exploratory-tokens"):
                self.assertEqual(read_json(root/name/"exploratory-status.json")["status"],"FAILED")
                self.assertTrue((root/name/"exploratory-manifest.json").exists())
            def changed_inputs(root,run):
                c,r,i=current_inputs(root,run); i["dependency_lock_sha256"]="changed"
                return c,r,i
            with patch("econ_interp.shared.diagnostics.inputs",side_effect=changed_inputs),self.assertRaisesRegex(Blocked,"Reference changed"):
                prepare(root,reference,root/"exploratory-lock",10)
            self.assertFalse((root/"exploratory-lock").exists())

    def test_reference_record_corruption_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            selected,_=select_prompts(records,selection)
            p=reference/"records"/("exploratory-"+digest(selected[0]["id"])+".json")
            obj=read_json(p); obj["record"]["encoding"]["input_ids"][0]=7
            write_json(p,obj)
            with self.assertRaisesRegex(Blocked,"Corrupt"):
                prepare(root,reference,root/"exploratory-result",10)

# Wiring: Exercises econ_interp.shared.ce_diagnostic, econ_interp.shared.config, econ_interp.shared.guards via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Offline CE response-format, complete-menu and probability regressions."""
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import yaml

from test_empty_assistant_diagnostic import ChatTokenizer
from test_next_token_diagnostic import fixture
from econ_interp.shared.ce_diagnostic import authorization, encode_variant, execute, from_arguments, select_all_ce, steer_prompt, summarize_menu
from econ_interp.shared.config import add_collection_arguments
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json, write_json
from econ_interp.shared.readout.choice import next_token_logits, vocabulary_diagnostic
from econ_interp.shared.readout.teacher_forced import score


def decision(root,reference,selection):
    name="decisions/USER-2026-11-22-ce-single-token-diagnostic.yaml"
    data=yaml.safe_load((Path(__file__).resolve().parents[1]/name).read_text())
    data["scope"].update(reference_identity=read_json(reference/"records/identity.json")["hash"],
                         unit_count=len(selection["units"]),ce_count=len(selection["units"]))
    write_json(root/name,data)
    return data["scope"]


class CEDiagnostic(unittest.TestCase):
    def test_complete_pilot_selection_and_unchanged_economic_menu(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            ref,cfg,rows,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            scope=decision(root,ref,selection)
            ce,details=select_all_ce(rows,selection)
            authorization(root,scope["reference_identity"],details,cfg)
            self.assertEqual(len(ce),2)
            self.assertEqual(details,select_all_ce(list(reversed(rows)),selection)[1])
            changed=steer_prompt(ce[0],scope)
            self.assertEqual(changed["formal"],ce[0]["formal"])
            self.assertEqual(changed["body"].split("Available")[0],ce[0]["body"].split("Answer with")[0])
            self.assertEqual([x["candidate"] for x in changed["ce_amount_mapping"]],ce[0]["candidates"])
            self.assertEqual(changed["candidates"],list("ABCDEFGHIJKLMNOPQRSTU"))
            self.assertFalse(changed["labels"])
            self.assertNotEqual(changed["id"],ce[0]["id"])
            with self.assertRaises(Blocked):select_all_ce(rows[:-1],selection)
            bad=deepcopy(rows);bad[0]["split"]="test"
            with self.assertRaises(Blocked):select_all_ce(bad,selection)
            bad=deepcopy(ce[0]);bad["candidates"]=bad["candidates"][:-1]
            with self.assertRaises(Blocked):steer_prompt(bad,scope)
            bad=deepcopy(ce[0]);bad["formal"]["lottery"]["outcomes"][0][1]="4000"
            with self.assertRaisesRegex(Blocked,"payoffs"):steer_prompt(bad,scope)
            self.assertEqual(authorization(root,"other-run",details,cfg)["scope"]["reference_identity"], "other-run")

    def test_single_forward_equals_full_teacher_forcing_and_mean_uses_dollars(self):
        from econ_interp.shared.diagnostics import _saved_record
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            ref,cfg,rows,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            scope=decision(root,ref,selection);ce,_=select_all_ce(rows,selection)
            item=encode_variant(tok,ce[0],_saved_record(ref,ce[0]["id"])[0],cfg,scope)
            self.assertEqual(len(set(item["response_token_ids"])),21)
            self.assertIsNone(item["encoding"]["prefill_start"])
            expected=score(model,item["candidate_encodings"],1,0,"cpu")
            logits=next_token_logits(model,item["encoding"],"cpu")
            diag=vocabulary_diagnostic(logits,tok,item["response_token_ids"],[],10,atol=1e-5,rtol=1e-5)
            summary=summarize_menu(diag,item["prompt"]["ce_amount_mapping"])
            for actual,prob,logp in zip(summary["menu"],expected["probabilities"],expected["summed_log_probabilities"]):
                self.assertAlmostEqual(actual["conditional_probability"],prob,places=6)
                self.assertAlmostEqual(actual["log_probability"],logp,places=5)
            self.assertAlmostEqual(summary["conditional_mean_dollars"],sum(5*i*p for i,p in enumerate(expected["probabilities"])),places=4)

    def test_low_allowed_mass_is_visible_despite_confident_conditional_answer(self):
        logits=torch.full((256,),-30.0);logits[ord(" ")]=20;logits[ord("U")]=0
        ids=list(range(ord("A"),ord("U")+1))
        diagnostic=vocabulary_diagnostic(logits,ChatTokenizer(),ids,[],10,atol=1e-5,rtol=1e-5)
        mapping=[{"code":chr(i),"candidate":f"${5*n}","amount_dollars":5*n} for n,i in enumerate(ids)]
        result=summarize_menu(diagnostic,mapping)
        self.assertLess(result["allowed_answer_mass"],1e-8)
        self.assertFalse(result["unconstrained_top_is_allowed"])
        self.assertAlmostEqual(result["conditional_mean_dollars"],100,places=5)
        self.assertEqual(result["argmax_codes"],["U"])

    def test_execute_writes_partial_reports_and_never_changes_reference(self):
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            root=Path(d)
            ref,cfg,rows,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            decision(root,ref,selection)
            original={str(p):p.read_bytes() for p in ref.rglob("*") if p.is_file()}
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.ce_diagnostic.inspect_runtime",return_value={"fixture":"cpu"}))
            tokenizer=stack.enter_context(patch("econ_interp.shared.ce_diagnostic.load_tokenizer",return_value=tok))
            loader=stack.enter_context(patch("econ_interp.shared.ce_diagnostic.load_model",return_value=(model,tok)))
            stack.enter_context(redirect_stdout(StringIO()))
            out=root/"exploratory-ce"
            preview=execute(root,ref,out,plan_only=True)
            self.assertEqual(preview["prompt_count"],2);self.assertEqual(preview["amount_count"],21)
            self.assertFalse(out.exists());tokenizer.assert_not_called();loader.assert_not_called()
            forward=stack.enter_context(patch.object(model,"forward",wraps=model.forward))
            status=execute(root,ref,out)
            self.assertEqual(forward.call_count,2)
            self.assertEqual(status["status"],"EXPLORATORY_DIAGNOSTIC_COMPLETE")
            summary=read_json(out/"exploratory-ce-summary.json")
            self.assertEqual(summary["prompt_count"],2)
            self.assertIsNone(summary["formal_gate_result"])
            self.assertFalse(summary["complete_collection"])
            self.assertFalse((out/"complete.json").exists());self.assertFalse((out/"residuals").exists())
            manifest=read_json(out/"exploratory-manifest.json")
            self.assertEqual(len(manifest["variant_prompts"]),2)
            self.assertEqual(original,{str(p):p.read_bytes() for p in ref.rglob("*") if p.is_file()})
            with self.assertRaisesRegex(Blocked,"already exists"):execute(root,ref,out)

    def test_invalid_code_fails_before_weight_loading(self):
        class SplitCode(ChatTokenizer):
            def encode(self,text,**kwargs):
                return [85,85] if text=="U" else super().encode(text,**kwargs)
        with tempfile.TemporaryDirectory() as d,ExitStack() as stack:
            root=Path(d)
            ref,cfg,rows,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            decision(root,ref,selection)
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.ce_diagnostic.load_tokenizer",return_value=SplitCode()))
            loader=stack.enter_context(patch("econ_interp.shared.ce_diagnostic.load_model"))
            out=root/"exploratory-bad-code"
            with self.assertRaisesRegex(ValueError,"exactly one token"):execute(root,ref,out)
            loader.assert_not_called()
            self.assertEqual(read_json(out/"exploratory-status.json")["status"],"FAILED")

    def test_cli_rejects_collection_overrides(self):
        parser=argparse.ArgumentParser();parser.add_argument("--root",default=Path("."))
        add_collection_arguments(parser)
        args=["--diagnose-ce-single-token","--reference-run","ref","--output-path","exploratory-ce"]
        with patch("econ_interp.shared.ce_diagnostic.execute",return_value={}) as run:
            from_arguments(parser.parse_args(args));run.assert_called_once()
        for extra in (["--capture","off"],["--assistant-prefill","empty"],["--all-pilot-choices"]):
            with self.assertRaises(ValueError):from_arguments(parser.parse_args(args+extra))


if __name__=="__main__":unittest.main()

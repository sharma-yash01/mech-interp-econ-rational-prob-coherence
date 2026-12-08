# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.diagnostics, econ_interp.shared.guards via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Offline regressions for the user-approved iteration-4 prompt variant."""
import argparse
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from support import ByteTokenizer, fixture_config
from test_next_token_diagnostic import fixture
from econ_interp.shared.config import add_collection_arguments
from econ_interp.shared.diagnostics import empty_prefill_condition, empty_prefill_encoding, execute, from_arguments
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, read_json, write_json
from econ_interp.shared.models.adapters import tokenize, wrap
from econ_interp.stage0.stimuli.generate import generate
from econ_interp.shared.templates import variants
from econ_interp.shared.tokenizer_audit import from_arguments as audit_arguments


class ChatTokenizer(ByteTokenizer):
    def decode(self,ids,**kwargs):
        return bytes(ids).decode("latin1")

    def apply_chat_template(self,messages,*,tokenize=False,continue_final_message=False,add_generation_prompt=False):
        if continue_final_message and add_generation_prompt:
            raise AssertionError("Conflicting chat rendering modes")
        text="<system>Keep the original system context.</system><user>"+messages[0]["content"]+"</user>"
        if len(messages)>1:
            text+="<assistant>"+messages[1]["content"]
        elif add_generation_prompt:
            text+="<assistant>"
        return text


def decision(root):
    write_json(root/"decisions/USER-2026-11-22-empty-assistant-diagnostic.yaml",{
        "record_type":"user_instruction_amendment","diagnostic_variant":"empty_assistant",
        "implementation_authorized":True,"user_run_authorized":True,"production_adoption_authorized":False})


class EmptyAssistantDiagnostic(unittest.TestCase):
    def test_all_frames_offsets_and_label_ids_preserved(self):
        cfg=fixture_config(); tok=ChatTokenizer()
        model=SimpleNamespace(chat_template="instruct",leading_space=False,
            label_sets={"binary":["A","B"],"numeric":["1","2"],"ternary":["A","B","C"]},
            verified_label_ids={"binary":[65,66],"numeric":[49,50],"ternary":[65,66,67]})
        for row in variants(generate(cfg)["problems"][0],cfg):
            with self.subTest(frame=row["frame"],order=row["order"],labels=row["labels"]):
                old=tokenize(tok,row,model)
                new=empty_prefill_encoding(tok,row,model,old)
                self.assertEqual(new["text"]+"Answer:",old["text"])
                self.assertEqual(new["messages"],[old["messages"][0]])
                self.assertIsNone(new["prefill_start"])
                self.assertIsNone(new["assistant_prefill"])
                self.assertTrue(new["chat_rendering"]["add_generation_prompt"])
                self.assertEqual(new["answer_position"],len(new["input_ids"])-1)
                self.assertEqual(new["sites"],old["sites"])
                self.assertEqual(new["label_ids"],old["label_ids"])
                self.assertNotEqual(digest(new),digest(old))
                self.assertEqual(new["input_ids"],tok.encode(new["text"]))

    def test_answer_text_inside_user_is_not_misreported_as_prefill(self):
        row={"body":"The literal string Answer: is mentioned here.\nAnswer:","spans":{},"labels":["A","B"]}
        model=SimpleNamespace(chat_template="instruct",leading_space=False)
        e=tokenize(ChatTokenizer(),row,model,assistant_prefill=None)
        self.assertIn("Answer:",e["text"])
        self.assertIsNone(e["prefill_start"])
        self.assertEqual(e["messages"],[{"role":"user","content":row["body"][:-len("\nAnswer:")]}])

    def test_missing_boundary_base_mode_and_extra_context_change_fail(self):
        row={"body":"Choose A or B.\nAnswer:","spans":{},"labels":["A","B"]}
        tok=ChatTokenizer()
        with self.assertRaisesRegex(ValueError,"instruct"):
            wrap(tok,row,"base",assistant_prefill=None)
        class NoBoundary(ChatTokenizer):
            def apply_chat_template(self,messages,**kwargs):
                kwargs["add_generation_prompt"]=False
                return super().apply_chat_template(messages,**kwargs)
        with self.assertRaisesRegex(ValueError,"explicit assistant"):
            wrap(NoBoundary(),row,"instruct",assistant_prefill=None)
        class ChangedContext(ChatTokenizer):
            def apply_chat_template(self,messages,**kwargs):
                text=super().apply_chat_template(messages,**kwargs)
                return text.replace("original system","changed system") if len(messages)==1 else text
        model=SimpleNamespace(chat_template="instruct",leading_space=False)
        old=tokenize(tok,row,model)
        with self.assertRaisesRegex(Blocked,"more than"):
            empty_prefill_encoding(ChangedContext(),row,model,old)

    def test_explicit_decision_and_bare_instruct_configuration_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=SimpleNamespace(chat_template="instruct",leading_space=False)
            with self.assertRaisesRegex(Blocked,"Missing user decision"):
                empty_prefill_condition(root,config)
            decision(root)
            condition=empty_prefill_condition(root,config)
            self.assertIsNone(condition["assistant_prefill"])
            self.assertFalse(condition["production_adoption_authorized"])
            for mode,space in [("base",False),("instruct",True)]:
                with self.assertRaises(Blocked):
                    empty_prefill_condition(root,SimpleNamespace(chat_template=mode,leading_space=space))

    def test_three_forwards_new_identity_and_condition_effect_report(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory); decision(root)
            reference,config,records,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            original={str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()}
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.diagnostics.inspect_runtime",return_value={"fixture":"cpu"}))
            stack.enter_context(patch("econ_interp.shared.diagnostics.load_tokenizer",return_value=tok))
            loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_model",return_value=(model,tok)))
            stack.enter_context(redirect_stdout(StringIO()))
            output=root/"exploratory-empty"
            preview=execute(root,reference,output,assistant_prefill="empty",plan_only=True)
            self.assertEqual(preview["assistant_prefill"],"empty")
            loader.assert_not_called(); self.assertFalse(output.exists())
            original_forward=model.forward
            def check_manifest(**kwargs):
                manifest=read_json(output/"exploratory-manifest.json")
                self.assertEqual(manifest["identity"],digest({k:v for k,v in manifest.items() if k!="identity"}))
                self.assertEqual(len(manifest["variant_prompts"]),3)
                return original_forward(**kwargs)
            forward=stack.enter_context(patch.object(model,"forward",side_effect=check_manifest))
            result=execute(root,reference,output,assistant_prefill="empty")
            self.assertEqual(forward.call_count,3)
            report=read_json(output/"exploratory-report.json")
            self.assertEqual(report["iteration"],4)
            self.assertEqual(report["identity"],result["identity"])
            self.assertFalse(report["scientific_gate_evidence"])
            self.assertFalse(report["prompt_condition"]["free_generation"])
            self.assertFalse(report["prompt_condition"]["production_adoption_authorized"])
            for row in report["results"]:
                self.assertIsNone(row["encoding"]["prefill_start"])
                self.assertEqual(row["baseline_comparison"]["comparison_kind"],"prompt_condition_effect")
                self.assertNotIn("label_logits_agree",row["baseline_comparison"])
            ce=report["results"][-1]["baseline_comparison"]["ce_first_token_comparisons"]
            self.assertEqual(len(ce),21)
            self.assertNotIn("agrees",ce[0])
            self.assertEqual(original,{str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()})
            self.assertFalse((output/"residuals").exists())
            self.assertFalse((output/"complete.json").exists())

    def test_cli_condition_is_explicit_and_unavailable_to_spacing_audit(self):
        parser=argparse.ArgumentParser(); parser.add_argument("--root",default=Path("."))
        add_collection_arguments(parser)
        common=["--reference-run","exploratory-reference","--output-path","exploratory-empty","--assistant-prefill","empty"]
        with patch("econ_interp.shared.diagnostics.execute",return_value={}) as run:
            from_arguments(parser.parse_args(["--diagnose-next-token"]+common))
            self.assertEqual(run.call_args.kwargs["assistant_prefill"],"empty")
        with self.assertRaisesRegex(ValueError,"inherits"):
            audit_arguments(parser.parse_args(["--audit-label-spacing"]+common))


if __name__=="__main__":
    unittest.main()

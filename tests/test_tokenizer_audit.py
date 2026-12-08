# Wiring: Exercises econ_interp.shared.config, econ_interp.shared.guards, econ_interp.shared.io via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
"""Synthetic tokenizer tests; no downloads or real-model inference."""
import argparse
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from support import ByteTokenizer, merging_label_tokenizer
from test_next_token_diagnostic import fixture
from econ_interp.shared.config import add_collection_arguments
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json
from econ_interp.shared.tokenizer_audit import audit_conventions, execute, from_arguments, inspect_suffix


class SpacingTokenizer(ByteTokenizer):
    pairs={" A":128," B":129," C":130," $":131}

    def encode(self,text,add_special_tokens=False):
        result=[]; i=0
        while i<len(text):
            if text[i:i+2] in self.pairs:
                result.append(self.pairs[text[i:i+2]]); i+=2
            else:
                result.append(ord(text[i])); i+=1
        return result

    def decode(self,ids,**kwargs):
        inverse={i:s for s,i in self.pairs.items()}
        return "".join(inverse[i] if i in inverse else chr(i) for i in ids)


class TokenizerAudit(unittest.TestCase):
    def test_model_wide_spacing_fails_when_digits_are_multitoken(self):
        tok=SpacingTokenizer()
        config=SimpleNamespace(label_sets={"binary":["A","B"],"numeric":["1","2"],"ternary":["A","B","C"]})
        rows=[{"id":"pilot","candidates":["$0","$100"]}]
        encodings=[{"text":"Answer:","input_ids":tok.encode("Answer:")}]
        report=audit_conventions(tok,config,rows,encodings)
        self.assertEqual(report["admissible_choice_conventions"],["bare"])
        self.assertIsNone(report["selected_convention"])
        spaced=report["conditions"][1]
        checks={c["label_set"]:c for c in spaced["label_checks"]}
        self.assertTrue(checks["binary"]["admissible"])
        self.assertTrue(checks["ternary"]["admissible"])
        self.assertFalse(checks["numeric"]["admissible"])
        self.assertEqual(checks["numeric"]["labels"][0]["token_ids"],[32,49])
        self.assertIn("exactly one token",checks["numeric"]["failure_reason"])
        self.assertTrue(all(c["admissible"] for c in spaced["numerical_candidates"]))
        self.assertGreater(spaced["numerical_candidates"][1]["token_count"],1)

    def test_both_admissible_does_not_select_production_convention(self):
        class AllSpacedTokens(SpacingTokenizer):
            pairs={**SpacingTokenizer.pairs," 1":132," 2":133}
        tok=AllSpacedTokens()
        config=SimpleNamespace(label_sets={"binary":["A","B"],"numeric":["1","2"],"ternary":["A","B","C"]})
        report=audit_conventions(tok,config,[{"id":"pilot","candidates":[]}],
                                 [{"text":"Answer:","input_ids":tok.encode("Answer:")}])
        self.assertTrue(report["both_choice_conventions_admissible"])
        self.assertIsNone(report["selected_convention"])
        self.assertFalse(report["probability_mass_evaluated"])

    def test_whole_string_merge_does_not_replace_fixed_prefix(self):
        tok=merging_label_tokenizer()
        encoding={"text":"Answer:","input_ids":tok.encode("Answer:",add_special_tokens=False)}
        before=list(encoding["input_ids"])
        result=inspect_suffix(tok,encoding,"A",single_token=True)
        self.assertTrue(result["admissible"])
        self.assertFalse(result["whole_string_tokenization"]["preserves_prefix_ids"])
        self.assertFalse(result["whole_string_tokenization"]["equals_fixed_prefix_plus_tokens"])
        self.assertEqual(result["decoded_appended_suffix_escaped"],"'A'")
        self.assertEqual(encoding["input_ids"],before)

    def test_inexact_special_and_duplicate_labels_are_not_admissible(self):
        class ChangesBoundary(ByteTokenizer):
            def decode(self,ids,**kwargs):
                return super().decode(ids,**kwargs).replace(":A",": A")
        encoding={"text":"Answer:","input_ids":list(b"Answer:")}
        result=inspect_suffix(ChangesBoundary(),encoding,"A",single_token=True)
        self.assertFalse(result["admissible"])
        self.assertFalse(result["exact_fixed_prefix_continuation"])
        special=ByteTokenizer(); special.all_special_ids=[65]
        self.assertFalse(inspect_suffix(special,encoding,"A",single_token=True)["admissible"])
        report=audit_conventions(ByteTokenizer(),SimpleNamespace(label_sets={"duplicate":["A","A"]}),
                                 [{"id":"pilot","candidates":[]}],[encoding])
        self.assertEqual(report["admissible_choice_conventions"],[])
        self.assertIn("collide",report["conditions"][0]["label_checks"][0]["failure_reason"])

    def test_full_execution_loads_tokenizer_only_preserves_reference(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            config.label_sets["ternary"]=["A","B","C"]
            config.verified_label_ids["ternary"]=[65,66,67]
            original={str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()}
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            tokenizer_loader=stack.enter_context(patch("econ_interp.shared.tokenizer_audit.load_tokenizer",return_value=tok))
            model_loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_model",side_effect=AssertionError("No model loading")))
            runtime=stack.enter_context(patch("econ_interp.shared.diagnostics.inspect_runtime",side_effect=AssertionError("No device probe")))
            forward=stack.enter_context(patch.object(model,"forward",side_effect=AssertionError("No forwards")))
            stack.enter_context(redirect_stdout(StringIO()))
            out=root/"exploratory-spacing"
            result=execute(root,reference,out)
            self.assertEqual(result["status"],"EXPLORATORY_TOKENIZER_AUDIT_COMPLETE")
            tokenizer_loader.assert_called_once(); model_loader.assert_not_called(); runtime.assert_not_called(); forward.assert_not_called()
            report=read_json(out/"exploratory-report.json")
            self.assertEqual(report["model_forward_count"],0)
            self.assertFalse(report["model_loaded"])
            self.assertFalse(report["scientific_gate_evidence"])
            self.assertIsNone(report["selected_convention"])
            self.assertEqual(len(report["conditions"]),2)
            self.assertEqual(len(report["conditions"][0]["label_checks"]),9)
            self.assertEqual(len(report["conditions"][0]["numerical_candidates"]),21)
            self.assertNotIn("top_k",read_json(out/"exploratory-manifest.json"))
            self.assertFalse((out/"complete.json").exists())
            self.assertFalse((out/"residuals").exists())
            self.assertEqual(original,{str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()})
            with self.assertRaisesRegex(Blocked,"already exists"):
                execute(root,reference,out)

    def test_prefix_mismatch_leaves_failed_audit(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.tokenizer_audit.load_tokenizer",return_value=tok))
            stack.enter_context(patch("econ_interp.shared.tokenizer_audit.tokenize",return_value={"text":"changed"}))
            stack.enter_context(redirect_stdout(StringIO()))
            out=root/"exploratory-spacing"
            with self.assertRaisesRegex(Blocked,"Retokenized"):
                execute(root,reference,out)
            self.assertEqual(read_json(out/"exploratory-status.json")["status"],"FAILED")
            self.assertFalse((out/"exploratory-report.json").exists())

    def test_cli_rejects_inference_settings_and_dispatches_audit(self):
        parser=argparse.ArgumentParser()
        parser.add_argument("--root",default=Path("."))
        add_collection_arguments(parser)
        base=["--audit-label-spacing","--reference-run","exploratory-reference","--output-path","exploratory-spacing"]
        for extra in (["--device","mps"],["--top-k","10"],["--diagnostic-plan-only"],["--set","capture=off"]):
            with self.subTest(extra=extra),self.assertRaisesRegex(ValueError,"inherits"):
                from_arguments(parser.parse_args(base+extra))
        with patch("sys.stderr",StringIO()),self.assertRaises(SystemExit):
            parser.parse_args(base+["--diagnose-next-token"])
        with patch("econ_interp.shared.tokenizer_audit.execute",return_value={}) as run:
            from_arguments(parser.parse_args(base))
            run.assert_called_once()


if __name__=="__main__":
    unittest.main()

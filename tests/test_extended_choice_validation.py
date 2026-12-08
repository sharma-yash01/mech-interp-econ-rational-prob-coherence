# Wiring: Exercises econ_interp.shared.choice_validation, econ_interp.shared.config, econ_interp.shared.diagnostics via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""Offline tests of complete pilot-choice coverage without CE collection."""
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_empty_assistant_diagnostic import ChatTokenizer, decision
from test_next_token_diagnostic import fixture
from econ_interp.shared.choice_validation import authorization, select_all_choices, summarize
from econ_interp.shared.config import add_collection_arguments
from econ_interp.shared.diagnostics import execute, from_arguments
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json, write_json


def extended_decision(root,reference,selection,records):
    write_json(root/"decisions/USER-2026-11-22-extended-choice-validation.yaml",{
        "record_type":"user_instruction_amendment","diagnostic_variant":"empty_assistant_all_pilot_choices",
        "implementation_authorized":True,"user_run_authorized":True,"production_adoption_authorized":False,
        "scope":{"reference_identity":read_json(reference/"records/identity.json")["hash"],
                 "unit_count":len(selection["units"]),"choice_count":sum(bool(r["labels"]) for r in records),
                 "frames":["canonical","units","fraction","labels"],"orders":["forward","reverse"],
                 "capture":"off","assistant_prefill":"empty","free_generation":False,"complete_collection":False}})
    gates=Path(__file__).resolve().parents[1]/"config/gates.yaml"
    (root/"config").mkdir(exist_ok=True)
    (root/"config/gates.yaml").write_bytes(gates.read_bytes())


class ExtendedChoices(unittest.TestCase):
    def test_selection_covers_every_unit_and_rejects_protected_or_missing_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            selected,details=select_all_choices(records,selection)
            self.assertEqual(len(selected),16)
            self.assertEqual(details["unit_count"],2)
            self.assertEqual(len(details["excluded_numerical_prompt_ids"]),2)
            self.assertTrue(all(r["labels"] and not r["candidates"] for r in selected))
            self.assertEqual(details,select_all_choices(list(reversed(records)),selection)[1])
            with self.assertRaises(Blocked):select_all_choices(records[:-1],selection)
            protected=deepcopy(records); protected[0]["split"]="test"
            with self.assertRaises(Blocked):select_all_choices(protected,selection)

    def test_decision_binds_reference_and_complete_frame_order_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            reference,config,records,selection,model,tok,inputs=fixture(root)
            selected,details=select_all_choices(records,selection)
            identity=read_json(reference/"records/identity.json")["hash"]
            with self.assertRaisesRegex(Blocked,"Missing"):
                authorization(root,identity,details,selected)
            extended_decision(root,reference,selection,records)
            authorization(root,identity,details,selected)
            with self.assertRaisesRegex(Blocked,"scope"):
                authorization(root,"wrong-reference",details,selected)
            damaged=deepcopy(selected); damaged[0]["frame"]="unexpected"
            with self.assertRaisesRegex(Blocked,"frame/order"):
                authorization(root,identity,details,damaged)

    def test_summary_exposes_low_mass_and_arithmetic_disagreement(self):
        rows=[]
        for i,mass in enumerate([0.99,0.1]):
            rows.append({"id":str(i),"frame":"canonical","order":["forward","reverse"][i],"template":"canonical",
                "diagnostic":{"valid_label_mass":mass,"normalization_audit":{"mass_agrees":True,"log_mass_agrees":i==0}},
                "baseline_comparison":{"argmax_changed":i==1}})
        report=summarize(rows,0.5)
        self.assertEqual(report["overall"]["minimum"],0.1)
        self.assertEqual(report["overall"]["below_requirement_count"],1)
        self.assertEqual(report["overall"]["changed_argmax_count"],1)
        self.assertEqual(report["normalization_disagreement_prompt_ids"],["1"])
        self.assertIsNone(report["formal_gate_result"])
        self.assertFalse(report["scientific_gate_evidence"])

    def test_all_choices_execute_without_ce_and_write_small_summary(self):
        with tempfile.TemporaryDirectory() as directory,ExitStack() as stack:
            root=Path(directory); decision(root)
            reference,config,records,selection,model,tok,inputs=fixture(root,chat_template="instruct",tokenizer=ChatTokenizer())
            extended_decision(root,reference,selection,records)
            original={str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()}
            stack.enter_context(patch("econ_interp.shared.diagnostics.inputs",side_effect=inputs))
            stack.enter_context(patch("econ_interp.shared.diagnostics.inspect_runtime",return_value={"fixture":"cpu"}))
            stack.enter_context(patch("econ_interp.shared.diagnostics.load_tokenizer",return_value=tok))
            loader=stack.enter_context(patch("econ_interp.shared.diagnostics.load_model",return_value=(model,tok)))
            ce=stack.enter_context(patch("econ_interp.shared.diagnostics.encode_candidates",side_effect=AssertionError("CE excluded")))
            stack.enter_context(redirect_stdout(StringIO()))
            out=root/"exploratory-all-choices"
            preview=execute(root,reference,out,assistant_prefill="empty",all_pilot_choices=True,plan_only=True)
            self.assertEqual(preview["prompt_count"],16)
            loader.assert_not_called(); self.assertFalse(out.exists())
            forward=stack.enter_context(patch.object(model,"forward",wraps=model.forward))
            result=execute(root,reference,out,assistant_prefill="empty",all_pilot_choices=True)
            self.assertEqual(forward.call_count,16); ce.assert_not_called()
            self.assertEqual(result["prompt_forward_count"],16)
            report=read_json(out/"exploratory-report.json")
            summary=read_json(out/"exploratory-choice-summary.json")
            self.assertEqual(summary["overall"]["count"],16)
            self.assertEqual(len(summary["by_frame"]),4)
            self.assertEqual(len(summary["by_frame_order"]),8)
            self.assertTrue(all(r["count"]==2 for r in summary["by_frame_order"]))
            self.assertEqual(summary,report["choice_summary"])
            self.assertFalse(report["complete_collection"])
            self.assertFalse((out/"complete.json").exists())
            self.assertFalse((out/"residuals").exists())
            self.assertEqual(original,{str(p.relative_to(reference)):p.read_bytes() for p in reference.rglob("*") if p.is_file()})

    def test_cli_requires_explicit_empty_condition(self):
        with self.assertRaisesRegex(ValueError,"requires"):
            execute(Path("."),Path("absent"),Path("exploratory-unused"),all_pilot_choices=True)
        parser=argparse.ArgumentParser(); parser.add_argument("--root",default=Path("."))
        add_collection_arguments(parser)
        with patch("econ_interp.shared.diagnostics.execute",return_value={}) as run:
            from_arguments(parser.parse_args(["--diagnose-next-token","--assistant-prefill","empty",
                "--all-pilot-choices","--reference-run","ref","--output-path","exploratory-out"]))
            self.assertTrue(run.call_args.kwargs["all_pilot_choices"])


if __name__=="__main__":
    unittest.main()

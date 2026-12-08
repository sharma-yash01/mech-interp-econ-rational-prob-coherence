# Wiring: Selects complete exploratory pilot-choice sets and summarizes diagnostic readouts for
# diagnostics/CE tooling. Called by econ_interp.shared.ce_diagnostic, econ_interp.shared.diagnostics.
"""Extended choice-only diagnostic selection and descriptive reporting."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import statistics

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import file_hash


def select_all_choices(records, selection):
    if not records or any(r["split"]!="pilot" for r in records):
        raise Blocked("Extended choice validation admits pilot data only")
    ids=[r["id"] for r in records]
    if len(ids)!=len(set(ids)) or sorted(ids)!=sorted(selection["selected_prompt_ids"]):
        raise Blocked("Extended choice reference selection is incomplete or duplicated")
    selected=sorted((r for r in records if r["labels"]),
                    key=lambda r:(r["problem_id"],r["template"],r["frame"],r["order"],r["id"]))
    if not selected or any(r["candidates"] for r in selected):
        raise Blocked("Extended diagnostic requires choice-only rows")
    if any(not set(u["prompt_ids"])<=set(ids) or u["split"]!="pilot" for u in selection["units"].values()):
        raise Blocked("Extended diagnostic parent units are incomplete")
    return selected,{"rule":"all choice presentations in the original selected pilot units, sorted by metadata",
        "parent_units":selection["units"],"unit_count":len(selection["units"]),
        "choice_count":len(selected),"reference_prompt_count":len(records),
        "selected_prompt_ids":[r["id"] for r in selected],
        "excluded_numerical_prompt_ids":sorted(r["id"] for r in records if not r["labels"]),
        "coverage":"partial choice-only diagnostic; numerical menus are not evaluated"}


def authorization(root, reference_identity, selection, records):
    import yaml
    path=Path(root)/"decisions/USER-2026-11-22-extended-choice-validation.yaml"
    if not path.is_file():
        raise Blocked("Missing user decision for extended choice validation")
    decision=yaml.safe_load(path.read_text())
    required={"record_type":"user_instruction_amendment","diagnostic_variant":"empty_assistant_all_pilot_choices",
              "implementation_authorized":True,"user_run_authorized":True,"production_adoption_authorized":False}
    if not isinstance(decision,dict) or any(decision.get(k)!=v for k,v in required.items()):
        raise Blocked("User decision does not authorize extended choice validation")
    scope=decision["scope"]
    if (scope["reference_identity"]!=reference_identity or scope["unit_count"]!=selection["unit_count"]
            or scope["choice_count"]!=len(records) or scope["capture"]!="off" or scope["assistant_prefill"]!="empty"
            or scope["free_generation"] is not False or scope["complete_collection"] is not False):
        raise Blocked("Extended choice inputs do not match the authorized reference/scope")
    groups=defaultdict(list)
    for row in records:
        groups[row["problem_id"],row["template"]].append((row["frame"],row["order"]))
    expected=Counter(product(scope["frames"],scope["orders"]))
    if not groups or any(Counter(values)!=expected for values in groups.values()):
        raise Blocked("Extended choice validation requires every authorized frame/order exactly once per problem/template")
    return {"decision_path":str(path),"decision_sha256":file_hash(path),"scope":scope}


def summarize(results, requirement):
    if not results or any(r["diagnostic"]["valid_label_mass"] is None for r in results):
        raise ValueError("Choice validation summary requires nonempty choice results")
    def stats(rows):
        masses=[r["diagnostic"]["valid_label_mass"] for r in rows]
        return {"count":len(rows),"minimum":min(masses),"mean":statistics.mean(masses),
                "median":statistics.median(masses),"maximum":max(masses),
                "below_requirement_count":sum(m<requirement for m in masses),
                "changed_argmax_count":sum(r["baseline_comparison"]["argmax_changed"] for r in rows),
                "normalization_disagreement_count":sum(not (r["diagnostic"]["normalization_audit"]["mass_agrees"] and
                                                           r["diagnostic"]["normalization_audit"]["log_mass_agrees"]) for r in rows)}
    def grouped(fields):
        groups=defaultdict(list)
        for row in results:groups[tuple(row[f] for f in fields)].append(row)
        return [{**dict(zip(fields,key)),**stats(rows)} for key,rows in sorted(groups.items())]
    return {"analysis":"exploratory","scientific_gate_evidence":False,"formal_gate_result":None,
            "requirement_source":"config/gates.yaml:behavior.valid_label_mass_min",
            "valid_label_mass_requirement":requirement,
            "overall":stats(results),"by_frame":grouped(["frame"]),"by_order":grouped(["order"]),
            "by_template":grouped(["template"]),"by_frame_order":grouped(["frame","order"]),
            "below_requirement_prompt_ids":[r["id"] for r in results if r["diagnostic"]["valid_label_mass"]<requirement],
            "normalization_disagreement_prompt_ids":[r["id"] for r in results if not (
                r["diagnostic"]["normalization_audit"]["mass_agrees"] and r["diagnostic"]["normalization_audit"]["log_mass_agrees"])],
            "note":"Descriptive comparison only; no aggregation rule is selected for a formal gate. CE remains unresolved."}

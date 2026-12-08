# Wiring: Checks label-spacing admissibility on immutable pilot prefixes for explicit
# diagnostics before protocol/config selection. Called by econ_interp.cli.
"""Iteration 2: label-spacing admissibility on immutable pilot prefixes.

Loads only the tokenizer. Whole-string tokenization is descriptive and is never
substituted for the fixed-prefix continuation used by the scientific readout.
"""
import importlib.metadata
import platform

from econ_interp.shared.config import RunConfig
from econ_interp.shared.diagnostics import prepare
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, write_json
from econ_interp.shared.models.adapters import label_ids, load_tokenizer, tokenize, validate_labels
from econ_interp.shared.models.continuations import validate_continuation
from econ_interp.shared.readout.teacher_forced import encode_candidates


def inspect_suffix(tokenizer, encoding, suffix, *, single_token):
    prefix=encoding["input_ids"]
    tokens=tokenizer.encode(suffix,add_special_tokens=False)
    kwargs=dict(skip_special_tokens=False,clean_up_tokenization_spaces=False)
    before=tokenizer.decode(prefix,**kwargs)
    after=tokenizer.decode(prefix+tokens,**kwargs)
    decoded=tokenizer.decode(tokens,**kwargs)
    try:
        validate_continuation(tokenizer,prefix,tokens,suffix,single_token=single_token)
        error=None
    except ValueError as exc:
        error=str(exc)
    whole=tokenizer.encode(encoding["text"]+suffix,add_special_tokens=False)
    common=0
    for a,b in zip(prefix,whole):
        if a!=b:
            break
        common+=1
    return {"suffix_escaped":ascii(suffix),"token_ids":tokens,"token_count":len(tokens),
            "decoded_tokens_escaped":ascii(decoded),
            "decoded_appended_suffix_escaped":ascii(after[len(before):]) if after.startswith(before) else None,
            "exact_fixed_prefix_continuation":after==before+suffix,
            "admissible":error is None,"failure_reason":error,
            "fixed_input_ids_sha256":digest(prefix+tokens),
            "whole_string_tokenization":{"descriptive_only":True,"input_ids":whole,
                "equals_fixed_prefix_plus_tokens":whole==prefix+tokens,
                "preserves_prefix_ids":whole[:len(prefix)]==prefix,
                "common_prefix_token_count":common}}


def audit_conventions(tokenizer, config, records, encodings):
    if not records or len(records)!=len(encodings):
        raise Blocked("Audit requires an encoding for every selected prompt")
    if not config.label_sets or any(len(labels)<2 for labels in config.label_sets.values()):
        raise Blocked("Audit requires nonempty configured choice label sets")
    conditions=[]
    for leading_space in (False,True):
        name="leading_space" if leading_space else "bare"
        checks=[]; numerical=[]
        for row,encoding in zip(records,encodings):
            for set_name,labels in sorted(config.label_sets.items()):
                inspected=[{"label":label,**inspect_suffix(tokenizer,encoding,(" " if leading_space else "")+label,
                                                           single_token=True)} for label in labels]
                # Use the existing production validator to include distinct IDs
                # and exact continuation checks for the entire label set.
                try:
                    verified=label_ids(tokenizer,labels,leading_space,encoding["text"])
                    error=None
                except ValueError as exc:
                    verified=None; error=str(exc)
                checks.append({"prompt_id":row["id"],"label_set":set_name,"labels":inspected,
                               "admissible":error is None,"verified_ids":verified,"failure_reason":error})
            for candidate in row["candidates"]:
                numerical.append({"prompt_id":row["id"],"candidate":candidate,
                    **inspect_suffix(tokenizer,encoding,(" " if leading_space else "")+candidate,single_token=False)})
        conditions.append({"convention":name,"leading_space":leading_space,
            "admissible_all_choice_sets_and_prefixes":all(c["admissible"] for c in checks),
            "label_checks":checks,"numerical_candidates":numerical,
            "numerical_note":"Complete existing CE menu inspected for exact continuation; multi-token candidates are allowed. No CE scoring."})
    admissible=[c["convention"] for c in conditions if c["admissible_all_choice_sets_and_prefixes"]]
    return {"conditions":conditions,"admissible_choice_conventions":admissible,
            "both_choice_conventions_admissible":len(admissible)==2,
            "selected_convention":None,"probability_mass_evaluated":False,
            "next_review":("Both are token-admissible; review iteration 1 before an iteration-3 probability comparison."
                           if len(admissible)==2 else
                           "At least one convention is inadmissible; skip its model comparison. Review any prompt-boundary proposal separately.")}


def execute(root, reference, output):
    # Reuse baseline/source/split checks and the same deterministic pilot IDs.
    # The top-k parameter belongs only to the shared iteration-1 preparation;
    # remove it from this tokenizer-only manifest before persisting its identity.
    run,config,records,saved,manifest,output=prepare(root,reference,output,10)
    manifest.pop("top_k")
    manifest.pop("identity")
    manifest.update(kind="label_spacing_tokenizer_audit",iteration=2,
                    ce_scoring="tokenization of complete existing menu only; no scores",
                    changed_factor="inspect bare and leading-space suffixes on unchanged saved prefixes",
                    model_loaded=False,model_forward_count=0)
    manifest["identity"]=digest(manifest)
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"exploratory-manifest.json",manifest)
    write_json(output/"exploratory-status.json",{"status":"RUNNING","identity":manifest["identity"]})
    try:
        print(f"Tokenizer-only audit: {config.hf_id}@{config.tokenizer_revision}; no model weights or forwards",flush=True)
        tokenizer=load_tokenizer(config)
        validate_labels(tokenizer,config)
        encodings=[]
        for row,baseline in zip(records,saved):
            encoding=tokenize(tokenizer,row,config)
            candidates=encode_candidates(tokenizer,encoding["text"],row["candidates"],config.leading_space) if row["candidates"] else []
            if encoding!=baseline["encoding"] or candidates!=baseline["candidate_encodings"]:
                raise Blocked("Retokenized prompt/candidates differ from exact saved encodings")
            encodings.append(encoding)
        audit=audit_conventions(tokenizer,config,records,encodings)
        report={"status":"EXPLORATORY_TOKENIZER_AUDIT_COMPLETE","identity":manifest["identity"],
                "analysis":"exploratory","scientific_gate_evidence":False,"complete_collection":False,
                "model_loaded":False,"model_forward_count":0,"capture":"off",
                "model":config.model_dump(),"reference_identity":manifest["reference_identity"],
                "selection":manifest["selection"],"python":platform.python_version(),
                "packages":{name:importlib.metadata.version(name) for name in ("transformers","tokenizers","huggingface-hub")},
                "prefixes":[{"prompt_id":row["id"],"encoding":encoding,
                             "suffix_escaped":ascii(encoding["text"][-160:])} for row,encoding in zip(records,encodings)],
                **audit}
        path=output/"exploratory-report.json"
        write_json(path,report)
        for condition in audit["conditions"]:
            print(f"\n{condition['convention']}: admissible across all choice sets/prefixes = {condition['admissible_all_choice_sets_and_prefixes']}",flush=True)
            for check in condition["label_checks"]:
                print(f"  {check['prompt_id']} / {check['label_set']}:")
                for item in check["labels"]:
                    print(f"    {item['suffix_escaped']} -> {item['token_ids']} (n={item['token_count']}) decoded={item['decoded_appended_suffix_escaped']} admissible={item['admissible']} whole_string_preserves_prefix={item['whole_string_tokenization']['preserves_prefix_ids']}")
                if check["failure_reason"]:
                    print(f"    reason: {check['failure_reason']}")
        result={"status":report["status"],"report":str(path),"identity":manifest["identity"],
                "admissible_choice_conventions":audit["admissible_choice_conventions"],
                "selected_convention":None,"model_loaded":False,"model_forward_count":0}
        write_json(output/"exploratory-status.json",result)
        return result
    except BaseException as exc:
        write_json(output/"exploratory-status.json",{"status":"INTERRUPTED" if isinstance(exc,KeyboardInterrupt) else "FAILED",
                   "identity":manifest["identity"],"reason":str(exc),"model_loaded":False,"model_forward_count":0})
        raise


def from_arguments(args):
    forbidden={key for key in vars(args) if key in RunConfig.model_fields and key!="output_path"}
    if args.config is not None or args.dotted or forbidden or args.top_k is not None or args.diagnostic_plan_only or args.assistant_prefill is not None or args.all_pilot_choices:
        raise ValueError("Tokenizer audit inherits the reference; supply only --reference-run and --output-path")
    if args.reference_run is None or not getattr(args,"output_path",None):
        raise ValueError("--audit-label-spacing requires --reference-run and --output-path")
    return execute(args.root,args.reference_run,args.output_path)

from econ_interp.shared.paths import package_root
# Wiring: Dispatches setup, stimulus construction, collection and explicit diagnostics from the
# step scripts using validated configs and guards. Called by scripts/step00_setup.py,
# scripts/step01a_build.py, among other consumers.
import argparse
from pathlib import Path
import sys
from econ_interp.shared.config import (load, StimuliConfig, RunConfig, ModelConfig, require_step,
                       stage0_requirements, add_collection_arguments, run_from_arguments)
from econ_interp.shared.guards import Blocked, frozen, verify_sources, no_go
from econ_interp.shared.io import digest, file_hash, git_revision, write_json
from econ_interp.shared.reports.gate_report import unresolved


def setup(root):
    require_step("setup")
    import yaml
    root=Path(root); gaps=[]
    frozen(root)
    verify_sources(root)
    if not git_revision(root): gaps.append("No real source-control revision")
    for path,schema in [(root/"config/stimuli.yaml",StimuliConfig),(root/"config/experiment/stage0.yaml",RunConfig)]+[(p,ModelConfig) for p in sorted((root/"config/models").glob("*.yaml"))]:
        try: load(path,schema)
        except Exception as exc: gaps.append(f"{path.relative_to(root)}: {exc}")
    for check in (lambda:stage0_requirements(root),):
        try: check()
        except Blocked as exc: gaps.append(str(exc))
    gates=yaml.safe_load((root/"config/gates.yaml").read_text())
    from econ_interp.shared.config import validate_gates
    validate_gates(gates,root/"config/gates.schema.json")
    report={"git_commit":git_revision(root),"gates_sha256":file_hash(root/"config/gates.yaml"),"status":"BLOCKED" if gaps else "READY_FOR_PREFLIGHT","gaps":gaps}
    write_json(root/"reports/setup.json",report)
    if gaps: unresolved(root,"stage0.setup","; ".join(gaps),digest(report))
    return report


def main(step):
    parser=argparse.ArgumentParser(description=f"Y1 {step}: fixed-weight Stage 0 tooling")
    parser.add_argument("--root",type=Path,default=package_root())
    if step=="setup":
        parser.add_argument("--resolve-model",type=Path)
        parser.add_argument("--model-output",type=Path)
        parser.add_argument("--revision",default="main")
        parser.add_argument("--leading-space",choices=["true","false"])
    if step == "build": parser.add_argument("--config",type=Path,required=True)
    if step=="build": parser.add_argument("--output",type=Path,required=True)
    if step=="collect":
        add_collection_arguments(parser)
    args=parser.parse_args()
    try:
        if step != "collect": require_step(step)
        if step=="setup":
            if args.resolve_model:
                if args.model_output is None or args.leading_space is None:
                    raise ValueError("Model resolution requires --model-output and --leading-space true|false")
                from econ_interp.shared.models.resolve import resolve_checkpoint
                result=resolve_checkpoint(args.root,args.resolve_model,args.model_output,args.revision,args.leading_space=="true")
                print(result)
                return 0
            result=setup(args.root)
        elif step=="build":
            from econ_interp.stage0.stimuli.generate import build
            frozen(args.root)
            verify_sources(args.root)
            no_go(args.root)
            cfg=load(args.config,StimuliConfig)
            import yaml
            gates=yaml.safe_load((args.root/"config/gates.yaml").read_text())
            result=build(cfg,args.output,gates)
            from econ_interp.shared.io import read_json
            write_json(args.root/"reports/stimuli_coverage.json",read_json(args.output/"stimuli_coverage.json"))
            result={"problems":len(result["problems"]),"coverage":result["coverage"]}
        else:
            if args.diagnose_ce_single_token:
                from econ_interp.shared.ce_diagnostic import from_arguments
                result=from_arguments(args)
                print(result)
                return 0
            if args.audit_label_spacing:
                from econ_interp.shared.tokenizer_audit import from_arguments
                result=from_arguments(args)
                print(result)
                return 0
            if args.diagnose_next_token:
                from econ_interp.shared.diagnostics import from_arguments
                result=from_arguments(args)
                print(result)
                return 0
            if args.reference_run is not None or args.diagnostic_plan_only or args.top_k is not None or args.assistant_prefill is not None or args.all_pilot_choices:
                raise ValueError("Diagnostic arguments require --diagnose-next-token, --audit-label-spacing or --diagnose-ce-single-token")
            run, provenance = run_from_arguments(args)
            require_step(f"collect.{run.phase}")
            if args.print_config:
                import yaml
                print(yaml.safe_dump(run.model_dump(mode="json"), sort_keys=True), end="")
                return 0
            if args.adaptive_config:
                from econ_interp.shared.adaptive import execute as adaptive_execute
                result=adaptive_execute(args.root,run,args.adaptive_config,preflight=args.preflight,dry_run=args.dry_run)
            else:
                from econ_interp.shared.collection import execute
                result=execute(args.root,run,args.preflight,args.dry_run,provenance=provenance)
        if step=="setup": print({"status":result["status"],"unresolved_checks":len(result["gaps"]),"report":str(args.root/"reports/setup.json")})
        else: print(result)
        if result.get("status")=="BLOCKED": return 2
        return 0
    except (Blocked,ValueError,OSError,RuntimeError) as exc:
        import traceback
        detail = traceback.format_exc()
        print(detail, file=sys.stderr)
        print(f"BLOCKED: {exc}",file=sys.stderr)
        if step=="collect" and not (args.diagnose_next_token or args.audit_label_spacing or args.diagnose_ce_single_token):
            write_json(args.root/"reports/collection_failure.json",{"status":"BLOCKED","reason":str(exc),"traceback":detail})
        return 2

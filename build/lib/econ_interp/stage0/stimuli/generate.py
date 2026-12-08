# Wiring: Builds formal tasks, rendered prompts, coverage evidence and design manifests consumed
# by collection inputs. Called by econ_interp.cli, econ_interp.stage0.stimuli.audit.
"""Seeded selection within declared strata, with complete invocation ledger."""
import itertools
import math
import importlib.metadata
import platform
import random
import sys
from pathlib import Path
from econ_interp.shared.io import digest, source_hash, write_json, write_parquet, canonical
from econ_interp.stage0.stimuli.profile_items import construct
from econ_interp.shared.templates import variants


def derived_seed(master, *parts):
    return int(digest([master,*parts])[:16],16)


def generate(config):
    cfg=config.model_dump()
    invocation={"configuration":cfg,"config_sha256":digest(cfg),"generator_sha256":source_hash(),"master_seed":config.master_seed,"rng":"python.random.Random/MT19937","python":platform.python_version(),"package_versions":{name:importlib.metadata.version(name) for name in ("pydantic","PyYAML")},"template_sha256":digest([t.model_dump() for t in config.templates])}
    invocation_id=digest(invocation)
    ledger=[]; problems=[]; coverage=[]; seen=set()
    for family in config.families:
        for stratum in family.strata:
            seed=derived_seed(config.master_seed,family.set_id,stratum.id)
            rng=random.Random(seed)
            keys=sorted(stratum.levels)
            if math.prod(len(stratum.levels[k]) for k in keys)>1_000_000:
                raise ValueError("Explicit candidate space exceeds engineering bound; partition into smaller strata")
            candidates=stratum.candidates.copy() if stratum.candidates else list(itertools.product(*(stratum.levels[k] for k in keys)))
            rng.shuffle(candidates)
            accepted=0
            for attempt in range(family.max_attempts_per_stratum):
                if accepted==stratum.quota: break
                if attempt>=len(candidates) and not stratum.continuous: break
                item_seed=derived_seed(seed,attempt)
                irng=random.Random(item_seed)
                selected=candidates[attempt%len(candidates)]
                params={**stratum.fixed,**(selected if stratum.candidates else dict(zip(keys,selected))),**{k:irng.uniform(*bounds) for k,bounds in sorted(stratum.continuous.items())}}
                record={"invocation_id":invocation_id,"family":family.name,"set_id":family.set_id,"stratum":stratum.id,"family_seed":seed,"item_seed":item_seed,"attempt":attempt,"params":params}
                record["id"]=digest(record)
                try:
                    items,relations=construct(family.name,params)
                    validate_constraints(stratum.constraints,items)
                    if config.purpose=="exploratory":
                        relations={**relations,"analysis":"exploratory"}
                    formal_hash=digest([family.name,items])
                    if formal_hash in seen: raise ValueError("Duplicate formal problem")
                    problem={"id":digest([family.set_id,formal_hash]),"ledger_id":record["id"],"family":family.name,"set_id":family.set_id,"split":family.split,"items":items,"relations":relations,"params":params,"stratum":stratum.id}
                    # Rendering validation is part of acceptance, before inference.
                    list(variants(problem,config))
                    seen.add(formal_hash)
                    record.update(status="accepted",problem_id=problem["id"],derived=relations)
                    problems.append(problem); accepted+=1
                except (ValueError,KeyError,TypeError,ZeroDivisionError) as exc:
                    record.update(status="rejected",reason=str(exc))
                ledger.append(record)
            coverage.append({"set_id":family.set_id,"stratum":stratum.id,"required":stratum.quota,"realized":accepted,"complete":accepted==stratum.quota})
    return {"invocation":invocation,"invocation_id":invocation_id,"ledger":ledger,"problems":problems,"coverage":coverage}


def validate_constraints(constraints, items):
    """Check declared strata on the actual rounded quantities shown to the model."""
    from fractions import Fraction as F
    if not constraints: return
    item=items[0]
    values=list(map(F,item['rounded']))
    if 'return_ratio' in constraints:
        lo,hi=map(lambda x:F(str(x)),constraints['return_ratio'])
        ratio=values[0]/values[1]
        if not lo <= ratio < hi and not (hi == 10 and ratio == hi):
            raise ValueError('Rounded return ratio outside declared bin')
    if 'price_order' in constraints:
        order=constraints['price_order']
        if sorted(order) != list(range(len(values))) or not all(values[a] < values[b] for a,b in zip(order,order[1:])):
            raise ValueError('Rounded prices violate declared strict ordering')
    if 'price_spread' in constraints:
        lo,hi=map(lambda x:F(str(x)),constraints['price_spread'])
        spread=max(values)/min(values)
        if not lo <= spread < hi and not (hi == 10 and spread == hi):
            raise ValueError('Rounded price spread outside declared bin')


def build(config, output, gates=None):
    output=Path(output)
    if config.purpose=="exploratory" and not output.name.startswith("exploratory"):
        raise ValueError("Exploratory design output must start with exploratory")
    result=generate(config)
    output.mkdir(parents=True,exist_ok=True)
    if (output/"design_manifest.json").exists():
        from econ_interp.shared.io import read_json
        old=read_json(output/"design_manifest.json")
        if old["invocation_id"]!=result["invocation_id"]:
            raise ValueError("Stimulus output already bound to another design")
    write_json(output/"parameter_ledger.json",{k:result[k] for k in ("invocation","invocation_id","ledger")})
    write_json(output/"stimuli_coverage.json",result["coverage"])
    if not all(c["complete"] for c in result["coverage"]):
        raise ValueError("Unfilled coverage; see saved ledger and coverage report")
    if config.purpose=="study":
        if gates is None: raise ValueError("Study generation requires config/gates.yaml")
        from econ_interp.stage0.stimuli.audit import audit
        try:
            acceptance=audit(result["problems"],gates,config=config)
        except ValueError as exc:
            write_json(output/"construction_acceptance.json",{"status":"FAIL","reason":str(exc)})
            raise
        write_json(output/"construction_acceptance.json",acceptance)
    if config.purpose=="exploratory":
        write_json(output/"exploratory_construction.json",{
            "status":"CONSTRUCTED", "scientific_acceptance":False,
            "config":config.model_dump(), "coverage":result["coverage"],
            "note":"Explicit separate pilot/profile design; not the full study audit"})
    prompts=[p for problem in result["problems"] for p in variants(problem,config)]
    prompt_files=[]
    problem_files=[]
    for suffix,exploratory in [("",False),("_exploratory",True)]:
        rows=[p for p in prompts if (p["analysis"]=="exploratory")==exploratory]
        formal=[p for p in result["problems"] if (p["relations"].get("analysis")=="exploratory")==exploratory]
        if rows:
            name=f"prompts{suffix}.json"; write_json(output/name,rows); prompt_files.append(name)
            name=f"problems{suffix}.json"; write_json(output/name,formal); problem_files.append(name)
    from econ_interp.shared.io import file_hash
    hashes={name:file_hash(output/name) for name in ["parameter_ledger.json","stimuli_coverage.json",*prompt_files,*problem_files]}
    from econ_interp.shared.io import read_json
    for name in prompt_files+problem_files:
        parquet=name.replace(".json",".parquet")
        hashes[parquet]=write_parquet(output/parquet,read_json(output/name))
    if config.purpose=="study": hashes["construction_acceptance.json"]=file_hash(output/"construction_acceptance.json")
    if config.purpose=="exploratory": hashes["exploratory_construction.json"]=file_hash(output/"exploratory_construction.json")
    write_json(output/"design_manifest.json",{"invocation_id":result["invocation_id"],"purpose":config.purpose,"config_sha256":digest(config.model_dump()),"files":hashes,"prompt_files":prompt_files,"problems":len(result["problems"]),"prompts":len(prompts)})
    return result

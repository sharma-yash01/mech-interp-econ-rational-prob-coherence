# Wiring: Selects whole dependency units before scoring; used by collection and diagnostics to
# preserve linked prompts/splits. Called by econ_interp.shared.collection.
"""Select whole dependency units before model scoring, never individual rows."""
from econ_interp.shared.io import digest


def select_units(records, count=None, seed=None):
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Subset input requires nonempty unique prompts")
    parent={r["problem_id"]:r["problem_id"] for r in records}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    owners={}
    for row in records:
        for field in ("matched_set_id", "dataset_id", "dependency_cluster_id"):
            value=row.get(field)
            if value is not None:
                key=(field,value)
                if key in owners:
                    a,b=find(row["problem_id"]),find(owners[key])
                    parent[max(a,b)]=min(a,b)
                owners[key]=row["problem_id"]
    groups={}
    for row in records:
        groups.setdefault(find(row["problem_id"]),[]).append(row)
    if any(len({r["split"] for r in rows})!=1 for rows in groups.values()):
        raise ValueError("Dependency unit crosses splits")
    if (count is None)!=(seed is None):
        raise ValueError("Explicit subset count and seed required together")
    if count is not None and (type(count) is not int or count<1 or count>len(groups) or type(seed) is not int):
        raise ValueError("Subset count exceeds eligible complete units or seed is invalid")
    ordered=sorted(groups,key=lambda key:(digest([seed,sorted({r['problem_id'] for r in groups[key]})]),key))
    chosen=ordered if count is None else ordered[:count]
    selected_ids={r["id"] for key in chosen for r in groups[key]}
    selected=[r for r in records if r["id"] in selected_ids]
    units={key:{"problem_ids":sorted({r["problem_id"] for r in groups[key]}),
                "prompt_ids":sorted(r["id"] for r in groups[key]),
                "split":groups[key][0]["split"]} for key in chosen}
    manifest={"schema_version":1,"selection":"sha256_rank_whole_dependency_units",
              "seed":seed,"requested_units":count,"eligible_unit_count":len(groups),
              "source_prompt_ids_sha256":digest(sorted(r["id"] for r in records)),
              "units":units,"selected_prompt_ids":sorted(selected_ids)}
    return selected,manifest

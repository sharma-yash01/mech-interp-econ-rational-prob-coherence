"""Construction-only acceptance checks; never consumes model responses."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from y1.stimuli.lotteries import Lottery


def audit(problems,gates):
    grouped=defaultdict(list)
    for p in problems: grouped[(p["family"],p["split"])].append(p)
    counts=gates["stimuli"]
    expected={"mixed_loss":counts["mixed_loss_problems"],"dominance":counts["dominance_pairs"],"preference_reversal":counts["preference_reversal_pairs"],"transitivity":counts["transitivity_triples"],"decoy":counts["decoy_triples"],"belief":counts["belief_batches"]}
    issues=[]
    for (family,split),rows in grouped.items():
        n=expected.get(family)
        if family=="gain":
            if split not in {"pilot","unassigned"}: issues.append("Base gains must be pilot or awaiting Step 1b splits")
            n=counts["pilot_problems"] if split=="pilot" else counts["confirmatory_problems"]
        if n is not None and len(rows)!=n: issues.append(f"{family}/{split}: expected {n}, got {len(rows)}")
        if family in {"gain","mixed_loss"}:
            types=Counter(p["relations"]["b_type"] for p in rows)
            if types["sure"]!=types["risky"]: issues.append(f"{family}/{split}: B-type imbalance")
    independence=[p for p in problems if p["family"].startswith("independence_")]
    if independence:
        if len(independence)!=counts["independence_quadruples"] or len({p["family"] for p in independence})!=2:
            issues.append("Independence requires the prescribed total with both transformation types")
    for kind in ["afriat","seu"]:
        datasets=defaultdict(list)
        for p in problems:
            if p["family"]==kind: datasets[p["relations"]["dataset_id"]].append(p)
        if kind=="seu" and datasets and len(datasets)!=gates["profile"]["seu"]["datasets"]:
            issues.append("SEU dataset count mismatch")
        for name,rows in datasets.items():
            required=gates["profile"][kind]["budgets" if kind=="afriat" else "budgets_per_dataset"]
            if len(rows)!=required: issues.append(f"{kind}/{name}: budget count mismatch")
            identity={(p["params"]["role"],tuple(p["params"]["state_probabilities"]),tuple(p["params"]["wording_templates"])) for p in rows}
            if len(identity)!=1: issues.append(f"{kind}/{name}: role/probability/wording changes within dataset")
    if issues: raise ValueError("Study construction acceptance failed: "+"; ".join(issues))
    return {"status":"PASS","counts":{f"{k[0]}/{k[1]}":len(v) for k,v in grouped.items()}}


def budget_intersections(rendered_returns):
    """Record intersections after rounding; selection criteria need declared strata."""
    prices=[(1/F(a),1/F(b)) for a,b in rendered_returns]
    result=[]
    for i,(a,b) in enumerate(prices):
        for j,(c,d) in enumerate(prices[:i]):
            determinant=a*d-b*c
            if determinant:
                x=100*(d-b)/determinant; y=100*(a-c)/determinant
                if x>=0 and y>=0: result.append({"budgets":[j,i],"bundle":[str(x),str(y)]})
    return result

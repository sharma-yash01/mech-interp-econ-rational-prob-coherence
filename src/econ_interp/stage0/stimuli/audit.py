# Wiring: Checks formal construction coverage/invariants for generated stimuli before collection
# can accept the design manifest. Called by econ_interp.stage0.stimuli.generate.
"""Construction-only acceptance checks; never consumes model responses."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from econ_interp.shared.lotteries import Lottery


def audit(problems,gates,config=None):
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
    details={}
    if config is not None and config.construction_checks:
        details=coverage_audit(problems,config,issues)
    if issues: raise ValueError("Study construction acceptance failed: "+"; ".join(issues))
    return {"status":"PASS","counts":{f"{k[0]}/{k[1]}":len(v) for k,v in grouped.items()},
            "coverage_checks":details,"scientific_gate_evidence":False}


def audit_repair(problems, revised, assignments, *, risky_only, split="test", occupied=()):
    """Audit one split's per-model overlay, including the D68 exception.

    Every original validation menu stays in the design, so a repaired one may not repeat any of them.
    """
    original = {p["id"]: tuple(Lottery.from_dict(o) for o in p["items"][0]["options"])
                for p in problems if p["family"] == "gain"}
    audited = {pid for pid in original if assignments.get(pid) == split}
    if set(revised) != audited:
        raise ValueError(f"The repair must account for exactly the recorded {split} problems")
    seen = {(a, b) for pid, (a, b) in original.items() if pid not in audited} | set(occupied)
    retained = set(original.values()) if split != "test" else set()
    original_types, final_types, signs = Counter(), Counter(), Counter()
    added = 0
    for pid in sorted(audited):
        a, old_b = original[pid]
        entry = revised[pid]
        b = Lottery.from_dict(entry["primary"])
        reference = Lottery.from_dict(entry["reference"])
        old_type = "sure" if len(old_b.outcomes) == 1 else "risky"
        new_type = "sure" if len(b.outcomes) == 1 else "risky"
        expected_addition = risky_only and old_type == "sure"
        if (entry["original"] != old_b.as_dict() or entry["secondary_sure"] != expected_addition
                or new_type != ("risky" if expected_addition else old_type)):
            raise ValueError(f"Unexpected B-type change in the {split} repair")
        if (tuple(p for p, _ in reference.outcomes) != tuple(p for p, _ in b.outcomes)
                or reference.outcomes[1:] != b.outcomes[1:]
                or any(payoff < 0 or payoff.denominator != 1 for _, payoff in b.outcomes)):
            raise ValueError(f"The {split} repair changed a fixed probability or low payoff")
        if ((a, b) in seen or (expected_addition and (a, old_b) in seen)
                or b != old_b and (a, b) in retained):
            raise ValueError(f"Duplicate menu in the per-model {split} repair")
        seen.add((a, b))
        if expected_addition:
            if reference.ev != old_b.ev:
                raise ValueError("D68 reference gamble changed the original sure amount's mean")
            seen.add((a, old_b))
            added += 1
        original_types[old_type] += 1
        final_types[new_type] += 1
        signs[f"{new_type}/{(a.ev > b.ev)-(a.ev < b.ev)}"] += 1
    if original_types["sure"] != original_types["risky"] or (not risky_only and original_types != final_types):
        raise ValueError(f"Only D68 may unbalance the primary {split} B types")
    return {"status": "PASS", "scientific_gate_evidence": False, "original_types": dict(original_types),
            "primary_types": dict(final_types), "primary_ev_signs_by_type": dict(signs),
            "secondary_sure_problems": added}


def coverage_audit(problems,config,issues):
    """Declared design quotas and invariants; no economic-outcome thresholds."""
    from econ_interp.shared.io import canonical
    from econ_interp.stage0.stimuli.generate import validate_constraints
    checks=config.construction_checks
    keys={'gain_sign_balance','probability_bins','payoff_bins','marginal_minima',
          'mixed_domain_counts','afriat_datasets_per_probability',
          'afriat_interior_intersection_per_budget','seu_spread_bins','seu_spread_counts',
          'seu_wording_forms','belief_events_per_batch'}
    if set(checks)!=keys: raise ValueError('Incomplete or unknown full-design construction checks')
    families={p['family'] for p in problems}
    required={'gain','mixed_loss','dominance','preference_reversal','independence_ratio',
              'independence_consequence','transitivity','decoy','afriat','seu','belief'}
    if families!=required: issues.append('Full Step 1a design must include every required family')
    if {p['split'] for p in problems if p['family']=='gain'}!={'pilot','unassigned'}:
        issues.append('Both pilot and unassigned confirmatory gains are required')
    by_stratum=defaultdict(list)
    for p in problems: by_stratum[p['set_id'],p['stratum']].append(p)
    for family in config.families:
        for stratum in family.strata:
            rows=by_stratum[family.set_id,stratum.id]
            if len(rows)!=stratum.quota: issues.append('Unfilled stratum: '+stratum.id)
            for name in stratum.held_fixed:
                if len({canonical(p['params'][name]) for p in rows})>1:
                    issues.append('Controlled-sweep invariant changed: '+stratum.id+'/'+name)
            for p in rows: validate_constraints(stratum.constraints,p['items'])
    details={'gain':{},'afriat':{},'seu':{},'belief_batches':0}
    for split,minimum in checks['marginal_minima'].items():
        rows=[p for p in problems if p['family']=='gain' and p['split']==split]
        signs=Counter((p['relations']['b_type'],(F(p['relations']['ev_gap'])>0)-(F(p['relations']['ev_gap'])<0)) for p in rows)
        if checks['gain_sign_balance'] and (len(signs)!=6 or set(signs.values())!={len(rows)//6}):
            issues.append('Gain B-type × EV-sign quotas are not balanced: '+split)
        histograms={}
        for name,bins,selected in [('a_p',checks['probability_bins'],rows),
                                    ('b_p',checks['probability_bins'],[p for p in rows if p['relations']['b_type']=='risky']),
                                    ('a_hi',checks['payoff_bins'],rows)]:
            counts=[sum(F(str(lo))<=F(str(p['params'][name]))<=F(str(hi)) for p in selected) for lo,hi in bins]
            histograms[name]=counts
            if min(counts,default=0)<minimum: issues.append(f'Gain marginal quota not met: {split}/{name}: {counts}')
        details['gain'][split]={'B_type_EV_sign':{str(k):v for k,v in signs.items()},'marginal_counts':histograms}
    mixed=Counter('loss_only' if all(x<=0 for item in p['items'] for option in item['options'] for _,x in Lottery.from_dict(option).outcomes) else 'mixed'
                  for p in problems if p['family']=='mixed_loss')
    if dict(mixed)!=checks['mixed_domain_counts']: issues.append('Mixed/loss-only coverage mismatch')
    details['mixed_domain_counts']=dict(mixed)
    datasets=defaultdict(list)
    for p in problems:
        if p['family'] in {'afriat','seu'}: datasets[p['family'],p['relations']['dataset_id']].append(p)
    probability_datasets=Counter()
    for (kind,name),rows in datasets.items():
        if kind=='afriat':
            probability_datasets[rows[0]['params']['state_probabilities'][0]]+=1
            intersections=budget_intersections([p['items'][0]['rounded'] for p in rows])
            interior=[r for r in intersections if all(F(x)>0 for x in r['bundle'])]
            covered={i for r in interior for i in r['budgets']}
            if checks['afriat_interior_intersection_per_budget'] and len(covered)!=len(rows):
                issues.append('Rounded Afriat budget lacks interior intersection: '+name)
            details[kind][name]={'budgets':len(rows),'interior_intersections':len(interior),'covered_budgets':len(covered)}
        else:
            order_counts=Counter();spread_counts=[0]*len(checks['seu_spread_bins'])
            for p in rows:
                values=list(map(F,p['items'][0]['rounded']))
                order_counts[tuple(sorted(range(3),key=lambda i:values[i]))]+=1
                spread=max(values)/min(values)
                for i,(lo,hi) in enumerate(checks['seu_spread_bins']):
                    if F(str(lo))<=spread<F(str(hi)) or (i==len(spread_counts)-1 and spread==F(str(hi))): spread_counts[i]+=1
            if sorted(order_counts.values()) != [6,6,7,7,7,7]: issues.append('SEU state-price ordering quota mismatch: '+name)
            if spread_counts != checks['seu_spread_counts']: issues.append('SEU price-spread quota mismatch: '+name)
            forms=checks['seu_wording_forms']
            if set(forms)!=set(map(str,range(len(rows[0]['params']['wording_templates'])))) or Counter(forms.values())!={'stated':2,'omitted':2}:
                issues.append('SEU requires two wordings for each probability form')
            details[kind][name]={'price_order_counts':{str(k):v for k,v in order_counts.items()},'spread_counts':spread_counts}
    if dict(probability_datasets)!={p:checks['afriat_datasets_per_probability'] for p in ['1/2','1/3','2/3']}:
        issues.append('Afriat dataset multiplicity/probability mismatch')
    for p in problems:
        if p['family']=='belief':
            events=p['params']['events']
            if len(events)!=checks['belief_events_per_batch'] or len({tuple(sorted(v)) for v in events.values()})!=len(events):
                issues.append('Belief batch has missing or repeated event sets')
            details['belief_batches']+=1
    return details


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

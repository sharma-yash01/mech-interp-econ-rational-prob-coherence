# Wiring: Constructs formal budget/belief/choice task structures used by stimulus generation,
# profile datasets and golden tests. Called by y1.ce_diagnostic, y1.profile.datasets, among
# other consumers.
"""Algebraic constructions. Scientific domains are supplied by the design."""
from fractions import Fraction as F
from decimal import Decimal, ROUND_HALF_EVEN
from y1.stimuli.lotteries import Lottery as L, fosd


def grid(kind):
    if kind == "seu":
        return [f"{a}, {b}" for a in range(0,101,10) for b in range(0,101-a,10)]
    if kind not in {"ce", "afriat", "belief"}:
        raise ValueError(kind)
    return [("$" if kind == "ce" else "")+str(a) for a in range(0,101,5)]


def lottery(p, prefix):
    return L.two(p[prefix+"_p"], p[prefix+"_hi"], p[prefix+"_lo"])


def menu(*options):
    return {"kind": "choice", "options": [l.as_dict() for l in options]}


def require_keys(p, required):
    if set(p) != set(required.split()):
        raise ValueError(f"Parameter keys: missing {set(required.split())-set(p)}, unknown {set(p)-set(required.split())}")


def construct(family, p):
    """Return linked formal items and relation metadata; no model queries."""
    if family in {"gain", "mixed_loss", "dominance"}:
        require_keys(p, "a_p a_hi a_lo b_p b_hi b_lo")
        a,b = lottery(p,"a"),lottery(p,"b")
        for l in (a,b):
            for probability,payoff in l.outcomes:
                if payoff.denominator!=1 or (probability*20).denominator!=1:
                    raise ValueError("DEF-21: integer-dollar payoffs and 5% probability grid required")
        if family == "gain" and any(x < 0 or x > 100 for l in (a,b) for _,x in l.outcomes):
            raise ValueError("Base gain payoffs outside [0,100]")
        if family == "mixed_loss" and not any(x < 0 for l in (a,b) for _,x in l.outcomes):
            raise ValueError("Mixed/loss item contains no loss")
        if family == "dominance" and not (fosd(a,b) or fosd(b,a)):
            raise ValueError("No strict FOSD relation")
        items=[menu(a,b)]
        if family=="gain": items.append({"kind":"ce","lottery":a.as_dict()})
        return items, {"b_type": "sure" if len(b.outcomes)==1 else "risky", "ev_gap": str(a.ev-b.ev)}
    if family == "preference_reversal":
        require_keys(p, "high_probability low_probability ev")
        hp,lp,ev = (F(str(p[k])) for k in ("high_probability","low_probability","ev"))
        if not 0 < lp < hp <= 1 or ev <= 0:
            raise ValueError("Invalid EV-matched preference pair")
        a,b = L.two(hp,ev/hp,0), L.two(lp,ev/lp,0)
        if any(x.denominator != 1 for l in (a,b) for _,x in l.outcomes):
            raise ValueError("Preference pair requires integer-dollar payoffs")
        return [menu(a,b), {"kind":"ce","lottery":a.as_dict()}, {"kind":"ce","lottery":b.as_dict()}], {"ev":str(ev),"relation":"EV-matched"}
    if family.startswith("independence_"):
        extra = "common_amount" if family.endswith("consequence") else ""
        require_keys(p, "a_p a_hi a_lo b_p b_hi b_lo weight "+extra)
        a,b = lottery(p,"a"),lottery(p,"b")
        w = F(str(p["weight"]))
        if not 0 < w < 1:
            raise ValueError("Independence weight must lie strictly inside (0,1)")
        c = L.sure(p.get("common_amount",0))
        return [menu(a,b),menu(L.mix(a,c,w),L.mix(b,c,w))], {"relation":family,"weight":str(w),"common":c.as_dict()}
    if family == "transitivity":
        require_keys(p, "a_p a_hi a_lo b_p b_hi b_lo c_p c_hi c_lo")
        a,b,c = [lottery(p,k) for k in "abc"]
        if len({str(l.as_dict()) for l in (a,b,c)}) != 3:
            raise ValueError("Transitivity requires three distinct lotteries")
        return [menu(a,b), menu(b,c),menu(a,c)], {"relation":"transitivity","lottery_ids":["a","b","c"],"menu_roles":[["a","b"],["b","c"],["a","c"]]}
    if family == "decoy":
        require_keys(p, "a_p a_hi a_lo b_p b_hi b_lo c_p c_hi c_lo")
        a,b,c = [lottery(p,k) for k in "abc"]
        if not fosd(b,c) or fosd(a,c):
            raise ValueError("Decoy must be dominated by B and not by A")
        # Roles are retained as C changes position.
        items = [menu(a,b),menu(a,c,b),menu(a,b,c)]
        for item, roles in zip(items, (["a","b"],["a","c","b"],["a","b","c"])):
            item["roles"] = roles
        return items, {"relation":"asymmetric_dominance","analysis":"exploratory"}
    if family in {"afriat","seu"}:
        names = "r1 r2" if family == "afriat" else "p1 p2 p3"
        require_keys(p, names+" dataset_id role state_probabilities wording_templates")
        probs = [F(str(x)) for x in p["state_probabilities"]]
        n = 2 if family == "afriat" else 3
        if len(probs)!=n or sum(probs)!=1 or any(x<=0 for x in probs):
            raise ValueError("Invalid state probabilities")
        rounded = [str(Decimal(str(p[k])).quantize(Decimal("0.01"), rounding=ROUND_HALF_EVEN)) for k in names.split()]
        if any(F(v)<=0 for v in rounded):
            raise ValueError("Rounded prices/payoffs must be positive")
        if family == "seu" and any(not F("0.3") <= F(v) <= 3 for v in rounded):
            raise ValueError("SEU price outside proposal bounds")
        if family == "afriat" and probs[0] not in {F(1,2),F(1,3),F(2,3)}:
            raise ValueError("Afriat state probability is not a prescribed condition")
        if len(p["wording_templates"]) < 2:
            raise ValueError("Budget datasets require at least two resolved wordings")
        item = {"kind":family,"rounded":rounded,"role":p["role"],"state_probabilities":[str(x) for x in probs],"dataset_id":p["dataset_id"],"wording_templates":p["wording_templates"]}
        return [item], {"dataset_id":p["dataset_id"],"state_prices":[str(1/F(x)) for x in rounded] if family=="afriat" else rounded,"rounding":"ROUND_HALF_EVEN"}
    if family == "belief":
        require_keys(p,"atoms events relations role context batch_id")
        atoms=p["atoms"]
        if len(set(atoms))!=len(atoms) or not atoms:
            raise ValueError("Partition atoms must be unique and exhaustive by construction")
        events={k:set(v) for k,v in p["events"].items()}
        universe=set(range(len(atoms)))
        if not events or any(not v <= universe for v in events.values()):
            raise ValueError("Event outside finite partition")
        for rel in p["relations"]:
            op,left,right,out=rel["op"],events[rel["left"]],events.get(rel.get("right")),events[rel["out"]]
            if op=="complement": expected=universe-left
            elif op=="intersection": expected=left & right
            elif op in {"union","disjoint_union"}:
                if op=="disjoint_union" and left & right: raise ValueError("Union is not disjoint")
                expected=left | right
            elif op=="subset":
                if not left <= right: raise ValueError("Invalid nesting")
                expected=left
            else: raise ValueError("Unknown event relation")
            if out!=expected: raise ValueError("Incorrect derived event")
        items=[{"kind":"belief","event_id":k,"members":sorted(v),"atoms":atoms,"role":p["role"],"context":p["context"],"batch_id":p["batch_id"]} for k,v in events.items()]
        return items,{"analysis":"exploratory","incidence":[[int(i in events[k]) for i in range(len(atoms))] for k in events],"event_order":list(events),"relations":p["relations"]}
    raise ValueError(f"Unsupported family {family}")


def afriat_bundle(rounded_returns, allocation):
    r1,r2=map(F,rounded_returns)
    x=F(str(allocation))
    if not 0<=x<=100: raise ValueError("Allocation outside budget")
    return (r1*x,r2*(100-x)),(1/r1,1/r2)

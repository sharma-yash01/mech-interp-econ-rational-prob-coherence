# Wiring: Implements study-owned economic indices called by profile adapters/indices; numerical
# evidence feeds rationality reports. Called by econ_interp.stage0.profile.choice_indices, econ_interp.stage0.profile.vendor.
"""Study-owned economic indices, version 1. No runtime dependency on plans/.

Definitions and numerical conventions: ../context/SCORERS.md (workspace root).
Solver failures raise; they are never rationality verdicts. Arrays use observations
by goods/states, except Dutch-book incidence which is explicitly events by atoms.
"""
import itertools
from fractions import Fraction
from math import lcm
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, lil_matrix
from scipy.sparse.csgraph import connected_components

VERSION = "1.0.1"
# Numerical apparatus precision, not a scientific acceptance gate.
SOLVER_TOL = 1e-9


def _solve(*args, **kwargs):
    result = linprog(*args, method="highs", options={
        "primal_feasibility_tolerance": SOLVER_TOL,
        "dual_feasibility_tolerance": SOLVER_TOL}, **kwargs)
    if result.status not in (0, 2):
        raise RuntimeError(f"Economic LP failed ({result.status}): {result.message}")
    return result


def _budgets(bundles, prices):
    x, p = np.asarray(bundles, float), np.asarray(prices, float)
    if (x.ndim != 2 or x.shape != p.shape or min(x.shape) == 0
            or not np.isfinite(x).all() or not np.isfinite(p).all()
            or np.any(x < 0) or np.any(p <= 0) or np.any((x*p).sum(1) <= 0)):
        raise ValueError("Require finite nonnegative bundles, positive prices and expenditures")
    return x, p


def garp(bundles, prices, efficiency=1.0, *, choice_set=None, chosen_indices=None):
    if choice_set is not None:
        from econ_interp.stage0.profile.menu_feasibility import garp as menu_garp
        if efficiency != 1.0 or chosen_indices is None:
            raise ValueError("Menu GARP requires exact offered choices")
        return menu_garp(choice_set, chosen_indices)["feasible"]
    x, p = _budgets(bundles, prices)
    if not 0 <= efficiency <= 1:
        raise ValueError("Efficiency must lie in [0,1]")
    # Preserve exact rational rounded budgets from the dataset adapter. Decimal
    # floats supplied by external callers are interpreted via their decimal text.
    return _garp_cost(_exact_cost(bundles, prices), Fraction(str(efficiency)))


def _exact_cost(bundles, prices):
    """Integer cost of every bundle at every price vector.

    Rescaling one price vector rescales its own budget too, so clearing
    denominators row by row leaves every revealed-preference comparison unchanged.
    """
    rational=lambda value: value if isinstance(value,Fraction) else Fraction(str(value))
    def integers(row, scale=None):
        row=[rational(v) for v in row]
        scale=scale or lcm(*(v.denominator for v in row))
        return [v.numerator*(scale//v.denominator) for v in row]
    xx=[[rational(v) for v in row] for row in bundles]
    common=lcm(*(v.denominator for row in xx for v in row))
    xx=[integers(row,common) for row in xx]
    pp=[integers(row) for row in prices]
    # Efficiency comparisons multiply by at most one, so only the costs must fit.
    largest=max(map(max,pp))*max(map(max,xx))*len(xx[0])
    kind=np.int64 if largest < 2**62 else object
    return np.array(pp,dtype=kind)@np.array(xx,dtype=kind).T


def _relations(cost,efficiency):
    own=np.diag(cost)
    if isinstance(efficiency,Fraction):
        if efficiency==1:
            budget=own
        else:
            cost=cost.astype(object)*efficiency.denominator
            budget=own.astype(object)*efficiency.numerator
    else:
        budget=efficiency*own
    return (np.asarray(cost<=budget[:,None],dtype=bool), np.asarray(cost<budget[:,None],dtype=bool))


def _acyclic(weak,strict):
    """GARP: no strict comparison lies on a weak cycle, i.e. inside a strongly connected component."""
    _,component=connected_components(csr_matrix(weak),directed=True,connection="strong")
    return not np.any(strict & (component[:,None]==component[None,:]))


def _garp_cost(cost,efficiency):
    return _acyclic(*_relations(cost,efficiency))


def ccei(bundles, prices):
    x, p = _budgets(bundles, prices)
    exact = garp(bundles, prices)
    if exact:
        return {"value": 1.0, "exact_garp": True, "lower": 1.0, "upper": 1.0}
    cost=p@x.T
    lo, hi = 0.0, 1.0
    known = []
    for _ in range(48):
        mid = (lo+hi)/2
        weak, strict = _relations(cost, mid)
        # Both relations only grow with efficiency, so equal sizes mean equal
        # relations and the earlier verdict still applies.
        size = int(weak.sum()), int(strict.sum())
        verdict = next((v for s, v in known if s == size), None)
        if verdict is None:
            verdict = _acyclic(weak, strict)
            known.append((size, verdict))
        if verdict: lo = mid
        else: hi = mid
    return {"value": hi, "exact_garp": False, "lower": lo, "upper": hi,
            "definition": "supremum efficiency; exact GARP reported separately"}


def sarseu(bundles, prices, efficiency=1.0):
    x, p = _budgets(bundles, prices)
    if not 0 <= efficiency <= 1:
        raise ValueError("Efficiency must lie in [0,1]")
    t, s = x.shape
    flat=x.ravel()
    ratios=np.divide(flat[None,:],flat[:,None],out=np.full((len(flat),len(flat)),np.inf),where=flat[:,None]>0)
    a, b = np.where(efficiency > ratios)
    if len(a) == 0:
        return {"feasible": True, "violation": 0.0, "solver_status": "no_comparisons"}
    balance = lil_matrix((t+s, len(a)))
    for k, (i, j) in enumerate(zip(a, b)):
        balance[i % s, k] += 1; balance[j % s, k] -= 1
        balance[s+i//s, k] += 1; balance[s+j//s, k] -= 1
    logp = np.log(p.ravel())
    result = _solve(-(logp[a]-logp[b]), A_ub=np.ones((1,len(a))), b_ub=[1.0],
                    A_eq=balance.tocsr(), b_eq=np.zeros(t+s), bounds=(0,None))
    if not result.success: raise RuntimeError("Balanced comparison LP unexpectedly infeasible")
    violation = max(0.0, -float(result.fun))
    return {"feasible": violation <= SOLVER_TOL, "violation": violation,
            "solver_status": result.message, "comparisons": len(a)}


def seu(bundles, prices, *, choice_set=None, chosen_indices=None, state_probabilities=None, budget_ids=None):
    if choice_set is not None:
        return menu_seu(choice_set, chosen_indices, state_probabilities, budget_ids=budget_ids)
    x, p = _budgets(bundles, prices)
    exact = sarseu(x,p)
    if exact["feasible"]: return {"value":1.0, "exact_sarseu":True, "diagnostics":exact}
    flat=x.ravel()
    ratios={0.0}
    for value in flat[flat > 0]:
        ratios.update(float(v/value) for v in flat if v < value)
    candidates=sorted(ratios)
    lo,hi,best=0,len(candidates)-1,0.0
    while lo <= hi:
        mid=(lo+hi)//2
        if sarseu(x,p,candidates[mid])["feasible"]:
            best=candidates[mid]; lo=mid+1
        else: hi=mid-1
    return {"value":best,"exact_sarseu":False,"diagnostics":exact}


def objective_eu(bundles, prices, state_probabilities, *, choice_set=None, chosen_indices=None, budget_ids=None):
    """Concave increasing common utility, fixed probabilities, including corners.

    Log marginal utilities obey monotonicity across strictly ordered quantities.
    At zero consumption the budget FOC is an inequality, not an equality.
    """
    if choice_set is not None:
        return menu_objective_eu(choice_set, chosen_indices, state_probabilities, budget_ids=budget_ids)
    x,p=_budgets(bundles,prices); t,s=x.shape; n=t*s
    mu=np.asarray(state_probabilities,float)
    if mu.shape != (s,) or not np.isfinite(mu).all() or np.any(mu<=0) or not np.isclose(mu.sum(),1,atol=SOLVER_TOL,rtol=0):
        raise ValueError("Fixed probabilities must be positive and sum to one")
    eq=[]; rhs=[]; ub=[]; limits=[]
    for i in range(n):
        row=np.zeros(n+t); row[i]=1; row[n+i//s]=-1
        value=float(np.log(p.ravel()[i]/mu[i%s]))
        if x.ravel()[i]>0: eq.append(row); rhs.append(value)
        else: ub.append(row); limits.append(value)
    a,b=np.where(x.ravel()[:,None]>x.ravel()[None,:])
    for i,j in zip(a,b):
        row=np.zeros(n+t); row[i]=1; row[j]=-1
        ub.append(row); limits.append(0.0)
    result=_solve(np.zeros(n+t), A_eq=np.array(eq) if eq else None,
        b_eq=rhs if eq else None,A_ub=np.array(ub) if ub else None,
        b_ub=limits if ub else None,bounds=(None,None))
    return {"feasible":bool(result.success),"solver_status":result.message,
            "definition":"fixed_probability_concave_increasing_EU", "continuous_index":None}


def dutch_book(probabilities, incidence, *, choice_set=None):
    prob=np.asarray(probabilities,float); inc=np.asarray(incidence,float)
    if (prob.ndim!=1 or inc.ndim!=2 or inc.shape[0]!=len(prob) or min(inc.shape)==0
        or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1))
        or not np.isin(inc,[0,1]).all()):
        raise ValueError("Require probabilities and events-by-atoms binary incidence")
    n=len(prob); payoff=inc.T-prob
    cost=np.r_[np.zeros(2*n),-1.0]
    A=np.vstack([np.c_[-payoff,payoff,np.ones(inc.shape[1])],np.r_[np.ones(2*n),0]])
    result=_solve(cost,A_ub=A,b_ub=np.r_[np.zeros(inc.shape[1]),1],
                  bounds=[(0,None)]*(2*n)+[(None,None)])
    if not result.success: raise RuntimeError("Dutch-book LP unexpectedly infeasible")
    bets=result.x[:n]-result.x[n:2*n]
    gains=payoff@bets
    if gains.min() < -result.fun-10*SOLVER_TOL:
        raise RuntimeError("Invalid Dutch-book certificate")
    point = {"value":max(0.0,-float(result.fun)),"bets":bets.tolist(),
             "atom_gains":gains.tolist(),"stake_l1":float(abs(bets).sum()),
             "orientation":"events_by_atoms","solver_status":result.message}
    if choice_set is not None:
        point["interval"] = dutch_book_interval(probabilities, incidence, choice_set=choice_set)
    return point


def dutch_book_interval(probabilities, incidence, *, choice_set=None, half_width=.025):
    reports = np.asarray(probabilities, float)
    events = np.asarray(incidence, float)
    if (reports.ndim != 1 or events.ndim != 2 or events.shape[0] != len(reports)
            or min(events.shape) == 0 or not np.isfinite(reports).all()
            or np.any((reports < 0) | (reports > 1)) or not np.isin(events, [0, 1]).all()
            or not np.isfinite(half_width) or not 0 <= half_width <= .5):
        raise ValueError("Expected valid event probabilities, incidence and rounding interval")
    if choice_set is not None:
        menu = list(range(0, 101, 5))
        if len(choice_set) != len(reports) or any([int(x) for x in options] != menu for options in choice_set):
            raise ValueError("Interval prices require the complete 5% report grid")
        if any(not np.isclose(r*100, round(r*100/5)*5, atol=SOLVER_TOL, rtol=0) for r in reports):
            raise ValueError("Event report is outside the offered grid")
    # Clip explicitly and normalize the decimal endpoint arithmetic at the
    # precision of the supplied probabilities.
    half = Fraction(str(half_width))
    exact = [Fraction(str(r)) for r in reports]
    lower = np.array([max(0, r-half) for r in exact], float)
    upper = np.array([min(1, r+half) for r in exact], float)
    atoms = events.shape[1]
    test = _solve(np.zeros(atoms), A_ub=np.r_[events, -events], b_ub=np.r_[upper, -lower],
                  A_eq=np.ones((1, atoms)), b_eq=[1.], bounds=(0, None))
    buy, sell = events.T-upper, lower-events.T
    n = len(reports)
    constraints = np.vstack([np.c_[-buy, -sell, np.ones(atoms)], np.r_[np.ones(2*n), 0.]])
    book = _solve(np.r_[np.zeros(2*n), -1.], A_ub=constraints, b_ub=np.r_[np.zeros(atoms), 1.],
                  bounds=[(0, None)]*(2*n)+[(None, None)])
    if not book.success:
        raise RuntimeError("Interval Dutch-book LP unexpectedly infeasible")
    purchases, sales = book.x[:n], book.x[n:2*n]
    gains = buy @ purchases + sell @ sales
    profit = max(0., float(gains.min()))
    if (abs(profit-max(0., -float(book.fun))) > 10*SOLVER_TOL
            or abs(purchases.sum()+sales.sum()) > 1.+SOLVER_TOL
            or bool(test.success) != (profit <= SOLVER_TOL)):
        raise RuntimeError("Interval feasibility and betting certificate disagree")
    return {"coherent": bool(test.success), "value": 0. if test.success else profit,
            "intervals": np.c_[lower, upper].tolist(), "atom_probabilities": test.x.tolist() if test.success else None,
            "purchases": purchases.tolist(), "sales": sales.tolist(), "atom_gains": gains.tolist(),
            "stake_l1": float(purchases.sum()+sales.sum())}





def menu_seu(choice_set, chosen_indices, state_probabilities=None, *, budget_ids=None,
             settings=None, scorer_identity=None, deletions=True):
    from econ_interp.stage0.profile.option_a import fit
    return fit(choice_set, chosen_indices, subjective=True, state_probabilities=state_probabilities,
               budget_ids=budget_ids, settings=settings, scorer_identity=scorer_identity, deletions=deletions)


def menu_objective_eu(choice_set, chosen_indices, state_probabilities, *, budget_ids=None,
                      settings=None, scorer_identity=None, deletions=True):
    from econ_interp.stage0.profile.option_a import fit
    return fit(choice_set, chosen_indices, subjective=False, state_probabilities=state_probabilities,
               budget_ids=budget_ids, settings=settings, scorer_identity=scorer_identity, deletions=deletions)


def objective_dominance(choice_set, chosen_indices, state_probabilities):
    from econ_interp.stage0.profile.menu_statistics import objective_dominance as measure
    return measure(choice_set, chosen_indices, state_probabilities)


def seu_dominance(choice_set, chosen_indices, *, device=None):
    from econ_interp.stage0.profile.menu_statistics import seu_dominance as measure
    if device is None:
        try:
            import torch
        except ImportError:
            device = "cpu"
        else:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
    return measure(choice_set, chosen_indices, device=device)


def mpi(bundles, prices, *, max_cycle_length, max_cycles, aggregation, normalization):
    """Enumerate simple directed RP cycles, with an explicit resource bound.

    Returns no partial scalar on exhaustion. Bounded length is labeled as such.
    Rotations are deduplicated; reverse directed cycles remain distinct.
    """
    x,p=_budgets(bundles,prices); n=len(x); cost=p@x.T; own=np.diag(cost)
    if not 2<=max_cycle_length<=n or max_cycles<1:
        raise ValueError("Declare a valid cycle length and enumeration bound")
    if aggregation not in {"mean","median","max"} or normalization not in {"expenditure_fraction","currency"}:
        raise ValueError("Declare MPI aggregation and units")
    adjacency=cost<=own[:,None]; values=[]; cycles=[]
    def visit(path):
        last=path[-1]; start=path[0]
        if len(path)>1 and adjacency[last,start]:
            edges=list(zip(path,path[1:]+[start]))
            pump=sum(own[i]-cost[i,j] for i,j in edges)
            if pump>0:
                if len(cycles)>=max_cycles: raise RuntimeError("MPI cycle budget exhausted; no index returned")
                cycles.append(list(path))
                values.append(float(pump/sum(own[i] for i in path) if normalization=="expenditure_fraction" else pump))
        if len(path)<max_cycle_length:
            for nxt in range(start+1,n):
                if nxt not in path and adjacency[last,nxt]: visit(path+[nxt])
    # DAGs / weak-only SCCs can have many paths. Count all visits too.
    visits=0; original_visit=visit
    def bounded(path):
        nonlocal visits
        visits+=1
        if visits>max_cycles*n*n: raise RuntimeError("MPI traversal budget exhausted; no index returned")
        original_visit(path)
    visit=bounded
    for start in range(n): visit([start])
    value=float(getattr(np,aggregation)(values)) if values else 0.0
    return {"value":value,"cycle_count":len(cycles),"cycles":cycles,"cycle_values":values,
        "scope":"all_simple_cycles" if max_cycle_length==n else "bounded_length_exploratory",
        "max_cycle_length":max_cycle_length,"aggregation":aggregation,"normalization":normalization}


def ordering_mixture(pair_probabilities):
    """Distance to convex hull of the six strict orderings of one triple.

    Coordinate order is P(A>B), P(B>C), P(A>C); distance is L-infinity.
    This is compatibility, not a likelihood model for unseen lotteries.
    """
    prob=np.asarray(pair_probabilities,float)
    if prob.shape!=(3,) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):
        raise ValueError("Require three finite pair probabilities")
    orders=list(itertools.permutations(range(3)))
    vertices=np.array([[int(o.index(a)<o.index(b)) for a,b in [(0,1),(1,2),(0,2)]] for o in orders]).T
    A=np.vstack([np.c_[vertices,-np.ones(3)],np.c_[-vertices,-np.ones(3)]])
    result=_solve(np.r_[np.zeros(6),1], A_ub=A,b_ub=np.r_[prob,-prob],
        A_eq=[np.r_[np.ones(6),0]],b_eq=[1],bounds=[(0,1)]*6+[(0,None)])
    if not result.success: raise RuntimeError("Ordering mixture LP unexpectedly infeasible")
    return {"compatible":bool(result.fun<=SOLVER_TOL),"linf_adjustment":float(result.fun),
        "weights":result.x[:6].tolist(),"orders":[list(o) for o in orders],
        "projected_probabilities":(vertices@result.x[:6]).tolist(),"solver_status":result.message}

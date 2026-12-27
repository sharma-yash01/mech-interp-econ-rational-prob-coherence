"""Descriptive recovery from budget choices, with grouped out-of-fold evaluation."""
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import wrightomega
from econ_interp.shared.io import digest
from econ_interp.stage0.behavior.choice_models import tk
from econ_interp.stage0.profile.datasets import attempt, distribution, payload
from econ_interp.stage0.profile.menu_feasibility import budget_menus


FAMILIES = {"crra": ("alpha",), "cara": ("cara",), "expo_power": ("alpha", "cara"),
            "gul": ("alpha", "beta"), "rdu": ("alpha", "gamma")}


def _value(x, p, family, params):
    if family == "cara":
        rate = params["cara"]
        utility = -np.expm1(-rate*x)/rate if rate else x
    else:
        alpha = params["alpha"]
        utility = np.power(x, alpha)/alpha
        if family == "expo_power":
            rate = params["cara"]
            utility = -np.expm1(-rate*utility)/rate if rate else utility
    if family == "gul":
        beta = params["beta"]
        order = np.argsort(utility)
        u, w = utility[order], p[order]
        adjusted = (p @ utility + beta*np.r_[0., np.cumsum(u*w)]) / (1 + beta*np.r_[0., np.cumsum(w)])
        for split, value in enumerate(adjusted):
            if (split == 0 or u[split-1] <= value) and (split == len(u) or value <= u[split]):
                return float(value)
        return float(adjusted[np.argmin(abs(adjusted - u.min()))])
    if family == "rdu":
        ordered = np.argsort(-utility)
        cumulative = np.r_[0., np.clip(np.cumsum(p[ordered]), 0, 1)]
        weights = np.diff([tk(q, params["gamma"]) for q in cumulative])
        return float(weights @ utility[ordered])
    return float(p @ utility)



def _eu_demand(prices, p, alpha, rate):
    """Inverse marginal utility on normalized payouts."""
    if rate == 0 and alpha == 1:
        return None
    log_ratio = np.log(p/prices)

    def demand(log_lambda):
        log_marginal = log_lambda - log_ratio
        if alpha == 1:
            return np.maximum(-log_marginal/rate, 0.)
        if rate == 0:
            return np.exp(np.clip(log_marginal/(alpha-1), -745, 700))
        log_scaled = np.log(rate/(1-alpha)) - alpha*log_marginal/(1-alpha)
        power = (1-alpha)/rate * wrightomega(log_scaled)
        return np.power(power, 1/alpha)

    return demand


def _solve_demand(prices, p, family, params, target=None):
    alpha = 1. if family == "cara" else params["alpha"]
    rate = params.get("cara", 0.)
    demand = _eu_demand(prices, p, alpha, rate)
    if demand is None:
        i = int((p/prices).argmax())
        optimum = np.eye(len(prices))[i]
        return optimum if target is None else target / (p[i]/prices[i])
    if target is not None and target <= 0:
        return 0.

    def constraint(log_lambda):
        x = demand(log_lambda)
        if target is None:
            return prices @ x - 1.
        return _value(x, p, family, params) - target

    high = float(np.log(p/prices).max()) + 40.
    low = high - 80.
    while constraint(low) < 0 and low > -1000.:
        low -= 80.
    solution = brentq(constraint, low, high, xtol=1e-12)
    spend = prices*demand(solution)
    return spend if target is None else float(spend.sum())


def _best(shares, prices, p, family, params, settings):
    value_at = lambda spend: _value(np.maximum(spend, 0)/prices, p, family, params)

    if family in {"crra", "cara", "expo_power"}:
        best = _solve_demand(prices, p, family, params)
        return best, value_at(best), True
    if len(prices) == 2:
        equal = prices[0]/prices.sum()
        regions = ((0., equal), (equal, 1.)) if family == "rdu" else ((0., 1.),)
        candidates = [0., equal, 1.]
        for region in regions:
            result = minimize_scalar(lambda x: -value_at(np.array([x, 1-x])),
                                     bounds=region, method="bounded",
                                     options={"xatol": settings["tolerance"]})
            if not result.success:
                return np.array([result.x, 1-result.x]), -result.fun, False
            candidates.append(float(result.x))
        share = max(candidates, key=lambda x: value_at(np.array([x, 1-x])))
        best = np.array([share, 1-share])
        return best, value_at(best), True

    scores = [value_at(row) for row in shares]
    best = shares[int(np.argmax(scores))]
    best_value = value_at(best)
    successful = False
    starts = [best, np.full(len(p), 1/len(p))]
    if family in {"rdu", "gul"}:
        starts.extend(np.eye(len(p)))
    for start in starts:
        result = minimize(lambda x: -value_at(x), start, bounds=[(0., 1.)]*len(p),
                          constraints={"type": "eq", "fun": lambda x: x.sum()-1}, method="SLSQP",
                          options={"maxiter": settings["inner_maxiter"], "ftol": settings["tolerance"]})
        if result.success and abs(result.x.sum()-1) <= settings["tolerance"]:
            successful = True
            candidate = result.x/result.x.sum()
            if value_at(candidate) > best_value:
                best, best_value = candidate, value_at(candidate)
    return best, best_value, successful


def _budget_row(row, offered, prices):
    expenditures = np.asarray(offered, float) * prices
    budget = expenditures[0].sum()
    if not budget > 0 or not np.allclose(expenditures.sum(1), budget):
        raise ValueError("Fit requires intact full-expenditure menus")
    p = np.asarray([float(Fraction(value)) for value in row["formal"]["state_probabilities"]])
    return (row["id"], row["problem_id"], prices, expenditures/budget, budget, p, int(distribution(row).argmax()))


def _predict(item, family, params, belief, settings, *, price_shares_only=False):
    identity, problem, prices, offered, budget, stated, index = item
    p = stated if belief is None else belief
    chosen = offered[index]
    continuous, optimum, resolved = _best(offered, prices, p, family, params, settings)
    if price_shares_only:
        return continuous - chosen
    values = [_value(share/prices, p, family, params) for share in offered]
    best_index = int(np.argmax(values))
    utility = values[index]
    tolerance = settings["tolerance"]
    if family in {"crra", "gul", "rdu"} and optimum > 0:
        cost = (utility / optimum)**(1/params["alpha"])
    else:
        try:
            cost = _solve_demand(prices, p, family, params, target=utility)
        except ValueError:
            resolved, cost = False, None
    cost = float(np.clip(cost, 0, 1)) if resolved else None
    step = 5 if len(prices) == 2 else 10
    return {"id": identity, "budget_id": problem, "continuous_optimum": (continuous*budget/prices).tolist(),
            "best_offered": (offered[best_index]*budget/prices).tolist(), "chosen": (chosen*budget/prices).tolist(),
            "continuous_to_offered_steps": float(np.abs(continuous-offered[best_index]).sum()*budget/(2*step)),
            "offered_to_chosen_steps": float(np.abs(offered[best_index]-chosen).sum()*budget/(2*step)),
            "continuous_to_chosen_steps": float(np.abs(continuous-chosen).sum()*budget/(2*step)),
            "expenditure_shortfall": None if cost is None else 1-cost,
            "optimal_offer_agreement": abs(utility-values[best_index]) <= tolerance, "resolved": resolved}


def fit_budget_utilities(rows, settings, *, seed, stated):
    if not rows or any(r["split"] not in {"profile", "fixture"} for r in rows):
        raise ValueError("Budget fits require eligible profile rows")
    menus = budget_menus(rows)
    prices = np.asarray(payload(rows, [0]*len(rows))["prices"], float)
    items = [_budget_row(row, menu, price) for row, menu, price in zip(rows, menus, prices)]
    problems = sorted({item[1] for item in items})
    if settings["folds"] != 5 or len(problems) < 5:
        raise ValueError("Five folds require at least five distinct budgets")
    rng = np.random.default_rng(seed)
    rng.shuffle(problems)
    fold_by_id = {problem: i % 5 for i, problem in enumerate(problems)}
    results = {}
    for family, names in FAMILIES.items():
        bounds = [settings["bounds"][name] for name in names]
        if not stated:
            bounds += [(-8., 8.)]*(prices.shape[1]-1)

        def unpack(values):
            if stated:
                return dict(zip(names, values)), None
            logits = np.r_[values[len(names):], 0.]
            weights = np.exp(logits-logits.max())
            return dict(zip(names, values)), weights/weights.sum()

        def fit(train, share_loss):
            def objective(values):
                params, belief = unpack(values)
                predictions = [_predict(row, family, params, belief, settings, price_shares_only=share_loss) for row in train]
                if share_loss:
                    return float(np.mean(np.square(predictions)))
                return float(np.mean([r["expenditure_shortfall"] if r["resolved"] else 1. for r in predictions]))

            starts = [np.asarray([(lo+hi)/2 for lo, hi in bounds])]
            starts.extend(np.asarray([rng.uniform(lo, hi) for lo, hi in bounds]) for _ in range(settings["starts"]-1))
            attempts = [minimize(objective, start, bounds=bounds, method="Powell",
                                 options={"maxiter": settings["maxiter"], "ftol": settings["tolerance"],
                                          "xtol": settings["tolerance"]}) for start in starts]
            valid = [r for r in attempts if np.isfinite(r.fun)]
            if not valid:
                raise ValueError("No finite descriptive budget fit")
            best = min(valid, key=lambda r: (float(r.fun), not r.success))
            params, belief = unpack(best.x)
            return params, belief, float(best.fun), bool(best.success)

        folds, predictions = [], []
        for fold in range(5):
            training = [row for row in items if fold_by_id[row[1]] != fold]
            held = [row for row in items if fold_by_id[row[1]] == fold]
            fit_info = {"fold": fold, "training_budget_ids": sorted({row[1] for row in training}),
                        "held_budget_ids": sorted({row[1] for row in held})}
            for name, share_loss in (("money_metric", False), ("share_nlls", True)):
                params, belief, loss, converged = fit(training, share_loss)
                fit_info[name] = {"parameters": params, "belief": None if belief is None else belief.tolist(),
                                  "training_loss": loss, "converged": converged}
                if share_loss:
                    residuals = [_predict(row, family, params, belief, settings, price_shares_only=True) for row in held]
                    fit_info[name]["held_out_share_mse"] = float(np.mean(np.square(residuals)))
                else:
                    predictions.extend({**_predict(row, family, params, belief, settings), "fold": fold} for row in held)
            folds.append(fit_info)
        complete = [row["expenditure_shortfall"] for row in predictions if row["resolved"]]
        results[family] = {"folds": folds, "predictions": predictions, "unresolved_count": len(predictions)-len(complete),
                           "held_out_shortfall_mean": float(np.mean(complete)) if complete else None}
    return results


def _fit_instrument(instrument, rows, settings, seed, store):
    identifier = "exploratory-budget-fit-" + digest(instrument)
    if store is not None:
        saved = store.get(identifier)
        if saved is not None:
            return saved
    result = attempt(fit_budget_utilities, (rows, settings), {
        "seed": int(digest([seed, instrument])[:16], 16),
        "stated": instrument[-1] != "omitted",
    })
    row = {"id": identifier, "analysis": "exploratory", "advisory": True}
    if "error" in result:
        return {**row, "status": "INCOMPLETE", "reason": result["error"]}
    row.update(instrument=list(instrument), fits=result["value"])
    # Save in the worker so an earlier slow task cannot hold this result in memory.
    if store is not None:
        store.put(identifier, row)
    return row


def fit_budget_instruments(grouped, admission, settings, *, seed, workers, store=None):
    from collections import defaultdict
    from econ_interp.stage0.profile.synthetic import parallel

    instruments = defaultdict(list)
    for (kind, dataset, role, arm, form), items in grouped.items():
        if kind in {"afriat", "seu"} and admission[kind]:
            instruments[(kind, role, arm, form)].extend(items)
    tasks = [(instrument, items, settings, seed, store) for instrument, items in sorted(instruments.items())]
    return parallel(_fit_instrument, tasks, workers)

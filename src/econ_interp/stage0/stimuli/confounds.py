# Wiring: Audits declared stimulus confounds for Stage 0 pair construction and preregistration
# review. Called by econ_interp.stage0.runner.
"""Behavior-independent confound audits on declared dissociation features."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class UndefinedAudit(ValueError):
    """The declared cross-validated audit cannot be computed on this item set."""


def unique_items(rows):
    first = {}
    for row in rows:
        first.setdefault((row["problem_id"], row["item_index"]), row)
    return first


def _design_only(rows):
    if any(r.get("split") == "test" or "observed_probability" in r or "observed_gap" in r for r in rows):
        raise ValueError("Confound audit requires development design rows without observed model outcomes")


def audit(rows, gates, *, nuisance_columns, cue_columns, folds, logistic_parameters,
          branch="utility", reporting_tiers=None):
    _design_only(rows)
    if branch not in {"utility", "ev"}:
        raise ValueError("Unknown confound target branch")
    target = np.asarray([r[branch] > 0 for r in rows], int)
    groups = [r["cluster_id"] for r in rows]
    if len(set(target)) != 2:
        raise UndefinedAudit("Dissociation set needs both preference directions")
    all_columns = list(dict.fromkeys(cue_columns+nuisance_columns))
    X = np.asarray([[r["features"][c] for c in all_columns] for r in rows], float)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite nuisance features")
    if len(set(groups)) < folds:
        raise UndefinedAudit("Dissociation set needs enough clusters for grouped folds")
    splitter = list(GroupKFold(n_splits=folds).split(X, target, groups))
    results = {}
    for name, columns in [(c, [c]) for c in cue_columns]+[("joint", nuisance_columns)]:
        features = X[:, [all_columns.index(c) for c in columns]]
        predicted = np.empty(len(rows))
        for train, validation in splitter:
            if len(set(target[train])) != 2:
                raise UndefinedAudit("A confound training fold contains only one preference class")
            model = make_pipeline(StandardScaler(), LogisticRegression(**logistic_parameters))
            model.fit(features[train], target[train])
            predicted[validation] = model.predict_proba(features[validation])[:, 1]
        auc = float(roc_auc_score(target, predicted))
        results[name] = max(auc, 1-auc)
    values = np.asarray([r[branch] for r in rows])
    correlations = {}
    for feature in ("ev", "max_payoff"):
        if branch == "ev" and feature == "ev":
            continue
        other = np.asarray([r[feature] for r in rows])
        if np.std(values) == 0 or np.std(other) == 0:
            raise UndefinedAudit("Correlation is undefined for a constant design factor")
        correlations[feature] = float(np.corrcoef(values, other)[0, 1])
    limits = gates["stimuli"]["confounds"]
    items = list(unique_items(rows).values())
    rival = "ev" if branch == "utility" else "max_payoff"
    disagreements = sum(r[branch]*r[rival] < 0 for r in items)
    share = disagreements/len(items)
    minimum_share = gates["behavior"]["utility_gate"]["min_utility_ev_disagreement_dissociation"]
    cue_limits = {name: limits["joint_nuisance_auroc_max" if name == "joint" else "single_cue_auroc_max"]
                  for name in results}
    correlation_limits = {"ev": limits["corr_utility_ev_max"], "max_payoff": limits["corr_utility_maxpayoff_max"]}
    failures = [name for name, auc in results.items() if auc > cue_limits[name]]
    failures += [f"corr_{name}" for name, corr in correlations.items() if abs(corr) > correlation_limits[name]]
    if share < minimum_share:
        failures.append("disagreement_share")
    result = {
        "decision": "FAIL" if failures else "PASS", "target": branch, "limits_failed": failures,
        "auroc": results, "correlations": correlations, "disagreement_rival": rival,
        "disagreements": disagreements, "items": len(items), "disagreement_share": share,
        "target_prefers_a_share": float(np.mean([r[branch] > 0 for r in items])),
        "sure_b_share": float(np.mean([r.get("b_type") == "sure" for r in items])),
    }
    if branch == "ev":
        result["not_applicable"] = ["utility_ev_correlation", "utility_ev_disagreement"]
    # Raw feature direction is distinct from the out-of-fold logistic AUROC.
    def direction(auc):
        return "positive" if auc > .5 else "negative" if auc < .5 else "neutral"

    diagnostic = {}
    for cue in ("chance_of_winning", "probability_of_minimum"):
        if all(cue in row["features"] for row in rows):
            auc = float(roc_auc_score(target, [row["features"][cue] for row in rows]))
            diagnostic[cue] = {"auroc": max(auc, 1-auc), "direction": direction(auc)}
    result["descriptive_cues"] = diagnostic
    result["cue_direction"] = {
        name: direction(float(roc_auc_score(target, X[:, all_columns.index(name)]))) for name in cue_columns}
    if reporting_tiers is not None:
        def tier(value, tier1, key, *, minimum=False):
            limits = [tier1, *reporting_tiers[key]]
            return next((i for i, x in enumerate(limits, 1) if (value >= x if minimum else abs(value) <= x)), 0)

        result["tiers"] = {
            "auroc": {name: tier(value, cue_limits[name], "joint_auroc" if name == "joint" else "single_cue_auroc")
                      for name, value in results.items()},
            "correlation": {name: tier(value, correlation_limits[name], "correlation")
                            for name, value in correlations.items()},
            "disagreement": tier(share, minimum_share, "disagreement_share", minimum=True),
        }
    return result


def _without_each_correlation(x, y):
    """Correlation after leaving out each item in turn."""
    n, sx, sy = len(x)-1, x.sum()-x, y.sum()-y
    covariance = (x@y-x*y)/n-sx*sy/n**2
    return covariance/np.sqrt(((x@x-x*x)/n-(sx/n)**2)*((y@y-y*y)/n-(sy/n)**2))


def _without_each_auroc(feature, positive):
    """Direction-free AUROC of one cue after leaving out each item in turn."""
    high, low = feature[positive], feature[~positive]
    wins = lambda a, b: (np.searchsorted(np.sort(b), a, "left")+np.searchsorted(np.sort(b), a, "right"))/2
    won, lost = wins(high, low), len(high)-wins(low, high)
    result = np.empty(len(feature))
    result[positive] = (won.sum()-won)/((len(high)-1)*len(low))
    result[~positive] = (won.sum()-lost)/(len(high)*(len(low)-1))
    return .5+np.abs(result-.5)


def _trim(utility, ev, maximum, cues, limits, *, share, margin):
    """Drop agreeing items one at a time until every limit holds; None when no such set exists."""
    disagree = utility*ev < 0
    keep = np.ones(len(utility), bool)
    while True:
        index = np.flatnonzero(keep)
        positive = utility[index] > 0
        if not disagree.any() or min(positive.sum(), (~positive).sum()) < 3 or len(index) <= 2*disagree.sum():
            return None
        excess = np.array([np.abs(_without_each_correlation(utility[index], ev[index]))-limits["corr_utility_ev_max"],
                           np.abs(_without_each_correlation(utility[index], maximum[index]))-limits["corr_utility_maxpayoff_max"],
                           *[_without_each_auroc(c[index], positive)-limits["single_cue_auroc_max"] for c in cues]])+margin
        violation = np.maximum(excess, 0).sum(axis=0)
        product = (utility[index]-utility[index].mean())*(ev[index]-ev[index].mean())
        violation[disagree[index]] = np.inf
        # Smallest remaining violation first; ties drop the item that ties utility to EV most.
        dropped = np.lexsort((-product, np.round(violation, 12)))[0]
        keep[index[dropped]] = False
        if violation[dropped] == 0 and disagree.sum() >= share*keep.sum():
            return keep


def balanced_items(rows, gates, policy, settings, *, nuisance_columns, branch="utility"):
    """Regenerate the dissociation set from pilot predictions until the recorded confound limits hold.

    Every item where fitted utility and EV prefer different options stays. Other items
    leave one at a time. If no declared setting passes, all candidates are returned and
    the confound gate reports the failure.
    """
    _design_only(rows)
    if branch not in {"utility", "ev"}:
        raise ValueError("Unknown confound target branch")
    first = unique_items(rows)
    keys = sorted(first)
    column = lambda name: np.asarray([first[k][name] for k in keys], float)
    rival = "ev" if branch == "utility" else "max_payoff"
    target, alternative, maximum = map(column, (branch, rival, "max_payoff"))
    cues = [np.asarray([first[k]["features"][c] for k in keys], float) for c in policy["single_cues"] if c != "option_position"]
    record = {"candidate_items": len(keys), f"{branch}_{rival}_disagreements": int((target*alternative < 0).sum()),
              "target": branch, "attempts": []}
    if min(settings["disagreement_shares"]) < gates["behavior"]["utility_gate"]["min_utility_ev_disagreement_dissociation"]:
        raise ValueError("The dissociation set cannot be declared below the utility gate's disagreement share")
    for share in settings["disagreement_shares"]:
        for margin in settings["margins"]:
            limits = gates["stimuli"]["confounds"]
            if branch == "ev":
                limits = {**limits, "corr_utility_ev_max": limits["corr_utility_maxpayoff_max"]}
            keep = _trim(target, alternative, maximum, cues, limits, share=share, margin=margin)
            attempt = {"share": share, "margin": margin, "items": 0 if keep is None else int(keep.sum())}
            record["attempts"].append(attempt)
            if keep is None:
                continue
            chosen = {k for k, kept in zip(keys, keep) if kept}
            selected = [row for row in rows if (row["problem_id"], row["item_index"]) in chosen]
            try:
                result = audit(selected, gates, nuisance_columns=nuisance_columns, cue_columns=policy["single_cues"],
                               folds=policy["folds"], logistic_parameters=policy["logistic_parameters"], branch=branch)
            except UndefinedAudit as error:
                attempt.update(decision="UNDEFINED", reason=str(error))
                continue
            attempt["decision"] = result["decision"]
            if result["decision"] == "PASS":
                return selected, {**record, "status": "BALANCED", "items": len(chosen)}
    return rows, {**record, "status": "NO_BALANCED_SET", "items": len(keys)}

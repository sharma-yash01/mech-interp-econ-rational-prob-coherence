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


def audit(rows, gates, *, nuisance_columns, cue_columns, folds, logistic_parameters):
    if any("observed_probability" in r or "observed_gap" in r for r in rows):
        raise ValueError("Confound audit must not use observed model outcomes")
    target = np.asarray([r["utility_preferred_a"] for r in rows], int)
    groups = [r["cluster_id"] for r in rows]
    if len(set(target)) != 2:
        raise ValueError("Dissociation set needs both preference directions")
    all_columns = list(dict.fromkeys(cue_columns+nuisance_columns))
    X = np.asarray([[r["features"][c] for c in all_columns] for r in rows], float)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite nuisance features")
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
    utilities = np.asarray([r["utility"] for r in rows])
    correlations = {}
    for feature in ("ev", "max_payoff"):
        other = np.asarray([r[feature] for r in rows])
        if np.std(utilities) == 0 or np.std(other) == 0:
            raise ValueError("Correlation is undefined for a constant design factor")
        correlations[feature] = float(np.corrcoef(utilities, other)[0, 1])
    limits = gates["stimuli"]["confounds"]
    passed = (all(v <= limits["single_cue_auroc_max"] for k, v in results.items() if k != "joint")
              and results["joint"] <= limits["joint_nuisance_auroc_max"]
              and abs(correlations["ev"]) <= limits["corr_utility_ev_max"]
              and abs(correlations["max_payoff"]) <= limits["corr_utility_maxpayoff_max"])
    return {"decision": "PASS" if passed else "FAIL", "auroc": results, "correlations": correlations}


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
        excess = np.array([_without_each_correlation(utility[index], ev[index])-limits["corr_utility_ev_max"],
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


def balanced_items(rows, gates, policy, settings, *, nuisance_columns):
    """Regenerate the dissociation set from pilot predictions until the recorded confound limits hold.

    Every item where fitted utility and EV prefer different options stays. Other items
    leave one at a time. If no declared setting passes, all candidates are returned and
    the confound gate reports the failure.
    """
    first = {}
    for row in rows:
        first.setdefault((row["problem_id"], row["item_index"]), row)
    keys = sorted(first)
    column = lambda name: np.asarray([first[k][name] for k in keys], float)
    utility, ev, maximum = map(column, ("utility", "ev", "max_payoff"))
    cues = [np.asarray([first[k]["features"][c] for k in keys], float) for c in policy["single_cues"] if c != "option_position"]
    record = {"candidate_items": len(keys), "utility_ev_disagreements": int((utility*ev < 0).sum()), "attempts": []}
    if min(settings["disagreement_shares"]) < gates["behavior"]["utility_gate"]["min_utility_ev_disagreement_dissociation"]:
        raise ValueError("The dissociation set cannot be declared below the utility gate's disagreement share")
    for share in settings["disagreement_shares"]:
        for margin in settings["margins"]:
            keep = _trim(utility, ev, maximum, cues, gates["stimuli"]["confounds"], share=share, margin=margin)
            attempt = {"share": share, "margin": margin, "items": 0 if keep is None else int(keep.sum())}
            record["attempts"].append(attempt)
            if keep is None:
                continue
            chosen = {k for k, kept in zip(keys, keep) if kept}
            selected = [row for row in rows if (row["problem_id"], row["item_index"]) in chosen]
            try:
                result = audit(selected, gates, nuisance_columns=nuisance_columns, cue_columns=policy["single_cues"],
                               folds=policy["folds"], logistic_parameters=policy["logistic_parameters"])
            except UndefinedAudit as error:
                attempt.update(decision="UNDEFINED", reason=str(error))
                continue
            attempt["decision"] = result["decision"]
            if result["decision"] == "PASS":
                return selected, {**record, "status": "BALANCED", "items": len(chosen)}
    return rows, {**record, "status": "NO_BALANCED_SET", "items": len(keys)}

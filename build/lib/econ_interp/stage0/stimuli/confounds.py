# Wiring: Audits declared stimulus confounds for Stage 0 pair construction and preregistration
# review. Called by econ_interp.stage0.runner.
"""Behavior-independent confound audits on declared dissociation features."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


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
                raise ValueError("A confound training fold contains only one preference class")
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

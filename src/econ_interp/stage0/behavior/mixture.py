# Wiring: Fits the pilot-item Bradley-Terry mixture baseline consumed by Stage 0 comparisons.
# Called by econ_interp.stage0.runner.
"""DEF-17 Bradley–Terry mixture on a fixed pilot item vocabulary.

Unseen items are an explicit specification gap; no interpolation is invented.
Paper verification and its new-item policy remain HUMAN-2 prerequisites.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, xlogy
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest


def item_ids(row):
    return digest(row["a"]), digest(row["b"])


def fit(rows, *, components, seed, max_iterations, tolerance, initial_score_sd, optimizer_options):
    if components not in {2, 3} or any(r["split"] != "pilot" for r in rows):
        raise ValueError("DEF-17 fits K=2/3 on pilot items only")
    if max_iterations <= 0 or tolerance <= 0 or initial_score_sd <= 0:
        raise ValueError("Explicit positive EM settings required")
    vocabulary = sorted({x for r in rows for x in item_ids(r)})
    index = {x: i for i, x in enumerate(vocabulary)}
    pairs = np.array([[index[x] for x in item_ids(r)] for r in rows])
    observed = np.array([r["observed_probability"] for r in rows])
    rng = np.random.default_rng(seed)
    attempts = []
    for restart in range(20):  # Prescribed by DEF-17, not an invented default.
        scores = rng.normal(0, initial_score_sd, (components, len(vocabulary)))
        weights = np.full(components, 1/components)
        previous = np.inf
        converged = False
        for iteration in range(max_iterations):
            probabilities = expit(scores[:, pairs[:, 0]]-scores[:, pairs[:, 1]])
            mix = weights @ probabilities
            if np.any((mix <= 0) | (mix >= 1)):
                break
            positive = observed[None, :]*weights[:, None]*probabilities/mix
            negative = (1-observed)[None, :]*weights[:, None]*(1-probabilities)/(1-mix)
            weights = (positive+negative).sum(axis=1)/len(rows)
            failed = False
            for k in range(components):
                # Gauge fix one score to zero. No unprescribed regularizer.
                def objective(free):
                    vector = np.r_[0., free]
                    gap = vector[pairs[:, 0]]-vector[pairs[:, 1]]
                    return np.sum(positive[k]*np.logaddexp(0, -gap)+negative[k]*np.logaddexp(0, gap))
                result = minimize(objective, scores[k, 1:]-scores[k, 0], method="BFGS", options=optimizer_options)
                if not result.success:
                    failed = True
                    break
                scores[k] = np.r_[0., result.x]
            if failed:
                break
            predicted = weights @ expit(scores[:, pairs[:, 0]]-scores[:, pairs[:, 1]])
            loss = float(np.mean(-xlogy(observed, predicted)-xlogy(1-observed, 1-predicted)))
            if np.isfinite(loss) and abs(previous-loss) <= tolerance:
                converged = True
                break
            previous = loss
        if converged:
            attempts.append({"loss": loss, "scores": scores.tolist(), "weights": weights.tolist(),
                             "restart": restart, "iterations": iteration+1})
    if not attempts:
        raise Blocked("No converged Bradley–Terry mixture; do not substitute favorable restarts")
    return {**min(attempts, key=lambda a: a["loss"]), "vocabulary": vocabulary,
            "components": components, "seed": seed, "restarts": 20, "fit_splits": ["pilot"]}


def predict(row, fitted):
    vocabulary = {x: i for i, x in enumerate(fitted["vocabulary"])}
    a, b = item_ids(row)
    if a not in vocabulary or b not in vocabulary:
        raise Blocked("DEF-17 has no approved rule for unseen lottery items")
    scores = np.asarray(fitted["scores"])
    return float(np.asarray(fitted["weights"]) @ expit(scores[:, vocabulary[a]]-scores[:, vocabulary[b]]))

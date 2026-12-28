# Wiring: Fits declared behavioral likelihoods with clustered validation and bootstrap; supplies
# Stage 0 family evidence. Called by econ_interp.stage0.behavior.select, econ_interp.stage0.joint_analysis, among other
# consumers.
"""Declared-likelihood CPU fits, clustered CV and joint parameter bootstrap."""
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import xlogy
from econ_interp.shared.analysis.bootstrap import resample_indices
from econ_interp.stage0.behavior.likelihood import GroupedLikelihood
from econ_interp.stage0.behavior.noise import probability
from econ_interp.shared.io import digest


def loss_vector(observed, predicted):
    observed, predicted = np.asarray(observed, float), np.asarray(predicted, float)
    if observed.shape != predicted.shape or not np.isfinite(observed).all() or np.any((observed < 0) | (observed > 1)):
        raise ValueError("Probability targets must lie in [0,1]")
    if not np.isfinite(predicted).all() or np.any((predicted < 0) | (predicted > 1)):
        raise ValueError("Invalid fitted probabilities")
    return -xlogy(observed, predicted)-xlogy(1-observed, 1-predicted)


def check_spec(spec):
    required = {"id", "family", "noise", "bounds", "fixed", "initial_points", "optimizer",
                "target", "domains", "excluded_prompt_ids", "exclusion_reason"}
    if set(spec) != required:
        raise ValueError(f"Fit specification keys differ: {set(spec)^required}")
    if spec["target"] != "conditional_probability_cross_entropy":
        raise ValueError("Resolve the response likelihood; no implicit target convention")
    if spec["excluded_prompt_ids"] and not spec["exclusion_reason"]:
        raise ValueError("Applicability exclusions require a prespecified reason")
    if set(spec["fixed"]) & set(spec["bounds"]):
        raise ValueError("A parameter cannot be both fixed and optimized")
    if not spec["initial_points"] or not spec["bounds"]:
        raise ValueError("Explicit optimization bounds and starting points required")
    for start in spec["initial_points"]:
        if set(start) != set(spec["bounds"]):
            raise ValueError("Each start must supply exactly the free parameters")
        for key, val in start.items():
            lo, hi = spec["bounds"][key]
            if not np.isfinite([lo, hi, val]).all() or not lo <= val <= hi or lo >= hi:
                raise ValueError(f"Invalid parameter domain: {key}")
    if set(spec["optimizer"]) != {"method", "options"}:
        raise ValueError("Explicit optimizer method/options required")
    value_parameters = {"ev": set(), "crra": {"alpha"}, "rdu": {"alpha", "gamma"},
                        "cpt": {"alpha_gain", "alpha_loss", "gamma_gain", "gamma_loss", "loss_aversion"},
                        "priority": set(), "max_payoff": set(), "min_payoff": set(),
                        "max_probability": set(), "probability_of_minimum": set(),
                        "probability_of_minimum_legacy": set(), "chance_of_winning": set(),
                        "ev_plus_sure_b": {"sure_b_logit"}}
    family = spec["family"]
    if family not in value_parameters:
        raise ValueError("Unknown behavioral family")
    expected = value_parameters[family] | {"position", "label", "lapse"}
    if family == "priority":
        expected |= {"sensitivity"}
        noise_keys = {"kind"}
        if spec["noise"]["kind"] != "priority":
            raise ValueError("Priority uses its declared probabilistic cue mapping")
    elif spec["noise"]["kind"] == "contextual":
        expected |= {"noise_scale"}
        noise_keys = {"kind", "link"}
        if family in {"max_payoff", "min_payoff", "max_probability", "probability_of_minimum",
                      "probability_of_minimum_legacy", "chance_of_winning"}:
            noise_keys |= {"cue_scaling", "cue_scale"}
            if spec["noise"]["cue_scale"] <= 0:
                raise ValueError("Cue scaling must be positive")
        if spec["noise"]["link"] not in {"logit", "probit"}:
            raise ValueError("Resolve contextual link function")
    elif spec["noise"]["kind"] == "random_parameter":
        expected |= {"parameter_scale"}
        noise_keys = {"kind", "parameter", "law", "standard_nodes", "weights", "tie_probability", "position_clip_epsilon"}
        if spec["noise"]["parameter"] not in value_parameters[family]:
            raise ValueError("Random parameter must be an identified value parameter")
        if not 0 <= spec["noise"]["tie_probability"] <= 1:
            raise ValueError("Invalid random-parameter tie probability")
    else:
        raise ValueError("Unknown noise model")
    if set(spec["noise"]) != noise_keys or set(spec["bounds"]) | set(spec["fixed"]) != expected:
        raise ValueError("Unknown, unused or missing noise/value parameters")


def fit(rows, spec, gates, *, allowed_splits):
    check_spec(spec)
    if not rows or any(row["split"] not in allowed_splits for row in rows):
        raise ValueError("Fit received a disallowed split or no observations")
    selected = [r for r in rows if r["family"] in spec["domains"] and r["id"] not in spec["excluded_prompt_ids"]]
    if not selected:
        raise ValueError(f"No applicable rows for {spec['id']}")
    if spec["family"] == "cpt" and any(r["family"] != "mixed_loss" for r in selected):
        raise ValueError("CPT loss aversion may only be fit on mixed/loss items")
    if "label" in spec["bounds"] and {r["a_label_sign"] for r in selected} != {-1, 1}:
        raise ValueError("A label term needs rows from both label assignments")
    grouped = GroupedLikelihood(selected, spec, gates)
    counts = grouped.counts()
    best, attempts = minimize_likelihood(grouped, counts, rows=lambda: selected)
    return {"id": spec["id"], "spec": spec, "params": best["params"], "loss": best["loss"],
            "boundary_parameters": [name for name, (lo, hi) in spec['bounds'].items() if best['params'][name] in (lo, hi)],
            "attempts": attempts, "row_ids": [r["id"] for r in selected],
            "input_sha256": digest(selected), "fit_splits": sorted({r["split"] for r in selected})}


def minimize_likelihood(grouped, counts, *, rows):
    spec = grouped.spec
    names = sorted(spec["bounds"])

    def parameters(vector):
        return {**spec["fixed"], **dict(zip(names, map(float, vector)))}

    def objective(vector):
        return grouped.loss(parameters(vector), counts)

    attempts = []
    for start in spec["initial_points"]:
        result = minimize(objective, [start[n] for n in names],
                          bounds=[spec["bounds"][n] for n in names],
                          method=spec["optimizer"]["method"], options=spec["optimizer"]["options"])
        attempts.append({"success": bool(result.success), "message": str(result.message),
                         "loss": float(result.fun) if np.isfinite(result.fun) else None,
                         "params": parameters(result.x)})
    valid = [a for a in attempts if a["success"] and a["loss"] is not None]
    if not valid:
        from econ_interp.shared.guards import FitFailure
        raise FitFailure(f"No converged fit for {spec['id']}",
                         {'specification': spec, 'attempts': attempts, 'converged_count': 0,
                          'input_sha256': digest(rows()), 'measurement_status': 'NUMERICAL_FAILURE'})
    return min(valid, key=lambda a: a["loss"]), attempts


def folds(rows, seed, count=5):
    """DEF-2: five problem/connected-component clustered pilot folds."""
    if count != 5 or any(r["split"] != "pilot" for r in rows):
        raise ValueError("Family selection requires five pilot-only clustered folds")
    names = sorted({r["cluster_id"] for r in rows})
    if len(names) < count:
        raise ValueError("Too few independent pilot clusters for five folds")
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    mapping = {name: i % count for i, name in enumerate(names)}
    return mapping


def cross_validate(rows, spec, gates, fold_map):
    predictions = []
    for fold in range(5):
        train = [r for r in rows if fold_map[r["cluster_id"]] != fold]
        held = [r for r in rows if fold_map[r["cluster_id"]] == fold and r["family"] in spec["domains"] and r["id"] not in spec["excluded_prompt_ids"]]
        fitted = fit(train, spec, gates, allowed_splits={"pilot"})
        for row in held:
            p = probability(row, spec, fitted["params"], gates)
            predictions.append({"id": row["id"], "fold": fold, "predicted_probability": p,
                                "loss": float(loss_vector([row["observed_probability"]], [p])[0])})
    return predictions


def bootstrap_fit(grouped, rows, indices):
    if "label" in grouped.spec["bounds"] and len(set(grouped.label[grouped.indices[indices]])) != 2:
        raise ValueError("A label term needs rows from both label assignments")
    best, _ = minimize_likelihood(grouped, grouped.counts(indices),
                                  rows=lambda: [rows[i] for i in indices])
    return best["params"]


def bootstrap_worker_init(rows, spec, gates):
    global _bootstrap_worker
    _bootstrap_worker = (GroupedLikelihood(rows, spec, gates), rows)


def bootstrap_worker_fit(indices):
    return bootstrap_fit(*_bootstrap_worker, indices)


def joint_bootstrap(rows, spec, gates, *, seed, store=None, workers=1):
    if any(r["split"] != "pilot" for r in rows):
        raise ValueError("C3 parameter draws must originate from pilot-only fits")
    if type(workers) is not int or not 1 <= workers <= 40:
        raise ValueError("Bootstrap workers must be between 1 and 40")
    check_spec(spec)
    rows = [r for r in rows if r["family"] in spec["domains"] and r["id"] not in spec["excluded_prompt_ids"]]
    if not rows or (spec["family"] == "cpt" and any(r["family"] != "mixed_loss" for r in rows)):
        raise ValueError("Bootstrap requires applicable pilot rows")
    rng = np.random.default_rng(seed)
    draws = []

    def samples():
        for index in range(gates["bootstrap"]["gate_B"]):
            indices = resample_indices(rows, rng, stratify=True)
            identity = f"{spec['id']}:bootstrap:{index}"
            sample_hash = digest(indices.tolist())
            cached = store.get(identity) if store is not None else None
            if cached is not None and (cached["sample_sha256"] != sample_hash or cached["seed"] != seed):
                raise ValueError("Bootstrap resume sample mismatch")
            yield identity, sample_hash, indices, cached

    def save(batch, fit_batch):
        pending = [indices for _, _, indices, cached in batch if cached is None]
        fitted = iter(fit_batch(pending))
        for identity, sample_hash, _, cached in batch:
            draw = cached
            if draw is None:
                draw = {"id": identity, "params": next(fitted), "sample_sha256": sample_hash, "seed": seed}
                if store is not None:
                    store.put(identity, draw)
            draws.append(draw)

    pending_samples = samples()
    if workers == 1:
        grouped = GroupedLikelihood(rows, spec, gates)
        for sample in pending_samples:
            save([sample], lambda pending: (bootstrap_fit(grouped, rows, indices) for indices in pending))
    else:
        # Spawn fresh interpreters so numerical libraries read one-thread settings before import.
        thread_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                       "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
        previous = {key: os.environ.get(key) for key in thread_keys}
        os.environ.update(dict.fromkeys(thread_keys, "1"))
        try:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                                     initializer=bootstrap_worker_init, initargs=(rows, spec, gates)) as pool:
                while batch := list(islice(pending_samples, workers * 2)):
                    save(batch, lambda pending: pool.map(bootstrap_worker_fit, pending))
        finally:
            for key, setting in previous.items():
                if setting is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = setting
    return draws

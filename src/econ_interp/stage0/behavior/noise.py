# Wiring: Maps value functions to choice probabilities under the configured noise law; shared by
# fitting and pair construction. Called by econ_interp.stage0.behavior.fit, econ_interp.stage0.runner, among other consumers.
"""Explicit contextual and random-parameter mappings; no default noise law.

The random-parameter implementation integrates deterministic rankings under
the declared parameter distribution. It does not disguise additive utility
noise as random risk preference. Position bias, label bias and lapse are explicit.
"""
import numpy as np
from scipy.special import expit, ndtr, logit
from econ_interp.stage0.behavior.choice_models import value, outcome_value, priority_cue


def probability(row, spec, params, gates):
    family, noise = spec["family"], spec["noise"]
    a, b = row["a"], row["b"]
    # Listing order and answer label are separate presentation effects.
    position = params["position"]*row["a_first_sign"]+params["label"]*row["a_label_sign"]
    if family == "ev_plus_sure_b":
        position += params["sure_b_logit"]*(row["b_type"] == "sure")
        family = "ev"
    lapse = params["lapse"]
    if not 0 <= lapse < 1:
        raise ValueError("Lapse must lie in [0,1)")
    if family == "priority":
        base = expit(params["sensitivity"]*priority_cue(a, b, gates)+position)
    elif noise["kind"] == "contextual":
        difference = value(a, family, params)-value(b, family, params)
        if family in {"ev", "crra", "rdu", "cpt"}:
            from fractions import Fraction
            xs = [float(Fraction(x)) for option in (a, b) for p, x in option["outcomes"]]
            scale = outcome_value(max(xs), family, params)-outcome_value(min(xs), family, params)
            if scale == 0:
                difference = 0.
            else:
                difference /= scale
        elif noise["cue_scaling"] == "declared":
            difference /= noise["cue_scale"]
        else:
            raise ValueError("Cue baseline scaling must be explicitly declared")
        if params["noise_scale"] <= 0:
            raise ValueError("Positive noise scale required")
        index = difference/params["noise_scale"]+position
        link = {"logit": expit, "probit": ndtr}[noise["link"]]
        base = link(index)
    elif noise["kind"] == "random_parameter":
        nodes = np.asarray(noise["standard_nodes"], dtype=float)
        weights = np.asarray(noise["weights"], dtype=float)
        if nodes.ndim != 1 or weights.shape != nodes.shape or not np.isfinite(nodes).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1):
            raise ValueError("Explicit, normalized quadrature nodes/weights required")
        key = noise["parameter"]
        if params["parameter_scale"] <= 0:
            raise ValueError("Positive random-parameter scale required")
        wins = []
        for node in nodes:
            draw = dict(params)
            if noise["law"] == "normal":
                draw[key] = params[key]+params["parameter_scale"]*node
            elif noise["law"] == "lognormal":
                draw[key] = np.exp(np.log(params[key])+params["parameter_scale"]*node)
            else:
                raise ValueError("Unsupported explicitly requested parameter distribution")
            gap = value(a, family, draw)-value(b, family, draw)
            wins.append(1. if gap > 0 else 0. if gap < 0 else noise["tie_probability"])
        base = float(np.dot(weights, wins))
        # Declared log-odds position tilt; endpoint convention is explicit.
        epsilon = noise["position_clip_epsilon"]
        if not 0 < epsilon < .5:
            raise ValueError("Explicit numerical endpoint convention required")
        base = expit(logit(np.clip(base, epsilon, 1-epsilon))+position)
    else:
        raise ValueError("Unknown noise specification")
    result = float((1-lapse)*base+lapse/2)
    if not np.isfinite(result) or not 0 <= result <= 1:
        raise ValueError("Invalid predicted probability")
    return result

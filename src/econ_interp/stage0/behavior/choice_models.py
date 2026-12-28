# Wiring: Provides utility, EV and heuristic value functions consumed by noise models and
# fit-dependent stimulus pairing. Called by econ_interp.stage0.behavior.noise, econ_interp.stage0.stimuli.pairs.
"""Formal value functions. Scientific parameter bounds belong in configuration."""
import math
from econ_interp.shared.lotteries import Lottery, priority


def tk(probability, gamma):
    if gamma <= 0 or not 0 <= probability <= 1:
        raise ValueError("Invalid TK arguments")
    if probability in (0, 1):
        return float(probability)
    return probability**gamma / (probability**gamma+(1-probability)**gamma)**(1/gamma)


def outcome_value(x, family, params):
    if family == "cpt":
        if params["alpha_gain"] <= 0 or params["alpha_loss"] <= 0 or params["loss_aversion"] <= 0:
            raise ValueError("CPT curvature and loss aversion must be positive")
        return x**params["alpha_gain"] if x >= 0 else -params["loss_aversion"]*(-x)**params["alpha_loss"]
    if x < 0:
        raise ValueError("Gain-domain value function received a loss")
    alpha = 1 if family == "ev" else params["alpha"]
    if alpha <= 0:
        raise ValueError("Positive power exponent required with zero outcomes")
    return x**alpha


def value(lottery, family, params):
    lottery = Lottery.from_dict(lottery) if isinstance(lottery, dict) else lottery
    outcomes = sorted((float(x), float(p)) for p, x in lottery.outcomes)
    if family == "ev":
        return float(lottery.ev)
    if family == "crra":
        return sum(p*outcome_value(x, family, params) for x, p in outcomes)
    if family == "rdu":
        total, survival = 0., 0.
        for x, p in reversed(outcomes):
            weight = tk(min(1., survival+p), params["gamma"])-tk(survival, params["gamma"])
            total += weight*outcome_value(x, family, params)
            survival = min(1., survival+p)
        return total
    if family == "cpt":
        total = 0.
        for selected, gamma in [([v for v in outcomes if v[0] < 0], params["gamma_loss"]),
                                ([v for v in reversed(outcomes) if v[0] >= 0], params["gamma_gain"])]:
            cumulative = 0.
            for x, p in selected:
                weight = tk(min(1., cumulative+p), gamma)-tk(cumulative, gamma)
                total += weight*outcome_value(x, family, params)
                cumulative = min(1., cumulative+p)
        return total
    if family == "max_payoff": return max(x for x, p in outcomes)
    if family == "min_payoff": return min(x for x, p in outcomes)
    if family == "max_probability": return max(p for x, p in outcomes)
    if family == "probability_of_minimum": return -outcomes[0][1]
    if family == "probability_of_minimum_legacy": return outcomes[0][1]
    if family == "chance_of_winning": return outcomes[-1][1]
    raise ValueError(f"Unknown scalar family {family}")


def priority_cue(a, b, gates):
    """Lexicographic gain-domain prediction; applicability is explicitly filtered."""
    settings = gates["behavior"]["priority_heuristic"]
    label = priority(Lottery.from_dict(a), Lottery.from_dict(b),
                     settings["gain_aspiration_fraction_of_max_gain"], settings["probability_threshold"])
    return {"A": 1., "B": -1., "tie": 0.}[label]

"""Grouped likelihood for the scalar reference in noise.probability."""
import numpy as np
from scipy.special import expit, logit, ndtr, xlogy

from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.choice_models import priority_cue, value
from econ_interp.stage0.behavior.noise import probability


class GroupedLikelihood:
    """Cache formal inputs and reduce repeated presentations before optimization."""

    def __init__(self, rows, spec, gates):
        self.spec, self.gates = spec, gates
        groups = {}
        self.rows = []
        indices = []
        for row in rows:
            key = (tuple(map(tuple, row["a"]["outcomes"])), tuple(map(tuple, row["b"]["outcomes"])),
                   row["a_first_sign"], row["a_label_sign"])
            if key not in groups:
                groups[key] = len(self.rows)
                self.rows.append(row)
            indices.append(groups[key])
        self.indices = np.asarray(indices)
        self.observed = np.asarray([row["observed_probability"] for row in rows], dtype=float)
        if not np.isfinite(self.observed).all() or np.any((self.observed < 0) | (self.observed > 1)):
            raise ValueError("Probability targets must lie in [0,1]")
        self.position = np.asarray([row["a_first_sign"] for row in self.rows])
        self.label = np.asarray([row["a_label_sign"] for row in self.rows])
        family, noise = spec["family"], spec["noise"]
        self.sure_b = None
        if family == "ev_plus_sure_b":
            self.sure_b = np.asarray([row["b_type"] == "sure" for row in self.rows])
            family = "ev"
        self.family, self.noise = family, noise
        # Static families use the same exact lottery parsing and cue definitions as the reference.
        lotteries = [(Lottery.from_dict(row["a"]), Lottery.from_dict(row["b"])) for row in self.rows]
        self.minimum = np.asarray([min(float(x) for l in pair for _, x in l.outcomes) for pair in lotteries])
        self.maximum = np.asarray([max(float(x) for l in pair for _, x in l.outcomes) for pair in lotteries])
        if family == "priority":
            self.cues = np.asarray([priority_cue(row["a"], row["b"], gates) for row in self.rows])
        elif family == "ev" or family not in {"crra", "rdu", "cpt"}:
            self.fixed_gap = np.asarray([value(a, family, {}) - value(b, family, {}) for a, b in lotteries])
        else:
            self.payoffs, self.mass, self.lower, self.upper = self._outcomes(lotteries, family)
        if noise["kind"] == "random_parameter":
            self.nodes = np.asarray(noise["standard_nodes"], dtype=float)
            self.weights = np.asarray(noise["weights"], dtype=float)
            if (self.nodes.ndim != 1 or self.weights.shape != self.nodes.shape or
                    not np.isfinite(self.nodes).all() or np.any(self.weights < 0) or
                    not np.isclose(self.weights.sum(), 1)):
                raise ValueError("Explicit, normalized quadrature nodes/weights required")

    @staticmethod
    def _outcomes(lotteries, family):
        length = max(len(l.outcomes) for pair in lotteries for l in pair)
        data = np.zeros((len(lotteries), 2, length, 4))
        for i, pair in enumerate(lotteries):
            for j, lottery in enumerate(pair):
                outcomes = sorted((float(x), float(p)) for p, x in lottery.outcomes)
                if family == "rdu":
                    outcomes.reverse()
                elif family == "cpt":
                    outcomes = ([v for v in outcomes if v[0] < 0] +
                                [v for v in reversed(outcomes) if v[0] >= 0])
                cumulative = 0.
                for k, (payoff, mass) in enumerate(outcomes):
                    if family == "cpt" and payoff >= 0 and k and outcomes[k-1][0] < 0:
                        cumulative = 0.
                    upper = min(1., cumulative + mass)
                    data[i, j, k] = payoff, mass, cumulative, upper
                    cumulative = upper
        return data[..., 0], data[..., 1], data[..., 2], data[..., 3]

    @staticmethod
    def _tk(p, gamma):
        return p**gamma / (p**gamma + (1-p)**gamma)**(1/gamma)

    def _value(self, payoffs, params):
        if self.family == "ev":
            return payoffs
        if self.family == "cpt":
            return np.where(payoffs >= 0, np.maximum(payoffs, 0)**params["alpha_gain"],
                            -params["loss_aversion"]*np.maximum(-payoffs, 0)**params["alpha_loss"])
        if (payoffs < 0).any():
            raise ValueError("Gain-domain value function received a loss")
        return payoffs**params["alpha"]

    def _gaps(self, params):
        if hasattr(self, "fixed_gap"):
            return self.fixed_gap
        weights = self.mass
        if self.family == "rdu":
            weights = self._tk(self.upper, params["gamma"]) - self._tk(self.lower, params["gamma"])
        elif self.family == "cpt":
            gamma = np.where(self.payoffs < 0, params["gamma_loss"], params["gamma_gain"])
            weights = self._tk(self.upper, gamma) - self._tk(self.lower, gamma)
        utilities = np.sum(self._value(self.payoffs, params)*weights, axis=-1)
        return utilities[..., 0] - utilities[..., 1]

    def predictions(self, params):
        noise = self.noise
        position = params["position"]*self.position + params["label"]*self.label
        if self.sure_b is not None:
            position = position+params["sure_b_logit"]*self.sure_b
        if self.family == "priority":
            base = expit(params["sensitivity"]*self.cues + position)
        elif noise["kind"] == "contextual":
            gap = self._gaps(params)
            if self.family in {"ev", "crra", "rdu", "cpt"}:
                scale = self._value(self.maximum, params) - self._value(self.minimum, params)
                gap = np.divide(gap, scale, out=np.zeros_like(gap), where=scale != 0)
            else:
                gap = gap/noise["cue_scale"]
            link = {"logit": expit, "probit": ndtr}[noise["link"]]
            base = link(gap/params["noise_scale"] + position)
        else:
            key = noise["parameter"]
            offset = params["parameter_scale"]*self.nodes
            if noise["law"] == "lognormal":
                draws = np.exp(np.log(params[key])+offset)
            elif noise["law"] == "normal":
                draws = params[key]+offset
            else:
                raise ValueError("Unsupported explicitly requested parameter distribution")
            if np.any(draws <= 0):
                raise ValueError("Random draws must respect value parameter bounds")
            gaps = self._gaps({**params, key: draws[:, None, None, None]})
            wins = np.where(gaps > 0, 1., np.where(gaps < 0, 0., noise["tie_probability"]))
            epsilon = noise["position_clip_epsilon"]
            if not 0 < epsilon < .5:
                raise ValueError("Explicit numerical endpoint convention required")
            base = expit(logit(np.clip(self.weights @ wins, epsilon, 1-epsilon)) + position)
            result = (1-params["lapse"])*base + params["lapse"]/2
            # Recheck rankings close enough to be changed by floating-point evaluation order.
            scale = np.maximum(1., np.maximum(np.abs(self.minimum), np.abs(self.maximum)))
            uncertain = np.flatnonzero(np.any(np.abs(gaps) <= 1e-12*scale, axis=0))
            for i in uncertain:
                result[i] = probability(self.rows[i], self.spec, params, self.gates)
            return result
        return (1-params["lapse"])*base + params["lapse"]/2

    def counts(self, indices=None):
        groups = self.indices if indices is None else self.indices[indices]
        targets = self.observed if indices is None else self.observed[indices]
        # Aggregate each of the two soft response masses to avoid subtractive cancellation.
        return (np.bincount(groups, weights=targets, minlength=len(self.rows)),
                np.bincount(groups, weights=1-targets, minlength=len(self.rows)))

    def loss(self, params, counts):
        positive, negative = counts
        prediction = self.predictions(params)
        if not np.isfinite(prediction).all() or np.any((prediction < 0) | (prediction > 1)):
            raise ValueError("Invalid fitted probabilities")
        return float((-xlogy(positive, prediction)-xlogy(negative, 1-prediction)).sum() /
                     (positive.sum()+negative.sum()))


def predicted_shifts(base, changed, spec, gates, draws):
    """Draw-by-pair change in the predicted logit gap when each base menu becomes its changed menu."""
    if len(base) != len(changed) or not base:
        raise ValueError("Predicted shifts need aligned menus")
    # Predictions ignore outcomes; the placeholder only satisfies the shared constructor.
    menus = [{**row, "observed_probability": .5} for pair in zip(base, changed) for row in pair]
    likelihood = GroupedLikelihood(menus, spec, gates)
    shifts = np.empty((len(draws), len(base)))
    for i, draw in enumerate(draws):
        gaps = logit(likelihood.predictions(draw["params"])[likelihood.indices])
        shifts[i] = gaps[1::2]-gaps[::2]
    if not np.isfinite(shifts).all():
        raise ValueError("Boundary probability cannot supply a finite predicted logit gap")
    return shifts

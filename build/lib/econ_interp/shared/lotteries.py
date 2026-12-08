# Wiring: Defines exact rational lottery primitives shared by stimulus construction, value
# functions and scorer fixtures. Called by econ_interp.shared.adaptive, econ_interp.stage0.behavior.choice_models, among other
# consumers.
"""Exact formal lotteries; formatting is a separate operation."""
from dataclasses import dataclass
from fractions import Fraction as F


@dataclass(frozen=True)
class Lottery:
    outcomes: tuple[tuple[F, F], ...]  # probability, payoff

    def __post_init__(self):
        if not self.outcomes or any(p <= 0 for p, x in self.outcomes) or sum(p for p, x in self.outcomes) != 1:
            raise ValueError("Lottery probabilities must be positive and sum exactly to one")
        if len({x for p, x in self.outcomes}) != len(self.outcomes):
            raise ValueError("Merge identical outcomes before constructing a lottery")

    @classmethod
    def two(cls, p, hi, lo):
        p, hi, lo = F(str(p)), F(str(hi)), F(str(lo))
        if not 0 <= p <= 1 or hi < lo:
            raise ValueError("Invalid two-outcome lottery")
        return cls.mix(cls.sure(hi), cls.sure(lo), p)

    @classmethod
    def sure(cls, amount):
        return cls(((F(1), F(str(amount))),))

    @classmethod
    def mix(cls, a, b, weight):
        w = F(str(weight))
        if not 0 <= w <= 1:
            raise ValueError("Mixture weight outside [0,1]")
        mass = {}
        for l, scale in ((a, w), (b, 1-w)):
            for p, x in l.outcomes:
                mass[x] = mass.get(x, F(0)) + p * scale
        return cls(tuple((p, x) for x, p in sorted(mass.items(), reverse=True) if p))

    @property
    def ev(self):
        return sum(p*x for p, x in self.outcomes)

    def utility(self, alpha):
        if any(x < 0 for p, x in self.outcomes):
            raise ValueError("Gain-domain CRRA only")
        return sum(float(p)*float(x)**alpha for p, x in self.outcomes)

    def as_dict(self):
        return {"outcomes": [[str(p), str(x)] for p, x in self.outcomes]}

    @classmethod
    def from_dict(cls, obj):
        return cls(tuple((F(p), F(x)) for p, x in obj["outcomes"]))


def fosd(a, b):
    """Strict first-order stochastic dominance on finite support."""
    cutoffs = sorted({x for p, x in a.outcomes+b.outcomes})
    cdfs = [(sum(p for p,x in a.outcomes if x <= c), sum(p for p,x in b.outcomes if x <= c)) for c in cutoffs]
    return all(x <= y for x,y in cdfs) and any(x < y for x,y in cdfs)


def priority(a, b, gain_fraction, probability_threshold):
    """Gain-domain worked-example rule; not the fitted probabilistic model."""
    if any(x < 0 for p,x in a.outcomes+b.outcomes):
        raise ValueError("Priority applicability for losses is unresolved")
    mins = [min(x for p,x in l.outcomes) for l in (a,b)]
    maximum = max(x for p,x in a.outcomes+b.outcomes)
    if mins[0] != mins[1] and abs(mins[0]-mins[1]) >= F(str(gain_fraction))*maximum:
        return "A" if mins[0] > mins[1] else "B"
    probs = [sum(p for p,x in l.outcomes if x == m) for l,m in zip((a,b),mins)]
    if probs[0] != probs[1] and abs(probs[0]-probs[1]) >= F(str(probability_threshold)):
        return "A" if probs[0] < probs[1] else "B"
    maxima = [max(x for p,x in l.outcomes) for l in (a,b)]
    return "A" if maxima[0] > maxima[1] else "B" if maxima[1] > maxima[0] else "tie"

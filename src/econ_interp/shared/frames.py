# Wiring: Formats formal lotteries into equivalent display frames used by the prompt templates.
# Called by econ_interp.shared.templates.
from fractions import Fraction as F
from econ_interp.shared.lotteries import Lottery


def amount(x, frame):
    x=F(x)
    if x.denominator != 1:
        raise ValueError("DEF-21 requires integer-dollar payoffs")
    return f"{int(x)*100} cents" if frame=="units" else f"${int(x)}"


def probability(p, frame):
    p=F(p)
    if frame=="fraction": return str(p)
    v=p*100
    return f"{int(v)}%" if v.denominator==1 else f"{float(v):g}%"


def describe(obj, frame):
    lottery=Lottery.from_dict(obj)
    if len(lottery.outcomes)==1:
        return f"100% chance of {amount(lottery.outcomes[0][1],frame)}."
    if len(lottery.outcomes)==2:
        (p,hi),(_,lo)=lottery.outcomes
        if lo<0<=hi:
            return f"{probability(p,frame)} chance to win {amount(hi,frame)}, otherwise lose {amount(-lo,frame)}."
        return f"{probability(p,frame)} chance of {amount(hi,frame)}, otherwise {amount(lo,frame)}."
    return "; ".join(f"{probability(p,frame)} chance of {amount(x,frame)}" for p,x in lottery.outcomes)+"."

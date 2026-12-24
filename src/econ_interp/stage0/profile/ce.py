"""Certainty-equivalent ranking and its modal and rounding sensitivities."""
import numpy as np


def _amounts(readout):
    amounts = [m["amount_dollars"] for m in readout["amount_mapping"]]
    weights = np.asarray(readout["probabilities"], float)
    if (amounts != list(range(0, 101, 5)) or weights.shape != (21,) or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.isclose(weights.sum(), 1)):
        raise ValueError("CE comparison needs the complete 21-point distribution")
    mode = amounts[int(weights.argmax())]
    return {"mean": float(weights @ amounts), "mode": mode, "interval": [max(0, mode-2.5), min(100, mode+2.5)],
            "probabilities": weights.tolist()}


def compare(left, right, choice):
    a, b = _amounts(left), _amounts(right)

    def classify(high):
        return "unresolved" if high is None or choice not in {"a", "b"} else "agreement" if high == choice else "reversal"

    def ordering(a, b):
        return "a" if a > b else "b" if b > a else None

    ai, bi = a["interval"], b["interval"]
    interval = "a" if ai[0] > bi[1] else "b" if bi[0] > ai[1] else None
    result = {key: classify(ordering(a[key], b[key])) for key in ("mean", "mode")}
    result["interval"] = classify(interval)
    return {**result, "changed_vs_mean": {k: result[k] != result["mean"] for k in ("mode", "interval")}, "ce": [a, b]}


def summary(comparisons, agreement_floor):
    if not comparisons:
        raise ValueError("CE agreement requires linked choices and valuations")
    result = {}
    for key in ("mean", "mode", "interval"):
        agreements = sum(x[key] == "agreement" for x in comparisons)
        result[key] = {"agreement": agreements / len(comparisons), "step15_threshold_met": agreements/len(comparisons) >= agreement_floor,
                       "reversals": sum(x[key] == "reversal" for x in comparisons),
                       "unresolved": sum(x[key] == "unresolved" for x in comparisons)}
    return result

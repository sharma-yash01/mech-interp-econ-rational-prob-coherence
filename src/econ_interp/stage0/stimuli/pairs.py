# Wiring: Constructs confirmatory donor/recipient contrasts from saved behavioral fits and
# declared pools for Step 1b. Called by econ_interp.stage0.runner.
"""Fit-dependent construction from declared donor pools, without model queries."""
from fractions import Fraction
import numpy as np
from scipy.special import logit
from econ_interp.stage0.behavior.choice_models import value, outcome_value
from econ_interp.stage0.behavior.noise import probability
from econ_interp.shared.io import digest
from econ_interp.shared.lotteries import Lottery


def extrema(option):
    lottery = Lottery.from_dict(option)
    return min(x for p, x in lottery.outcomes), max(x for p, x in lottery.outcomes)


def normalized_difference(a, b, family, params):
    a = Lottery.from_dict(a) if isinstance(a, dict) else a
    b = Lottery.from_dict(b) if isinstance(b, dict) else b
    values = [outcome_value(float(x), family, params) for _, x in a.outcomes + b.outcomes]
    span = max(values) - min(values)
    delta = abs(value(a, family, params) - value(b, family, params))
    return delta / span if span else (0. if delta == 0 else float('inf'))


def cell_relation(recipient_a, donor_a, cell, family, params, *, iso_tolerance, iso_metric='raw'):
    r, d = Lottery.from_dict(recipient_a), Lottery.from_dict(donor_a)
    if len(r.outcomes) != len(d.outcomes):
        return False
    r_min, r_max = extrema(recipient_a)
    d_min, d_max = extrema(donor_a)
    delta = value(d, family, params)-value(r, family, params)
    if iso_metric not in {'raw', 'union_outcome_utility_range'}:
        raise ValueError('Unknown iso-utility metric')
    distance = normalized_difference(r, d, family, params) if iso_metric != 'raw' else abs(delta)
    if cell == 1:
        return r_max == d_max and distance > iso_tolerance
    if cell == 2:
        return r_max != d_max and distance <= iso_tolerance
    if cell == 3:
        return r.ev == d.ev and distance > iso_tolerance
    if cell == 4:
        r_p = next(p for p, x in r.outcomes if x == r_max)
        d_p = next(p for p, x in d.outcomes if x == d_max)
        return (r.ev == d.ev and d_p < r_p and d_max > r_max
                and len(str(int(r_max))) == len(str(int(d_max))))
    raise ValueError("Unknown cell")


def predicted_gap(row, fitted, gates):
    p = probability(row, fitted["spec"], fitted["params"], gates)
    if not 0 < p < 1:
        raise ValueError("Boundary probability cannot supply a finite predicted logit gap")
    return float(logit(p))


def select(recipients, donors, fitted, gates, *, cell, count, seed, iso_tolerance, iso_metric='raw'):
    if fitted["fit_splits"] != ["pilot"]:
        raise ValueError("Pair design must use pilot-only fits")
    if iso_tolerance < 0 or count <= 0:
        raise ValueError("Declare pair tolerance/count explicitly")
    accepted, rejected = [], []
    for recipient in recipients:
        if any(k.startswith("observed") for k in recipient):
            raise ValueError("Pair construction must not receive model outcomes")
        if abs(predicted_gap(recipient, fitted, gates)) > gates["behavior"]["near_indifference_abs_gap_max"]:
            rejected.append({"recipient": recipient["id"], "reason": "near_indifference"})
            continue
        for donor in donors:
            identity = digest([recipient["id"], donor["id"], cell, digest(fitted)])
            reason = None
            if donor["split"] != recipient["split"]:
                reason = "cross_split"
            elif donor["template"] != recipient["template"] or donor["frame"] != recipient["frame"]:
                reason = "presentation_mismatch"
            elif donor["a_first_sign"] != recipient["a_first_sign"]:
                reason = "listing_position_mismatch"
            elif recipient["split"] == "train" and (recipient["frame"] != "canonical" or recipient["a_first_sign"] != 1):
                reason = "DEF-13_training_condition"
            elif abs(donor["option_a_token_length"]-recipient["option_a_token_length"]) > gates["stimuli"]["confounds"]["donor_recipient_token_len_diff_max"]:
                reason = "token_length"
            elif not cell_relation(recipient["a"], donor["a"], cell, fitted["spec"]["family"], fitted["params"], iso_tolerance=iso_tolerance, iso_metric=iso_metric):
                reason = "cell_relation"
            if reason:
                rejected.append({"id": identity, "reason": reason})
                continue
            swapped = {**recipient, "a": donor["a"]}
            accepted.append({"id": identity, "cell": cell, "recipient": recipient,
                             "donor_a": donor["a"], "donor_problem_id": donor["problem_id"],
                             "predicted_change": predicted_gap(swapped, fitted, gates)-predicted_gap(recipient, fitted, gates),
                             "pilot_fit_sha256": digest(fitted), "seed": seed, "iso_metric": iso_metric})
    if len(accepted) < count:
        return {"status": "INSUFFICIENT", "required": count, "available": len(accepted),
                "pairs": [], "rejections": rejected}
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(accepted), size=count, replace=False)
    return {"status": "CONSTRUCTED", "pairs": [accepted[int(i)] for i in chosen],
            "eligible_ids": [p["id"] for p in accepted], "rejections": rejected, "seed": seed}


def uncertainty_filter(pairs, fitted, joint_draws, gates, *, pair_tail_limit):
    """C3 plus an explicitly supplied cancellation limit; no new default."""
    if pair_tail_limit is None or pair_tail_limit <= 0:
        raise ValueError("G10: resolve the pair-level tail/cancellation criterion")
    if len(joint_draws) != gates["bootstrap"]["gate_B"] or any(p["cell"] != 2 for p in pairs):
        raise ValueError("C3 requires all joint pilot bootstrap draws and Cell 2 pairs")
    shifts = []
    for draw in joint_draws:
        model = {**fitted, "params": draw["params"]}
        shifts.append([predicted_gap({**p["recipient"], "a": p["donor_a"]}, model, gates)-predicted_gap(p["recipient"], model, gates) for p in pairs])
    shifts = np.asarray(shifts, float)
    aggregate = float(np.quantile(np.abs(shifts.mean(axis=1)), .95))
    tails = np.quantile(np.abs(shifts), .95, axis=0)
    passed = aggregate <= gates["cell2_filter"]["p95_abs_pred_shift_max"] and bool(np.all(tails <= pair_tail_limit))
    return {"decision": "PASS" if passed else "FAIL", "p95_absolute_aggregate_shift": aggregate,
            "pair_p95_absolute_shift": dict(zip([p["id"] for p in pairs], map(float, tails))),
            "pair_tail_limit": pair_tail_limit, "draws_sha256": digest(joint_draws)}


def certainty_pairs(rows, risky_b_pool, fitted, gates, *, iso_tolerance):
    if fitted["fit_splits"] != ["pilot"]:
        raise ValueError("Certainty construction requires pilot-only fits")
    result = []
    probability_required = Fraction(str(gates["behavior"]["certainty_effect"]["risky_b_probability"]))
    for row in rows:
        if len(row["b"]["outcomes"]) != 1:
            continue
        for candidate in risky_b_pool:
            lottery = Lottery.from_dict(candidate)
            if len(lottery.outcomes) != 2 or lottery.outcomes[0][0] != probability_required:
                continue
            if abs(value(row["b"], fitted["spec"]["family"], fitted["params"])-value(candidate, fitted["spec"]["family"], fitted["params"])) <= iso_tolerance:
                result.append({"id": digest([row["id"], candidate]), "sure": row,
                               "risky": {**row, "b": candidate}, "pilot_fit_sha256": digest(fitted)})
    return result

# Wiring: Constructs confirmatory donor/recipient contrasts from saved behavioral fits and
# declared pools for Step 1b. Called by econ_interp.stage0.runner.
"""Fit-dependent construction from declared donor pools, without model queries."""
from collections import Counter, defaultdict
from fractions import Fraction
from math import lcm
import numpy as np
from scipy.special import logit
from econ_interp.stage0.behavior.choice_models import value, outcome_value
from econ_interp.stage0.behavior.likelihood import predicted_shifts
from econ_interp.stage0.behavior.noise import probability
from econ_interp.shared.io import digest
from econ_interp.shared.lotteries import Lottery


# Same-format option A replacements with no cell restriction, for the DAS training pool.
DAS_POOL = "das"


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
    if cell == DAS_POOL:
        return set(r.outcomes) != set(d.outcomes)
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


def recipient_gap(row, fitted, gates, *, das=False):
    if not das and row.get("corrected_gap") is not None:
        return row["corrected_gap"]
    return predicted_gap(row, fitted, gates)


def constructed_options(recipient_a, cell, fitted, *, levels, maximum, iso_tolerance, rng):
    """Integer-dollar option A replacements on the design's probability levels, by contrast direction.

    Direction is the sign of the utility change in Cells 1 and 3 and of the
    maximum-payoff change in Cells 2 and 4. Order within a direction is random.
    """
    family, params = fitted["spec"]["family"], fitted["params"]
    if family not in {"crra", "rdu"}:
        raise ValueError("Constructed donors require the fitted gain-domain utility")
    recipient = Lottery.from_dict(recipient_a)
    if len(recipient.outcomes) != 2:
        return {}
    low, high = extrema(recipient_a)
    utility = np.asarray([outcome_value(float(x), family, params) for x in range(maximum+1)])
    base, base_low, base_high = value(recipient, family, params), *(outcome_value(float(x), family, params) for x in (low, high))
    lo, hi = np.triu_indices(maximum+1, k=1)
    scale = lcm(*(p.denominator for p in levels), *(p.denominator for p, _ in recipient.outcomes))
    recipient_p = next(p for p, x in recipient.outcomes if x == high)
    found = defaultdict(list)
    for level in levels:
        weight = (value(Lottery.two(level, maximum, 0), family, params)-utility[0])/(utility[-1]-utility[0])
        change = weight*utility[hi]+(1-weight)*utility[lo]-base
        far = np.abs(change)/(np.maximum(utility[hi], base_high)-np.minimum(utility[lo], base_low)) > iso_tolerance
        same_ev = int(level*scale)*hi+int((1-level)*scale)*lo == recipient.ev*scale
        if cell == 1:
            keep, direction = (hi == high) & far, change
        elif cell == 2:
            keep, direction = (hi != high) & ~far, hi-int(high)
        elif cell == 3:
            keep, direction = same_ev & far, change
        elif cell == 4:
            digits = (hi >= 10**(len(str(int(high)))-1)) & (hi < 10**len(str(int(high))))
            keep, direction = same_ev & (level < recipient_p) & (hi > high) & digits, hi-int(high)
        else:
            raise ValueError("Constructed donors cover Cells 1 to 4")
        for i in np.flatnonzero(keep):
            found[int(np.sign(direction[i]))].append((level, int(hi[i]), int(lo[i])))
    result = {}
    for sign, options in found.items():
        # Each direction keeps its own shuffled list; only the option records are built lazily.
        ordered = map(Lottery.two, *zip(*[options[int(i)] for i in rng.permutation(len(options))]))
        # The scalar relation stays authoritative over the vectorized screen.
        result[sign] = (a for a in map(Lottery.as_dict, ordered)
                        if cell_relation(recipient_a, a, cell, family, params, iso_tolerance=iso_tolerance,
                                         iso_metric="union_outcome_utility_range"))
    return result


def alternate(options, count, accept=lambda option: True):
    """Up to `count` accepted options, taking the contrast directions in turn."""
    pools = [iter(a for a in options[sign] if accept(a)) for sign in sorted(options, reverse=True)]
    chosen = []
    while pools and len(chosen) < count:
        pool = pools.pop(0)
        option = next(pool, None)
        if option is not None:
            chosen.append(option)
            pools.append(pool)
    return chosen


def construct_donors(recipient_a, cell, fitted, *, count, accept=lambda option: True, **settings):
    return alternate(constructed_options(recipient_a, cell, fitted, **settings), count, accept)


def presentation(row):
    return tuple(row[k] for k in ("split", "template", "frame", "a_first_sign", "a_label_sign"))


DIGIT_RULE = 'payoff_digit_counts'


def digit_pattern(option):
    """Digit counts of the payoffs (K1). Chances stay free, so the training pairs can change them."""
    return sorted(len(str(abs(int(x)))) for _, x in Lottery.from_dict(option).outcomes)


def select(recipients, donors, fitted, gates, *, cell, count, seed, iso_tolerance, iso_metric='raw', constructed=None,
           preferred_per_recipient=None, exact_splits=(), validate_whole_line=None):
    if fitted["fit_splits"] != ["pilot"]:
        raise ValueError("Pair design must use pilot-only fits")
    if iso_tolerance < 0 or count <= 0 or count % 2:
        raise ValueError("Declare pair tolerance and an even count, half per label assignment")
    if validate_whole_line is not None and (cell != DAS_POOL or constructed is not None or
            any(row['split'] != 'train' for row in (*recipients, *donors))):
        raise ValueError('Whole-line DAS must use formal train recipients and donors')
    accepted, rejected = [], Counter()
    fit_sha256 = digest(fitted)
    by_presentation = defaultdict(list)
    for donor in donors:
        key = presentation(donor)
        if validate_whole_line is not None:
            key += (donor['option_a_token_length'], tuple(digit_pattern(donor['a'])))
        by_presentation[key].append(donor)
    own = defaultdict(list)
    for donor in constructed or ():
        if donor["cell"] == cell:
            own[donor["split"], donor["problem_id"]].append(donor)
    for recipient in recipients:
        if any(k.startswith("observed") for k in recipient):
            raise ValueError("Pair construction must not receive model outcomes")
        if abs(recipient_gap(recipient, fitted, gates, das=cell == DAS_POOL)) > gates["behavior"]["near_indifference_abs_gap_max"]:
            rejected["near_indifference"] += 1
            continue
        if recipient["split"] == "train" and (recipient["frame"] != "canonical" or recipient["a_first_sign"] != 1):
            rejected["DEF-13_training_condition"] += 1
            continue
        exact = cell != DAS_POOL and recipient["split"] in exact_splits
        if constructed is None:
            if exact:
                raise ValueError("Exact span selection requires fully rendered constructed donors")
            key = presentation(recipient)
            if validate_whole_line is not None:
                key += (recipient['option_a_token_length'], tuple(digit_pattern(recipient['a'])))
            candidates = by_presentation[key]
            rejected["split_presentation_position_or_label_mismatch"] += len(donors)-len(candidates)
        else:
            # A donor built for this recipient changes option A and nothing else.
            candidates = [{**recipient, "a": d["a"],
                           "option_a_token_length": recipient["option_a_token_length"] if exact else d["option_a_token_length"],
                           "id": digest([recipient["id"], d["a"]]), "rank": d.get("rank", 0)}
                          for d in own[recipient["split"], recipient["problem_id"]]
                          if not exact or d.get("all_presentations_equal") is True]
        token_limit = 0 if exact else gates["stimuli"]["confounds"]["donor_recipient_token_len_diff_max"]
        for donor in candidates:
            if abs(donor["option_a_token_length"]-recipient["option_a_token_length"]) > token_limit:
                rejected["token_length"] += 1
            elif not cell_relation(recipient["a"], donor["a"], cell, fitted["spec"]["family"], fitted["params"], iso_tolerance=iso_tolerance, iso_metric=iso_metric):
                rejected["cell_relation"] += 1
            else:
                accepted.append((recipient, donor))
    by_label = {sign: [i for i, (r, _) in enumerate(accepted) if r["a_label_sign"] == sign] for sign in (1, -1)}
    summary = {"available": len(accepted), "available_by_label": {str(sign): len(v) for sign, v in by_label.items()},
               "available_recipient_problems": len({r["problem_id"] for r, _ in accepted}),
               "rejections": dict(sorted(rejected.items()))}
    if min(map(len, by_label.values())) < count//2:
        return {"status": "INSUFFICIENT", "required": count, "pairs": [], **summary}
    rng = np.random.default_rng(seed)
    if validate_whole_line is not None:
        validated = []
        for available in by_label.values():
            selected = []
            seen = set()
            for index in rng.permutation(available):
                pair = pair_record(*accepted[int(index)], fitted, gates, cell=cell, fit_sha256=fit_sha256,
                                   seed=seed, iso_metric=iso_metric, donor_source='design')
                if pair['id'] not in seen and validate_whole_line(pair):
                    selected.append(pair)
                    seen.add(pair['id'])
                    if len(selected) == count//2:
                        break
            if len(selected) != count//2:
                return {'status': 'INSUFFICIENT_RENDERED_SPANS', 'required': count, 'pairs': [], **summary}
            validated.extend(selected)
        return {'status': 'CONSTRUCTED', 'seed': seed, **summary,
                'pairs': [validated[i] for i in rng.permutation(count)]}
    picked = []
    for available in by_label.values():
        # D72: later donors only fill a label that the preferred donors leave short.
        preferred = [i for i in available if constructed is None or preferred_per_recipient is None
                     or accepted[i][1]["rank"] < preferred_per_recipient]
        if len(preferred) >= count//2:
            picked.extend(rng.choice(preferred, size=count//2, replace=False))
        else:
            extra = sorted(set(available)-set(preferred))
            picked.extend([*preferred, *rng.choice(extra, size=count//2-len(preferred), replace=False)])
    chosen = rng.permutation(picked)
    if constructed is not None and preferred_per_recipient is not None:
        summary["pairs_from_extra_donors"] = sum(accepted[int(i)][1]["rank"] >= preferred_per_recipient for i in chosen)
    return {"status": "CONSTRUCTED", "seed": seed, **summary, "pairs": [
        pair_record(*accepted[int(i)], fitted, gates, cell=cell, fit_sha256=fit_sha256, seed=seed,
                    iso_metric=iso_metric, donor_source="design" if constructed is None else "constructed")
        for i in chosen]}


def pair_record(recipient, donor, fitted, gates, *, cell, fit_sha256, **evidence):
    swapped = {**recipient, "a": donor["a"]}
    return {"id": digest([recipient["id"], donor["id"], cell, fit_sha256]), "cell": cell, "analysis": "primary",
            "recipient": recipient, "donor_a": donor["a"], "donor_problem_id": donor["problem_id"],
            "donor_token_length": donor["option_a_token_length"],
            "predicted_change": predicted_gap(swapped, fitted, gates)-predicted_gap(recipient, fitted, gates),
            "pilot_fit_sha256": fit_sha256, **evidence}


def other_presentations(pairs, rows, fitted, gates, *, exact_splits=()):
    """Repeat selected pairs in the remaining templates and listing orders for secondary reporting."""
    def key(row):
        return row["problem_id"], row["item_index"], row["a_label_sign"]
    needed = {key(p["recipient"]) for p in pairs}
    variants = defaultdict(list)
    for row in rows:
        if key(row) in needed:
            variants[key(row)].append(row)
    result = []
    for pair in pairs:
        base = pair["recipient"]
        for row in variants[key(base)]:
            if row["frame"] != base["frame"] or (row["template"], row["a_first_sign"]) == (base["template"], base["a_first_sign"]):
                continue
            if abs(predicted_gap(row, fitted, gates)) > gates["behavior"]["near_indifference_abs_gap_max"]:
                continue
            change = predicted_gap({**row, "a": pair["donor_a"]}, fitted, gates)-predicted_gap(row, fitted, gates)
            lengths = {"donor_token_length": row["option_a_token_length"]} if row["split"] in exact_splits else {}
            result.append({**pair, **lengths, "id": digest([pair["id"], row["id"]]), "analysis": "secondary",
                           "primary_pair_id": pair["id"], "recipient": row, "predicted_change": change})
    return result


def uncertainty_filter(pairs, fitted, joint_draws, gates, *, pair_tail_limit):
    """C3 plus an explicitly supplied cancellation limit; no new default."""
    if pair_tail_limit is None or pair_tail_limit <= 0:
        raise ValueError("G10: resolve the pair-level tail/cancellation criterion")
    if len(joint_draws) != gates["bootstrap"]["gate_B"] or any(p["cell"] != 2 for p in pairs):
        raise ValueError("C3 requires all joint pilot bootstrap draws and Cell 2 pairs")
    shifts = predicted_shifts([p["recipient"] for p in pairs], [{**p["recipient"], "a": p["donor_a"]} for p in pairs],
                              fitted["spec"], gates, joint_draws)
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

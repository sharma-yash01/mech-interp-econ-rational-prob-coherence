"""Formal payoff-only and chance-only pairs for the shared-direction transfer test."""

from collections import defaultdict
from fractions import Fraction
import math

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest
from econ_interp.shared.lotteries import Lottery


POOLS = ('payoff', 'chance')
CELLS = {pool: f'transfer_{pool}' for pool in POOLS}
SPLITS = ('train', 'validation', 'test')


def _parts(lottery):
    if len(lottery.outcomes) != 2:
        raise Blocked('Transfer pairs need two-outcome option A lotteries')
    return sorted(lottery.outcomes, key=lambda item: item[1], reverse=True)


def moved(recipient_a, donor_a):
    """Name the one quantity that changed. A mixed change is refused."""
    (p, high), (_, low) = _parts(Lottery.from_dict(recipient_a))
    (q, other_high), (_, other_low) = _parts(Lottery.from_dict(donor_a))
    if p == q and (high == other_high) != (low == other_low):
        return 'payoff'
    if p != q and (high, low) == (other_high, other_low):
        return 'chance'
    raise Blocked('A transfer pair must change one payoff or the chance, and nothing else')


def _shape(option):
    (p, high), (_, low) = _parts(Lottery.from_dict(option))
    return len(str(high)), len(str(low)), len(f'{float(p)*100:g}')


def replacements(recipient_a, grid):
    (p, high), (_, low) = _parts(Lottery.from_dict(recipient_a))
    payoffs = range(0, grid['payoff_max']+1, grid['payoff_step'])
    step = grid['probability_percent_step']
    options = [('payoff', Lottery.two(p, x, low)) for x in payoffs if x > low and x != high]
    options += [('payoff', Lottery.two(p, high, x)) for x in payoffs if x < high and x != low]
    options += [('chance', Lottery.two(Fraction(c, 100), high, low)) for c in range(step, 100, step)
                if Fraction(c, 100) != p]
    shape = _shape(recipient_a)
    return [(pool, option.as_dict()) for pool, option in options if _shape(option.as_dict()) == shape]


def construct(recipients, predict, *, grid, counts, bin_width, aligned):
    """Draw equal numbers from both pools within split, presentation, label and predicted-change bin.

    `aligned` runs the tokenizer, so it is called only when a pair is about to be selected.
    """
    if set(counts) != set(SPLITS) or bin_width <= 0:
        raise Blocked('Declare a transfer count for every split and a positive matching bin')
    strata = defaultdict(lambda: defaultdict(list))
    for row in recipients:
        if row['split'] not in SPLITS or len(row['a']['outcomes']) != 2:
            continue
        if {'logits', 'readout', 'score', 'activation'} & row.keys() or any(k.startswith('observed') for k in row):
            raise Blocked('Transfer construction accepts formal menus only')
        base = predict(row)
        for pool, donor in replacements(row['a'], grid):
            change = predict({**row, 'a': donor})-base
            if change == 0 or not math.isfinite(change):
                continue
            key = (row['split'], row['template'], row['frame'], row['b_type'], row['a_first_sign'],
                   row['a_label_sign'], math.floor(change/bin_width))
            strata[key][pool].append((digest(['transfer', pool, row['id'], donor]), row, donor, change))
    result = {}
    for split in SPLITS:
        queues = {key: {pool: iter(sorted(items[pool], key=lambda item: item[0])) for pool in POOLS}
                  for key, items in sorted(strata.items()) if key[0] == split and set(items) == set(POOLS)}
        rows, used = {pool: [] for pool in POOLS}, defaultdict(int)
        while queues and len(rows['payoff']) < counts[split]:
            for key in list(queues):
                if len(rows['payoff']) == counts[split]:
                    break
                drawn = [next((item for item in queues[key][pool] if aligned(item[1], item[2])), None) for pool in POOLS]
                if None in drawn:
                    del queues[key]
                    continue
                used[key] += 1
                for pool, (identifier, recipient, donor, change) in zip(POOLS, drawn, strict=True):
                    rows[pool].append({'id': identifier, 'cell': CELLS[pool], 'recipient': recipient, 'donor_a': donor,
                                       'donor_problem_id': recipient['problem_id'], 'formula_change': change})
        result[split] = {'rows': [row for pool in POOLS for row in rows[pool]],
                         'report': {'requested_per_pool': counts[split], 'selected_per_pool': len(rows['payoff']),
                                    'shortfall_per_pool': counts[split]-len(rows['payoff']),
                                    'strata': len(used)}}
    return result


def check(rows, split):
    """Recheck a saved pool before any fit or forward."""
    for row in rows:
        if row['recipient']['split'] != split or row['cell'] != CELLS[moved(row['recipient']['a'], row['donor_a'])]:
            raise Blocked(f'Invalid {split} transfer pair')
    if len({row['id'] for row in rows}) != len(rows):
        raise Blocked('Duplicate transfer pair')
    return {pool: [row for row in rows if row['cell'] == CELLS[pool]] for pool in POOLS}

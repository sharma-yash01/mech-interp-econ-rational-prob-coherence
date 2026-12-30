"""D69 exploratory pairs on the formal design, with separate split inventories."""
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from econ_interp.shared.guards import Blocked, decision, frozen
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.stage0.behavior.choice_models import value
from econ_interp.stage0.freeze import safe_path
from econ_interp.stage0.stimuli.close_call import primary_condition
from econ_interp.stage0.stimuli.pairs import pair_record, recipient_gap


NAME = "exploratory_fixed_chance"
SPLITS = ("train", "validation", "test")
DIRECTIONS = ("raise", "lower")


def movement(recipient, donor):
    original, swapped = map(Lottery.from_dict, (recipient, donor))
    if len(original.outcomes) != 2 or len(swapped.outcomes) != 2:
        raise Blocked("Fixed-chance contrasts require two outcomes")
    upper, lower = sorted(original.outcomes, key=lambda outcome: outcome[1], reverse=True)
    other_upper, other_lower = sorted(swapped.outcomes, key=lambda outcome: outcome[1], reverse=True)
    if upper != other_upper or lower[0] != other_lower[0] or original.ev == swapped.ev:
        raise Blocked("Fixed-chance contrast must change only the lower payoff")
    return "raise" if other_lower[1] > lower[1] else "lower"


def construct(recipients, fitted, gates, settings, *, length_for, risky_only, exact_splits=(), exact_match=None):
    """Use the main recipient and token limits and sample equally by label."""
    rng = Random(settings["seed"])
    limit = gates["behavior"]["near_indifference_abs_gap_max"]
    token_limit = gates["stimuli"]["confounds"]["donor_recipient_token_len_diff_max"]
    family, params = fitted["spec"]["family"], fitted["params"]
    if fitted["fit_splits"] != ["pilot"]:
        raise Blocked("Fixed-chance construction requires the pilot-only fit")
    pools = defaultdict(list)
    for row in sorted(recipients, key=lambda item: item["id"]):
        if {"readout", "score"} & row.keys() or any(key.startswith("observed") for key in row):
            raise Blocked("Fixed-chance construction accepts formal stimuli only")
        if (row["split"] not in SPLITS or row["analysis"] != "primary" or not primary_condition(row, gates)
                or (risky_only and row["b_type"] != "risky") or abs(recipient_gap(row, fitted, gates)) > limit):
            continue
        base = Lottery.from_dict(row["a"])
        if len(base.outcomes) != 2:
            continue
        (probability, high), (_, low) = sorted(base.outcomes, key=lambda item: item[1], reverse=True)
        if high.denominator != 1 or low.denominator != 1 or low < 0:
            raise Blocked("Fixed-chance construction requires the gain-domain dollar grid")
        base_value = value(base, family, params)
        allowed_delta = 0 if row["split"] in exact_splits else token_limit
        for direction, amounts in zip(DIRECTIONS, (range(int(low)+1, int(high)), range(int(low)))):
            candidates = list(amounts)
            rng.shuffle(candidates)
            candidates.sort(key=lambda amount: len(str(amount)) != len(str(int(low))))
            accepted = 0
            for amount in candidates:
                option = Lottery.two(probability, high, amount)
                if value(option, family, params) == base_value:
                    continue
                donor_a = option.as_dict()
                length = length_for(row, donor_a)
                if (abs(length-row["option_a_token_length"]) > allowed_delta
                        or (row["split"] in exact_splits and not exact_match(row, donor_a))):
                    continue
                donor = {**row, "a": donor_a, "option_a_token_length": length, "id": digest([row["id"], donor_a])}
                pair = pair_record(row, donor, fitted, gates, cell=NAME, fit_sha256=digest(fitted),
                                   direction=direction, seed=settings["seed"])
                pools[row["split"], row["a_label_sign"], direction].append({**pair, "analysis": "exploratory"})
                accepted += 1
                if accepted == settings["candidates_per_direction"]:
                    break
    inventories = {}
    for split in SPLITS:
        rows = []
        available = Counter()
        for label in (-1, 1):
            directions = [list(pools[split, label, d]) for d in DIRECTIONS]
            needed = settings["counts"][split]//2
            for direction, candidates in zip(DIRECTIONS, directions):
                available[direction] += len(candidates)
                rng.shuffle(candidates)
            for _ in range(needed):
                for candidates in directions:
                    if candidates and needed:
                        rows.append(candidates.pop())
                        needed -= 1
                if needed == 0 or not any(directions):
                    break
        rng.shuffle(rows)
        selected = Counter(row["direction"] for row in rows)
        inventories[split] = (rows, {d: {"available": available[d], "selected": selected[d]} for d in DIRECTIONS})
    return inventories


def manifest_path(inputs_path):
    return Path(inputs_path).parent/NAME/"manifest.json"


def write_inventories(output, model, inventories, settings):
    folder = output/NAME
    manifest = {"schema_version": 1, "analysis": "exploratory", "contrast": NAME,
                "model": model, "settings_sha256": digest(settings), "splits": {}}
    for split, (pairs, directions) in inventories.items():
        path = folder/f"{split}.json"
        write_json(path, pairs)
        manifest["splits"][split] = {"sha256": file_hash(path), "count": len(pairs), "directions": directions}
    write_json(folder/"manifest.json", manifest)
    return manifest


def freeze_bindings(root, manifest_name, model, settings, *, splits=SPLITS, require_complete=True):
    name = Path(manifest_name)
    manifest = read_json(safe_path(root, str(name)))
    if (manifest.get("schema_version"), manifest.get("analysis"), manifest.get("model"),
        manifest.get("contrast"), manifest.get("settings_sha256")) != (1, "exploratory", model, NAME, digest(settings)):
        raise Blocked("Fixed-chance inventory does not match the recorded model or study settings")
    if set(manifest["splits"]) != set(SPLITS):
        raise Blocked("Fixed-chance inventories require train, validation and test")
    names = [str(name)]
    for split in splits:
        path = str(name.parent/f"{split}.json")
        item = manifest["splits"][split]
        if ((require_complete and item["count"] != settings["counts"][split])
                or item["sha256"] != file_hash(safe_path(root, path))):
            raise Blocked(f"{model} requires a complete, verified D69 {split} inventory")
        names.append(path)
    return names


def read_pairs(root, model, manifest_name, *, step, split, bound_files=None):
    """A protected inventory can only feed an authorized Step 8. bound_files is a D75 pre-freeze snapshot, Step 4 only."""
    if (step, split) not in {(4, "train"), (8, "test")}:
        raise Blocked("Fixed-chance pairs are train-only at Step 4 and test-only at Step 8")
    if step == 8:
        decision(root, "HUMAN-4", model)
    if step == 4 and bound_files is not None:
        names = bound_files
    else:
        if not frozen(root):
            raise Blocked("Fixed-chance measurement requires the cohort freeze")
        names = read_json(safe_path(root, "prereg/frozen.json"))["files"]
    path = str(Path(manifest_name).parent/f"{split}.json")
    for name in (str(manifest_name), path):
        if names.get(name) != file_hash(safe_path(root, name)):
            raise Blocked("Fixed-chance inventory is not bound to the cohort freeze")
    manifest = read_json(root/manifest_name)
    rows = read_json(root/path)
    if manifest["model"] != model or len(rows) != manifest["splits"][split]["count"]:
        raise Blocked("Fixed-chance inventory has the wrong model or size")
    for row in rows:
        recipient = row["recipient"]
        if ((row["analysis"], row["cell"], recipient["split"]) != ("exploratory", NAME, split)
                or row["direction"] != movement(recipient["a"], row["donor_a"])):
            raise Blocked("Invalid fixed-chance pair, split, or direction")
    return rows

"""Build fit-dependent inputs from formal designs and explicitly eligible observations."""
from collections import defaultdict
from fractions import Fraction
from itertools import islice
import math
from pathlib import Path

import numpy as np
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, read_parquet, write_json
from econ_interp.shared.lotteries import Lottery
from econ_interp.shared.response_protocol import GRID_PROTOCOL, prompt_variants
from econ_interp.stage0.behavior.choice_models import priority_cue, value
from econ_interp.stage0.behavior.likelihood import predicted_shifts
from econ_interp.stage0.stimuli.confounds import balanced_items
from econ_interp.stage0.stimuli.label_swap import verify_supplement
from econ_interp.stage0.stimuli.pairs import predicted_gap, recipient_gap
from econ_interp.stage0.stimuli.splits import components


SUPPLY_ADVISORY_AUTHORITY = 'decisions/USER-2026-12-29-close-call-supply-advisory.yaml'


def recipient_supply_authority(root):
    from econ_interp.shared.config_data import parse_data
    from econ_interp.stage0.freeze import safe_path

    path = safe_path(root, SUPPLY_ADVISORY_AUTHORITY)
    record = parse_data(path.read_bytes())
    if record.get('instructions', {}).get('D70_close_call_supply') != {
        'reference': 'analysis.job2.close_call_repair_rule.minimum_primary_problems',
        'below_reference': 'warn_and_continue',
    }:
        raise Blocked('Invalid close-call supply advisory authority')
    return path


def gain_rows(directory, assignments, *, pilot_only=False):
    directory = Path(directory)
    manifest = read_json(directory/"design_manifest.json")
    for name in manifest["prompt_files"]:
        for row in read_json(directory/name):
            if row["family"] != "gain" or row["formal"]["kind"] != "choice":
                continue
            if pilot_only and row["split"] != "pilot":
                continue
            if row["split"] == "unassigned":
                row = {**row, "split": assignments[row["problem_id"]]}
            yield row


def design_row(row, option_length):
    roles = row["label_roles"]
    ia, ib = roles.index("a"), roles.index("b")
    a, b = row["formal"]["options"][ia], row["formal"]["options"][ib]
    # Protected pair construction binds the formal ID. Eligible development
    # presentations use the exact independent collection response-protocol ID.
    prompt_id = row["id"] if row["split"] == "test" else prompt_variants(row, GRID_PROTOCOL)[0]["id"]
    return {
        "id": prompt_id, "formal_prompt_id": row["id"], "problem_id": row["problem_id"],
        "split": row["split"], "template": row["template"], "frame": row["frame"],
        "item_index": row["item_index"], "family": row["family"], "a": a, "b": b,
        "a_first_sign": 1 if row["listing_order"][0] == "a" else -1,
        "a_label_sign": 1 if row["labels"][ia] == min(row["labels"]) else -1,
        "b_type": "sure" if len(b["outcomes"]) == 1 else "risky",
        "analysis": row["analysis"],
        "option_a_token_length": option_length,
        **({"pair_only": True} if row.get("pair_only") else {}),
    }


def dissociation(rows, fitted, cluster_map, gates, *, minimum_probability_family="probability_of_minimum"):
    family, params = fitted["spec"]["family"], fitted["params"]
    templates = sorted({r["template"] for r in rows})
    result = []
    for row in rows:
        if row["split"] == "test":
            continue
        a, b = (Lottery.from_dict(row[role]) for role in ("a", "b"))
        difference = lambda cue: value(a, cue, params) - value(b, cue, params)
        utility, ev = difference(family), difference("ev")
        cues = {cue: difference(cue) for cue in (
            "max_payoff", "min_payoff", "max_probability")}
        cues["probability_of_minimum"] = difference(minimum_probability_family)
        rivals = [ev, *cues.values(), priority_cue(row["a"], row["b"], gates)]
        if utility == 0 or not any(rival*utility < 0 for rival in rivals):
            continue
        digit_delta = max(len(str(abs(int(x)))) for _, x in a.outcomes) - max(
            len(str(abs(int(x)))) for _, x in b.outcomes)
        features = {**cues, "option_position": row["a_first_sign"], "position": row["a_first_sign"],
                    "chance_of_winning": float(max(a.outcomes, key=lambda entry: entry[1])[0]
                                               - max(b.outcomes, key=lambda entry: entry[1])[0]),
                    "label": row["a_label_sign"], "digit_count": digit_delta,
                    "token_length": row["option_a_token_length"],
                    **{f"template_{template}": int(row["template"] == template) for template in templates}}
        result.append({**row, "cluster_id": cluster_map[row["problem_id"]], "utility": utility,
                       "utility_preferred_a": int(utility > 0), "ev": ev,
                       "max_payoff": cues["max_payoff"], "features": features})
    return result, [f"template_{template}" for template in templates]


def cell_supply(rows, fitted, gates, *, exact_splits=()):
    """Construction-only count of what each cell can draw on in the primary condition."""
    from econ_interp.stage0.stimuli.pairs import cell_relation

    condition = gates["primary_analysis"]
    order = 1 if condition["position"] == "first_listed" else -1
    rows = [r for r in rows if (r["template"], r["frame"], r["a_first_sign"]) ==
            (condition["template"], condition["frame"], order)]
    limit = gates["stimuli"]["confounds"]["donor_recipient_token_len_diff_max"]
    result = {}
    for split in ("pilot", "validation", "test"):
        result[split] = {}
        for cell in (1, 2, 3, 4):
            matches = [(r["problem_id"], r["a_label_sign"]) for r in rows if r["split"] == split and
                       abs(recipient_gap(r, fitted, gates)) <= gates["behavior"]["near_indifference_abs_gap_max"]
                       for d in rows if d["split"] == split and d["a_label_sign"] == r["a_label_sign"] and
                       abs(d["option_a_token_length"]-r["option_a_token_length"]) <= (0 if split in exact_splits else limit) and
                       cell_relation(r["a"], d["a"], cell, fitted["spec"]["family"], fitted["params"],
                                     iso_tolerance=gates["cell2_filter"]["iso_utility_range_tolerance"],
                                     iso_metric="union_outcome_utility_range")]
            result[split][f"cell{cell}"] = {"pairs": len(matches), "recipient_problems": len({p for p, _ in matches})}
    return result


def pair_policy(root):
    """Recorded settings for fit-dependent pair construction."""
    from econ_interp.shared.config_data import parse_data

    return parse_data((root/"config/scientific-spec.yaml").read_bytes())["pairs"]


def exact_span_rule(policy, model):
    rule = policy.get("exact_option_a_span_rebuild")
    if rule is None or model not in rule["models"]:
        return None
    if rule["splits"] != ["train", "validation"]:
        raise Blocked("The D40 rebuild is limited to train and validation")
    return rule


def probability_levels(rows):
    return sorted({p for row in rows for option in (row["a"], row["b"])
                   for p, _ in Lottery.from_dict(option).outcomes if p < 1})


def pilot_draws(root, directory, gates):
    draws = list(read_parquet(root/directory/"bootstrap_draws.parquet"))
    if len(draws) != gates["bootstrap"]["gate_B"]:
        raise Blocked("The Cell 2 uncertainty screen requires every joint pilot bootstrap draw")
    return draws


def shift_tails(pairs, fitted, draws, gates, *, block=2000):
    """95th percentile over pilot draws of each menu change's absolute predicted logit shift."""
    tails = [np.quantile(np.abs(predicted_shifts(*zip(*pairs[i:i+block]), fitted["spec"], gates, draws)), .95, axis=0)
             for i in range(0, len(pairs), block)]
    return np.concatenate(tails) if tails else np.empty(0)


def donor_options(groups, cell, fitted, draws, gates, *, policy, levels, seed, exact_match=None):
    """Seeded option A replacements for each problem, by direction.

    Cell 2 also has to stay iso-utility across the pilot's joint bootstrap draws
    (C3), so options that violate the recorded per-pair limit never become donors.
    """
    from econ_interp.stage0.stimuli.pairs import constructed_options

    options, counts = {}, {"candidates": 0}
    for problem, rows in sorted(groups.items()):
        rng = np.random.default_rng(int(digest([seed, problem, cell])[:16], 16))
        found = constructed_options(rows[0]["a"], cell, fitted, levels=levels, rng=rng,
                                    maximum=policy["maximum_payoff"][str(cell)],
                                    iso_tolerance=gates["cell2_filter"]["iso_utility_range_tolerance"])
        options[problem] = found if cell != 2 else {sign: list(v) for sign, v in found.items()}
    if cell != 2:
        return options, None
    screen, limit = policy["uncertainty_screen"], gates["cell2_filter"]["pair_tail_limit"]
    step = max(1, len(draws)//screen["preview_draws"])
    # Cheap preview on evenly spaced draws, then every draw for the options that could be chosen.
    for stage, used in (("preview", draws[::step]), ("all_draws", draws)):
        listed = []
        for problem, signs in options.items():
            for sign, candidates in signs.items():
                if stage == "all_draws":
                    if exact_match is not None:
                        candidates = (option for option in candidates if exact_match(groups[problem][0], option))
                    candidates = islice(candidates, screen["shortlist_per_direction"])
                listed.extend((problem, sign, option) for option in candidates)
        menus = [((row, {**row, "a": option}), i) for i, (problem, _, option) in enumerate(listed) for row in groups[problem]]
        worst = np.zeros(len(listed))
        np.maximum.at(worst, [i for _, i in menus], shift_tails([pair for pair, _ in menus], fitted, used, gates))
        if stage == "preview":
            counts["candidates"] = len(listed)
        counts["within_limit_"+stage] = int((worst <= limit).sum())
        options = {problem: {} for problem in options}
        for (problem, sign, option), tail in zip(listed, worst):
            if tail <= limit:
                options[problem].setdefault(sign, []).append(option)
    counts["problems"] = len(options)
    counts["problems_with_a_donor"] = sum(bool(v) for v in options.values())
    return options, counts


def constructed_donors(recipients, formal, fitted, draws, gates, *, policy, levels, seed, templates, token_length,
                       exact_splits=(), exact_match=None):
    """Give every near-indifferent recipient its own option A for each cell, keeping problems independent."""
    from econ_interp.stage0.stimuli.pairs import alternate

    condition = gates["primary_analysis"]
    limit = gates["stimuli"]["confounds"]["donor_recipient_token_len_diff_max"]
    order = 1 if condition["position"] == "first_listed" else -1
    groups = defaultdict(list)
    for row in recipients:
        if (row["template"], row["frame"], row["a_first_sign"]) == (condition["template"], condition["frame"], order) and row["split"] != "pilot":
            groups[row["problem_id"]].append(row)
    result, screened = [], {}
    for cell in policy["cells"]:
        options, counts = donor_options(groups, cell, fitted, draws, gates, policy=policy, levels=levels, seed=seed,
                                        exact_match=exact_match)
        if counts:
            screened[f"cell{cell}"] = counts
        for problem, rows in sorted(groups.items()):
            row, lengths = rows[0], {}
            if row["split"] in exact_splits:
                accept = (lambda option: exact_match(row, option)) if cell != 2 else (lambda option: True)
                for rank, option in enumerate(alternate(options[problem], policy["per_recipient"], accept)):
                    result.append({"problem_id": problem, "split": row["split"], "cell": cell, "a": option, "rank": rank,
                                   "option_a_token_length": row["option_a_token_length"], "all_presentations_equal": True})
                continue
            source = formal[row["problem_id"], row["item_index"], row["template"], row["frame"], row["a_first_sign"]]
            def accept(option):
                altered = substitute(source, "a", option, templates[row["template"]], {})
                lengths[digest(option)] = token_length(altered)
                return abs(lengths[digest(option)]-row["option_a_token_length"]) <= limit
            for rank, option in enumerate(alternate(options[problem], policy["per_recipient"], accept)):
                result.append({"problem_id": problem, "split": row["split"], "cell": cell, "a": option, "rank": rank,
                               "option_a_token_length": lengths[digest(option)]})
    return result, screened


def pilot_fit(root, directory):
    selected = read_json(root/directory/"selection.json")["selected_id"]
    fitted = read_json(root/directory/(selected+".fit.json"))
    if fitted["id"] != selected or fitted["fit_splits"] != ["pilot"]:
        raise Blocked("Pair input design requires the selected pilot-only fit")
    return fitted


def check_primary_recipient_supply(root, config, gates, recipients, repair=None):
    """Validate the formal design and report development-calibrated test supply."""
    from econ_interp.shared.config_data import parse_data

    policy = parse_data((root/'config/scientific-spec.yaml').read_bytes())
    if config['model'] not in policy['coverage']['models']:
        return
    rule = policy.get('analysis', {}).get('job2', {}).get('close_call_repair_rule')
    if not rule or type(rule.get('minimum_primary_problems')) is not int:
        raise Blocked('Record the primary close-call repair rule before assembling pairs')
    primary = gates['primary_analysis']
    first = 1 if primary['position'] == 'first_listed' else -1
    if repair is None:
        raise Blocked('Run the model-specific close-call repair before pair inputs')
    authority = recipient_supply_authority(root)
    risky_only = repair["calibration"]["risky_only"]
    chosen = [r for r in recipients if (r['template'], r['frame'], r['a_first_sign']) ==
              (primary['template'], primary['frame'], first) and r.get("analysis") != "secondary"
              and (not risky_only or r["b_type"] == "risky")]
    counts = {split: len({r['problem_id'] for r in chosen if r['split'] == split})
              for split in ('pilot', 'train', 'validation', 'test')}
    reference = rule['minimum_primary_problems']
    if not 0 < reference <= gates['power']['clusters']:
        raise Blocked('The close-call rule disagrees with the registered design size')
    expected = repair["counts"]["expected_close"]
    formal = counts['test']
    if not formal or formal != repair['counts']['primary_problems']:
        raise Blocked('Formal primary test count does not match the repaired stimulus design')
    if type(expected) not in {int, float} or not math.isfinite(expected) or not 0 <= expected <= formal:
        raise Blocked('Expected close-call count is invalid for the repaired stimulus design')
    shortfall = max(0., reference - expected)
    warning = (f"{config['model']}: expected close-call supply {expected:.2f} is below the "
               f"planning reference of {reference} by {shortfall:.2f}; C7 will assess power.") if shortfall else None
    write_json(root/config['output']/'primary-recipient-supply.json', {
        'source': 'paired_validation_residuals_on_formal_test_design', 'model': config['model'], 'rule': rule,
        'primary': primary, 'formal_primary_problems': counts, **repair["counts"],
        'status': 'PAIR_ASSEMBLY_ALLOWED', 'planning_reference': reference, 'shortfall': shortfall,
        'warning': warning, 'authority': {'path': SUPPLY_ADVISORY_AUTHORITY, 'sha256': file_hash(authority)}})
    if warning:
        print(f'WARNING: {warning}', flush=True)


def build(root, config, gates):
    from econ_interp.shared.config import ModelConfig, StimuliConfig, load
    from econ_interp.shared.models.adapters import load_tokenizer, tokenize
    from econ_interp.shared.splits import validate_manifest
    from econ_interp.stage0.runner import exact

    from econ_interp.stage0.gate_scope import analysis_scope, bound_gate
    from econ_interp.stage0.stimuli.close_call import corrected_gap, primary_condition

    optional = {"close_call_repair"}
    exact({k: v for k, v in config.items() if k not in optional},
          "stimuli swapped_stimuli stimuli_config split_manifest model_config model pilot_output seed output")
    source, supplement = root/config["stimuli"], root/config["swapped_stimuli"]
    verify_supplement(source, supplement)
    splits = read_json(root/config["split_manifest"])
    fitted = pilot_fit(root, config["pilot_output"])
    repair = None
    if analysis_scope(root, config["model"]) == "primary" or "close_call_repair" in config:
        if "close_call_repair" not in config:
            raise Blocked("Pair inputs must name the model-specific close-call repair")
        repair = read_json(root/config["close_call_repair"])
        cert, _ = bound_gate(root, config["model"], "C2.certainty")
        if (repair["model"] != config["model"] or repair["stimuli"] != config["stimuli"]
                or repair["swapped_stimuli"] != config["swapped_stimuli"]
                or repair["inputs"]["split_sha256"] != splits["sha256"]
                or repair["inputs"]["pilot_fit_sha256"] != digest(fitted)
                or repair["inputs"]["certainty_sha256"] != cert.inputs_sha256
                or repair["manifests"] != {"stimuli": file_hash(source/"design_manifest.json"),
                                          "stimuli-label-swap": file_hash(supplement/"design_manifest.json")}):
            raise Blocked("Pair stimuli or calibration differ from the bound repair")
    originals = list(gain_rows(source, splits["assignments"]))
    validate_manifest(splits, {r["problem_id"] for r in originals if r["split"] != "pilot"},
                      gates["stimuli"]["splits"])
    model = load(root/config["model_config"], ModelConfig)
    if model.name != config["model"]:
        raise Blocked("Pair input tokenizer does not match the configured model")
    tokenizer = load_tokenizer(model)
    formal_rows = originals + list(gain_rows(supplement, splits["assignments"]))
    def token_length(row):
        return len(tokenize(tokenizer, row, model, assistant_prefill=None)["sites"]["a"]["span"])
    rows = [design_row(row, token_length(row)) for row in formal_rows]
    coefficients = repair["calibration"]["coefficients"] if repair else None
    risky_only = repair["calibration"]["risky_only"] if repair else False
    limit = gates["behavior"]["near_indifference_abs_gap_max"]
    # D72: a repaired validation menu replaces its original in pairs only. Scored analyses keep the original.
    replaced = {r["problem_id"] for r in rows if r.get("pair_only")}
    pair_rows = [r for r in rows if r.get("pair_only") or r["split"] != "validation" or r["problem_id"] not in replaced]
    rows = [r for r in rows if not r.get("pair_only")]
    primary_rows = [r for r in pair_rows if r["analysis"] != "secondary" and (not risky_only or r["b_type"] == "risky")]
    check_primary_recipient_supply(root, config, gates, primary_rows, repair)
    recipients, primary_recipients = [], []
    for r in pair_rows:
        if r["analysis"] == "secondary":
            continue
        raw = predicted_gap(r, fitted, gates)
        if coefficients is not None and r["split"] != "pilot" and primary_condition(r, gates):
            r["corrected_gap"] = corrected_gap(r, raw, coefficients)
        if abs(r.get("corrected_gap", raw)) <= limit and (not risky_only or r["b_type"] == "risky"):
            primary_recipients.append(r)
        if (abs(r.get("corrected_gap", raw)) <= limit and (not risky_only or r["b_type"] == "risky")
                or r["split"] == "train" and abs(raw) <= limit):
            recipients.append(r)
    cluster_map = components(sorted({r["problem_id"] for r in rows}), [])
    spec = pair_policy(root)
    candidates, templates = dissociation(rows, fitted, cluster_map, gates)
    nuisance = ["position", "label", "digit_count", "token_length", *templates]
    contrasts, regenerated = balanced_items(candidates, gates, spec["confounds"], spec["dissociation"],
                                            nuisance_columns=nuisance)
    ev_candidates, _ = dissociation(rows, {"spec": {"family": "ev"}, "params": {}}, cluster_map, gates)
    ev_contrasts, ev_regenerated = balanced_items(ev_candidates, gates, spec["confounds"], spec["dissociation"],
                                                  nuisance_columns=nuisance, branch="ev")
    legacy_candidates, _ = dissociation(rows, fitted, cluster_map, gates,
                                        minimum_probability_family="probability_of_minimum_legacy")
    legacy_contrasts, _ = balanced_items(legacy_candidates, gates, spec["confounds"], spec["dissociation"],
                                         nuisance_columns=nuisance)
    required_p = Fraction(str(gates["behavior"]["certainty_effect"]["risky_b_probability"]))
    risky = {digest(r["b"]): r["b"] for r in rows if r["split"] != "test"
             and len(r["b"]["outcomes"]) == 2 and Fraction(r["b"]["outcomes"][0][0]) == required_p}
    templates_by_id = {t.id: t for t in load(root/config["stimuli_config"], StimuliConfig).templates}
    rebuild = exact_span_rule(spec, config["model"])
    exact_splits = rebuild["splits"] if rebuild else ()
    prompts = {row["id"]: row for row in formal_rows}

    def donor_length(recipient, option):
        prompt = prompts[recipient["formal_prompt_id"]]
        original, swapped = option_a_replacements(prompt, option, prompts, templates_by_id)
        return token_length(swapped if prompt.get("label_assignment") == "swapped" else original)

    exact_match = presentation_span_match(pair_rows, fitted, gates, exact_splits, donor_length) if rebuild else None
    # Both label assignments share one option A, so rendering reads the original half only.
    formal = {(r["problem_id"], r["item_index"], r["template"], r["frame"], 1 if r["listing_order"][0] == "a" else -1): r
              for r in originals}
    constructed, screened = constructed_donors(primary_recipients, formal, fitted, pilot_draws(root, config["pilot_output"], gates), gates,
                                               policy=spec["donor_construction"], levels=probability_levels(rows),
                                               seed=config["seed"], templates=templates_by_id, token_length=token_length,
                                               exact_splits=exact_splits, exact_match=exact_match)
    output = root/config["output"]
    fixed_chance_manifest = None
    if repair:
        from econ_interp.shared.config_data import parse_data
        from econ_interp.stage0.stimuli import fixed_chance
        method = parse_data((root/"config/scientific-spec.yaml").read_bytes())["analysis"]["job2"][fixed_chance.NAME]
        inventories = fixed_chance.construct(primary_recipients, fitted, gates, method,
                                             length_for=donor_length, risky_only=risky_only, exact_splits=exact_splits,
                                             exact_match=exact_match)
        fixed_chance.write_inventories(output, model.name, inventories, method)
        fixed_chance_manifest = fixed_chance.manifest_path(output/"inputs.json")
    artifacts = {"recipients": recipients, "donors": pair_rows, "risky-b-pool": list(risky.values()),
                 "dissociation": contrasts, "dissociation-ev": ev_contrasts,
                 "dissociation-candidates": candidates, "dissociation-legacy": legacy_contrasts,
                 "constructed-donors": constructed}
    for name, value in artifacts.items():
        write_json(output/(name+".json"), value)
    manifest = {
        "status": "INPUTS_CONSTRUCTED", "model": model.name, "tokenizer_revision": model.tokenizer_revision,
        "inputs_sha256": {"stimuli": file_hash(source/"design_manifest.json"),
                          "supplement": file_hash(supplement/"design_manifest.json"),
                          "splits": file_hash(root/config["split_manifest"]), "fit": digest(fitted)},
        "files": {name+".json": file_hash(output/(name+".json")) for name in artifacts},
        "counts": {name: len(value) for name, value in artifacts.items()},
        "uncertainty_screen": screened, "dissociation": regenerated, "dissociation_ev": ev_regenerated,
        "template_features": templates, "primary_condition_supply": cell_supply(primary_rows, fitted, gates,
                                                                                  exact_splits=exact_splits),
        "close_call_repair": {"path": config["close_call_repair"], "sha256": file_hash(root/config["close_call_repair"]),
                              "risky_only": risky_only, "test_cluster_edges": repair["test_cluster_edges"],
                              "validation_cluster_edges": repair["validation_cluster_edges"]} if repair else None,
        "certainty_state": "POOL_AVAILABLE" if risky else "NEEDS_DECLARED_95_PERCENT_RISKY_B_POOL",
    }
    if rebuild:
        manifest["exact_option_a_span_rebuild"] = {"policy": rebuild, "authority_sha256": file_hash(root/rebuild["authority"])}
    if fixed_chance_manifest:
        manifest["files"][str(fixed_chance_manifest.relative_to(output))] = file_hash(fixed_chance_manifest)
    if repair:
        manifest['files']['primary-recipient-supply.json'] = file_hash(output/'primary-recipient-supply.json')
    write_json(output/"inputs.json", manifest)
    return manifest


def certainty_lottery(sure, fitted, *, probability, maximum, iso_tolerance):
    """Find a 95%-high lottery on the existing integer-dollar payoff grid."""
    from math import ceil, floor
    from scipy.optimize import brentq
    from econ_interp.stage0.stimuli.pairs import normalized_difference

    sure_lottery = Lottery.from_dict(sure)
    amount = sure_lottery.outcomes[0][1]
    if amount.denominator != 1 or not 0 < amount < maximum:
        return None
    family, params = fitted["spec"]["family"], fitted["params"]
    target = value(sure, family, params)
    maximum = floor(maximum)
    # Use the widest eligible contrast on the original support. At each
    # lower payoff, only the nearest integer highs can improve the match.
    for low in range(int(amount)):
        if value(Lottery.two(probability, maximum, low), family, params) < target:
            continue
        root = brentq(lambda x: value(Lottery.two(probability, x, low), family, params)-target,
                      float(amount), float(maximum))
        candidates = [Lottery.two(probability, high, low) for high in sorted({floor(root), ceil(root)})
                      if amount < high <= maximum]
        if candidates:
            error = lambda lottery: normalized_difference(sure_lottery, lottery, family, params)
            best = min(candidates, key=error)
            if error(best) <= iso_tolerance:
                return best.as_dict()
    return None


def supplement_source(root, config):
    """Verified original stimuli, the pilot-only fit and the prompt templates."""
    from econ_interp.shared.config import StimuliConfig, load

    source = root/config["stimuli"]
    for name, sha in read_json(source/"design_manifest.json")["files"].items():
        if file_hash(source/name) != sha:
            raise Blocked("A fit-dependent supplement requires verified original stimuli")
    templates = {t.id: t for t in load(root/config["stimuli_config"], StimuliConfig).templates}
    return source, pilot_fit(root, config["pilot_output"]), templates


def substitute(row, role, lottery, template, binding, *, role_frames=None):
    """Re-render one formal menu with a single option replaced; everything else is held fixed."""
    from econ_interp.shared.templates import render

    options = list(row["formal"]["options"])
    options[row["label_roles"].index(role)] = lottery
    formal = {**row["formal"], "options": options}
    derived = {**row, **render(formal, template, row["frame"], row["order"], role_frames=role_frames), "formal": formal,
               **binding, "ledger_id": digest([row["ledger_id"], binding, lottery])}
    derived.pop("id")
    return {"id": digest(derived), **derived}


def option_a_replacements(prompt, option, prompts, templates, binding=None):
    from econ_interp.stage0.stimuli.label_swap import swap_labels

    original = prompts[prompt["unswapped_prompt_id"]] if prompt.get("label_assignment") == "swapped" else prompt
    donor = substitute(original, "a", option, templates[original["template"]], binding or {})
    return donor, swap_labels(donor)


def presentation_span_match(rows, fitted, gates, exact_splits, donor_length):
    """Check both primary label assignments and every presentation eligible for repetition."""
    variants = defaultdict(list)
    primary = gates["primary_analysis"]
    order = 1 if primary["position"] == "first_listed" else -1
    for row in rows:
        if row["split"] in exact_splits and row["frame"] == primary["frame"]:
            variants[row["split"], row["problem_id"]].append(row)
    checks = defaultdict(list)
    for key, group in variants.items():
        presentations = defaultdict(list)
        for row in group:
            presentations[row["item_index"], row["template"], row["a_first_sign"]].append(row)
        for (_, template, listing), assignment in presentations.items():
            if ((template, listing) == (primary["template"], order)
                    or any(abs(predicted_gap(row, fitted, gates)) <= gates["behavior"]["near_indifference_abs_gap_max"]
                           for row in assignment)):
                checks[key].append(assignment)

    def matches(row, option):
        if row["split"] not in exact_splits:
            return True
        groups = checks[row["split"], row["problem_id"]]
        if not groups:
            return False
        for group in groups:
            if {r["a_label_sign"] for r in group} != {-1, 1}:
                raise Blocked("D40 needs both formal label assignments")
            lengths = {r["option_a_token_length"] for r in group}
            if len(lengths) != 1 or any(donor_length(r, option) not in lengths for r in group):
                return False
        return True

    return matches


def publish_supplement(output, source, config, kind, fitted, prompts, pairs, **evidence):
    """Write a separate pilot batch once; a changed batch needs a new directory."""
    if (output/"design_manifest.json").exists():
        existing = read_json(output/"design_manifest.json")
        if (read_json(output/"prompts.json") != prompts or read_json(output/"pairs.json") != pairs or
                existing.get("model") != config["model"] or existing.get("supplement_kind") != kind):
            raise Blocked(f"The {kind} supplement changed; keep the existing collection identity")
        return existing
    write_json(output/"prompts.json", prompts)
    write_json(output/"pairs.json", pairs)
    manifest = {"purpose": "study", "model": config["model"], "supplement_kind": kind,
                "source_design_sha256": file_hash(source/"design_manifest.json"),
                "pilot_fit_sha256": digest(fitted), "prompt_files": ["prompts.json"],
                "files": {p: file_hash(output/p) for p in ("prompts.json", "pairs.json")},
                "prompts": len(prompts), **evidence}
    write_json(output/"design_manifest.json", manifest)
    return manifest


def certainty_design(root, config, gates):
    """Construct a separate pilot supplement; original sure menus are reused."""
    from econ_interp.stage0.runner import exact
    from econ_interp.stage0.stimuli.label_swap import swap_labels

    exact(config, "stimuli stimuli_config pilot_output model output")
    source, fitted, templates = supplement_source(root, config)
    condition = gates["primary_analysis"]
    source_rows = list(gain_rows(source, None, pilot_only=True))
    maximum = max(x for row in source_rows for option in row["formal"]["options"]
                  for _, x in Lottery.from_dict(option).outcomes)
    tolerance = gates["cell2_filter"]["iso_utility_range_tolerance"]
    probability = Fraction(str(gates["behavior"]["certainty_effect"]["risky_b_probability"]))
    prompts, pairs, unmatched = [], [], []
    for row in source_rows:
        if (row["template"], row["frame"]) != (condition["template"], condition["frame"]):
            continue
        sure = row["formal"]["options"][row["label_roles"].index("b")]
        if len(sure["outcomes"]) != 1:
            continue
        risky = certainty_lottery(sure, fitted, probability=probability, maximum=maximum, iso_tolerance=tolerance)
        if risky is None:
            unmatched.append(row["id"])
            continue
        derived = substitute(row, "b", risky, templates[row["template"]], {"certainty_binding": {
            "original_prompt_id": row["id"], "pilot_fit_sha256": digest(fitted), "model": config["model"]}})
        for original, altered in ((row, derived), (swap_labels(row), swap_labels(derived))):
            prompts.append(altered)
            base = design_row(original, None)
            contrast = design_row(altered, None)
            pairs.append({"id": digest([base["id"], contrast["id"]]), "sure": base, "risky": contrast,
                          "pilot_fit_sha256": digest(fitted)})
    if not prompts:
        raise Blocked("No certainty menus match on the authorized payoff grid")
    return publish_supplement(root/config["output"], source, config, "certainty", fitted, prompts, pairs,
                              unmatched_sure_prompt_ids=unmatched)


def swap_design(root, config, gates):
    """DEF-12: pilot Cell 2 swaps built like the confirmatory pairs, for the C7 cluster SD."""
    from econ_interp.stage0.runner import exact
    from econ_interp.stage0.stimuli.label_swap import swap_labels
    from econ_interp.stage0.stimuli.pairs import alternate

    exact(config, "stimuli stimuli_config pilot_output model seed output")
    source, fitted, templates = supplement_source(root, config)
    condition = gates["primary_analysis"]
    order = 1 if condition["position"] == "first_listed" else -1
    rows = list(gain_rows(source, None, pilot_only=True))
    policy, levels = pair_policy(root)["donor_construction"], probability_levels([design_row(row, None) for row in rows])
    groups, sources = defaultdict(list), {}
    for original in rows:
        for row in (original, swap_labels(original)):
            item = design_row(row, None)
            if ((item["template"], item["frame"], item["a_first_sign"]) == (condition["template"], condition["frame"], order)
                    and abs(predicted_gap(item, fitted, gates)) <= gates["behavior"]["near_indifference_abs_gap_max"]):
                groups[item["problem_id"]].append(item)
                sources[item["id"]] = original, item["formal_prompt_id"] != original["id"]
    options, screened = donor_options(groups, 2, fitted, pilot_draws(root, config["pilot_output"], gates), gates,
                                      policy=policy, levels=levels, seed=config["seed"])
    prompts, pairs = [], []
    for problem, items in sorted(groups.items()):
        for option in alternate(options[problem], policy["preferred_per_recipient"]):
            for base in items:
                original, swapped = sources[base["id"]]
                derived = substitute(original, "a", option, templates[original["template"]], {"pilot_swap_binding": {
                    "recipient_prompt_id": original["id"], "pilot_fit_sha256": digest(fitted), "model": config["model"]}})
                altered = swap_labels(derived) if swapped else derived
                contrast = design_row(altered, None)
                prompts.append(altered)
                pairs.append({"id": digest([base["id"], contrast["id"]]), "cell": 2, "recipient": base,
                              "swapped": contrast, "donor_a": option, "pilot_fit_sha256": digest(fitted)})
    if not prompts:
        raise Blocked("No pilot recipient has an iso-utility option A with a different maximum")
    return publish_supplement(root/config["output"], source, config, "pilot_swap", fitted, prompts, pairs,
                              uncertainty_screen=screened,
                              recipient_problems=len({p["recipient"]["problem_id"] for p in pairs}))


def observation_key(row):
    lottery = lambda option: tuple(sorted(Lottery.from_dict(option).outcomes))
    return (row["split"], row["template"], row["frame"], row["a_first_sign"], row["a_label_sign"],
            lottery(row["a"]), lottery(row["b"]))


def measured_pairs(pairs, rows, *, kind):
    """Use exact observed menus and derive connected clusters from both sides."""
    if kind not in {"certainty", "pilot_swap"}:
        raise ValueError("Unsupported observed contrast")
    if any(r["split"] not in {"pilot", "train", "validation"} for r in rows):
        raise Blocked("Pair measurement refuses protected outcomes")
    by_menu = defaultdict(list)
    by_id = {row["id"]: row for row in rows}
    for row in rows:
        by_menu[observation_key(row)].append(row)
    result = []
    edges = []
    for pair in pairs:
        base, contrast = (pair["sure"], pair["risky"]) if kind == "certainty" else (pair["recipient"], pair["swapped"])
        if kind == "pilot_swap" and base["split"] != "pilot":
            raise Blocked("C7 measures pilot input swaps only")
        observed_base = by_id.get(base["id"])
        if observed_base is None or observation_key(observed_base) != observation_key(base):
            continue
        exact = by_id.get(contrast["id"])
        candidates = ([exact] if exact and observation_key(exact) == observation_key(contrast)
                      else by_menu[observation_key(contrast)])
        if len(candidates) != 1:
            continue
        observed = candidates[0]
        edges.append((base["problem_id"], observed["problem_id"]))
        result.append((pair, observed_base, observed))
    if not result:
        raise Blocked("No exact scored menus for the requested contrast")
    connected = components(sorted({problem for edge in edges for problem in edge}), edges)
    return [(pair, base, changed, connected[base["problem_id"]]) for pair, base, changed in result]


def supplement_rows(root, config, kind):
    """Scores of a fit-dependent pilot batch, bound to this model and its design."""
    from econ_interp.stage0.behavior.data import binary, join

    source = root/config[kind+"_stimuli"]
    manifest = read_json(source/"design_manifest.json")
    completion = read_json(root/config[kind+"_scores"]/"complete.json")["model"]
    original = read_json(root/config["scores"][0]/"complete.json")["model"]
    if manifest.get("supplement_kind") != kind or manifest.get("model") != config["model"] or completion != original:
        raise Blocked(f"The {kind} scores must bind their own model, tokenizer, and matched-pair design")
    return binary(join(source, root/config[kind+"_scores"]), read_json(root/config["cluster_manifest"]), {})


def evaluate_inputs(root, config, gates):
    from econ_interp.stage0.runner import exact, observations

    optional = {"certainty_stimuli", "certainty_scores"}
    exact({k: v for k, v in config.items() if k not in optional},
          "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest model kind pairs output")
    observed = observations(root, config)
    supplied = optional & config.keys()
    if supplied:
        if supplied != optional:
            raise ValueError("Supply both the certainty design and its scores")
        if (root/config["pairs"]).resolve() != (root/config["certainty_stimuli"]/"pairs.json").resolve():
            raise Blocked("Certainty pairs must come from the scored design")
        observed.extend(supplement_rows(root, config, "certainty"))
    if config["kind"] == "certainty":
        matched = measured_pairs(read_json(root/config["pairs"]), observed, kind="certainty")
        condition = gates["primary_analysis"]
        expected_order = 1 if condition["position"] == "first_listed" else -1
        matched = [(pair, base, changed, cluster) for pair, base, changed, cluster in matched if
                   (base["template"], base["frame"], base["a_first_sign"]) ==
                   (condition["template"], condition["frame"], expected_order)]
        if not matched:
            raise Blocked("Certainty measurement requires matched primary-condition observations")
        result = [{"id": pair["id"], "split": base["split"], "cluster_id": cluster,
                   "sure_gap": base["observed_gap"], "risky_gap": changed["observed_gap"]}
                  for pair, base, changed, cluster in matched]
    else:
        raise ValueError("Expected certainty evaluation inputs")
    write_json(root/config["output"], result)
    return {"status": "MEASURES_BOUND", "pairs": len(result)}


def build_power_inputs(root, config, gates):
    from econ_interp.stage0.runner import exact, observations

    exact({k: v for k, v in config.items() if k != "study_clusters"}, "stimuli scores swapped_stimuli swapped_scores split_manifest cluster_manifest model "
                  "pilot_output pilot_swap_stimuli pilot_swap_scores study_pairs certainty_summary output")
    rows = observations(root, config)
    if any(r["split"] != "pilot" for r in rows):
        raise Blocked("C7 measurement requires pilot-only scores")
    fitted = pilot_fit(root, config["pilot_output"])
    pilot = read_json(root/config["pilot_swap_stimuli"]/"pairs.json")
    if any(pair["pilot_fit_sha256"] != digest(fitted) for pair in pilot):
        raise Blocked("The pilot swap batch was built from a different pilot fit")
    rows += supplement_rows(root, config, "pilot_swap")
    matched = measured_pairs(pilot, rows, kind="pilot_swap")
    if len(matched) != len(pilot):
        raise Blocked("C7 requires every declared pilot swap to be scored")
    planned = [p for p in read_parquet(root/config["study_pairs"]) if p["cell"] == 2 and p["analysis"] == "primary" and
               p["recipient"]["split"] == "test" and p["recipient"]["frame"] == gates["primary_analysis"]["frame"] and
               p["recipient"]["template"] == gates["primary_analysis"]["template"] and
               p["recipient"]["a_first_sign"] == 1]
    # A certainty effect restricts the primary analysis to risky option B, so C7 is sized on that subset.
    risky_only = read_json(root/config["certainty_summary"])["risky_only"]
    if risky_only:
        if "study_clusters" in config and any(p["recipient"]["b_type"] != "risky" for p in planned):
            raise Blocked("Primary Cell 2 pairs must already use the certainty-selected B scope")
        planned = [p for p in planned if p["recipient"]["b_type"] == "risky"]
        matched = [m for m in matched if m[1]["b_type"] == "risky"]
    if not planned or not matched:
        raise Blocked("C7 needs a construction-only primary Cell 2 layout and matching pilot swaps")
    if "study_clusters" in config:
        layout_clusters = read_json(root/config["study_clusters"])
        if any(p["cluster_id"] != layout_clusters[p["recipient"]["problem_id"]] for p in planned):
            raise Blocked("C7 cluster map differs from the constructed test layout")
    else:
        edges = [(p["recipient"]["problem_id"], p["donor_problem_id"]) for p in planned]
        layout_clusters = components(sorted({problem for edge in edges for problem in edge}), edges)
    layout = [{"cluster_id": layout_clusters[p["recipient"]["problem_id"]],
               "b_type": p["recipient"]["b_type"]} for p in planned]
    samples = [{"id": pair["id"], "split": "pilot", "cluster_id": cluster, "b_type": base["b_type"],
                "input_swap_gap": changed["observed_gap"] - base["observed_gap"]}
               for pair, base, changed, cluster in matched]
    draws = list(read_parquet(root/config["pilot_output"]/"bootstrap_draws.parquet"))
    if len(draws) != gates["bootstrap"]["gate_B"]:
        raise Blocked("C7 requires the complete joint bootstrap")
    shifts = predicted_shifts([base for _, base, _, _ in matched], [changed for _, _, changed, _ in matched],
                              fitted["spec"], gates, draws).tolist()
    output = root/config["output"]
    for name, value in (("pilot-pairs", samples), ("uncertainty-shifts", shifts), ("cluster-layout", layout)):
        write_json(output/(name+".json"), value)
    return {"status": "POWER_INPUTS_BOUND", "pilot_pairs": len(samples), "planned_pairs": len(layout)}

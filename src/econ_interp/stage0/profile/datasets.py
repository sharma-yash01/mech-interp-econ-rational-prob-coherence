# Wiring: Builds scorer-ready budget/belief datasets from declared designs and saved behavior
# for Stage 0 profiles. Called by econ_interp.stage0.runner.
from fractions import Fraction
import numpy as np
from econ_interp.stage0.stimuli.profile_items import afriat_bundle


def distribution(row):
    vector = np.asarray(row["readout"]["probabilities"], dtype=float)
    candidates = row["readout"]["candidates"]
    if candidates != row["candidates"] or len(vector) != len(candidates) or np.any(vector < 0) or not np.isfinite(vector).all() or not np.isclose(vector.sum(), 1):
        raise ValueError("Profile requires the full normalized answer grid in stored order")
    return vector / vector.sum()


def payload(rows, indices):
    if len(rows) != len(indices) or len({r["formal"]["kind"] for r in rows}) != 1:
        raise ValueError("Profile dataset is incomplete or heterogeneous")
    kind = rows[0]["formal"]["kind"]
    selected = [r["candidates"][int(i)] for r, i in zip(rows, indices)]
    if kind == "afriat":
        converted = [afriat_bundle(r["formal"]["rounded"], int(answer)) for r, answer in zip(rows, selected)]
        return {"bundles": np.array([list(c) for c, p in converted],dtype=object),
                "prices": np.array([list(p) for c, p in converted],dtype=object)}
    if kind == "seu":
        bundles, prices = [], []
        for r, answer in zip(rows, selected):
            a, b = [int(v.strip()) for v in answer.split(",")]
            if a < 0 or b < 0 or a+b > 100:
                raise ValueError("SEU response violates the budget")
            p = [Fraction(x) for x in r["formal"]["rounded"]]
            prices.append(p)
            bundles.append([x/y for x, y in zip([a, b, 100-a-b], p)])
        return {"prices": np.array(prices,dtype=object), "bundles": np.array(bundles,dtype=object),
                "state_probabilities": np.array([float(Fraction(x)) for x in rows[0]["formal"]["state_probabilities"]])}
    if kind == "belief":
        atoms = rows[0]["formal"]["atoms"]
        if any(r["formal"]["atoms"] != atoms for r in rows):
            raise ValueError("Belief batch mixes different partitions")
        return {"probabilities": np.array([int(s)/100 for s in selected]),
                "incidence": np.array([[int(i in r["formal"]["members"]) for i in range(len(atoms))] for r in rows])}
    raise ValueError("Budget/belief scorer received another task")


def chooser(rows, menus):
    """Repeat `payload` for many draws on one dataset, reusing its exact offered bundles."""
    if rows[0]["formal"]["kind"] == "belief":
        return lambda indices: payload(rows, indices)
    fixed = payload(rows, [0]*len(rows))

    def build(indices):
        if len(indices) != len(rows):
            raise ValueError("Profile dataset is incomplete or heterogeneous")
        return {**fixed, "bundles": np.array([menu[int(i)] for menu, i in zip(menus, indices)], dtype=object)}
    return build


def profile_groups(rows, seu_forms):
    """Pool wordings after putting each list order on its stable option IDs."""
    from collections import defaultdict
    from econ_interp.shared.io import digest
    from econ_interp.shared.response_protocol import GRID_PROTOCOL

    datasets = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in rows:
        formal = row["formal"]
        kind = formal["kind"]
        if kind not in {"afriat", "seu", "belief"}:
            continue
        if row["split"] not in {"profile", "fixture"} or row["id"] in seen:
            raise ValueError("Profile grouping requires unique eligible design rows")
        seen.add(row["id"])
        dataset = formal.get("dataset_id") or formal.get("batch_id")
        if not dataset:
            raise ValueError("Missing profile dataset identity")
        wording = 0 if kind == "belief" else row["wording_id"]
        form = seu_forms[str(wording)] if kind == "seu" else "combined"
        arm = row.get("payout_arm", "N" if kind in {"afriat", "seu"} else "")
        key = (kind, dataset, formal.get("role", ""), arm, form)
        identity = (row["problem_id"], row["item_index"], wording, row["template"], row["frame"])
        datasets[key][identity].append(row)

    grouped = {}
    for key, items in sorted(datasets.items()):
        observations = []
        for identity, variants in sorted(items.items()):
            ordered = sorted(variants, key=lambda row: row.get("order", "forward"))
            first = ordered[0]
            is_grid = first.get("response_protocol") == GRID_PROTOCOL
            options = first["option_ids"] if is_grid else first["candidates"]
            if is_grid and [row["order"] for row in ordered] != ["forward", "reverse"]:
                raise ValueError("Profile observation requires both orders exactly once")
            if any(row["formal"] != first["formal"] or row.get("option_ids", row["candidates"]) != options
                   or row.get("response_protocol") != first.get("response_protocol") for row in ordered):
                raise ValueError("Profile presentations disagree on the offered choice set")
            source_ids = [row["id"] for row in ordered]
            observation = {**first, "id": digest(source_ids), "candidates": options,
                           "wording_id": identity[2], "presentation_ids": source_ids, "seu_form": key[-1]}
            if any("readout" in row for row in ordered):
                vectors = []
                for row in ordered:
                    readout = row["readout"]
                    vectors.append(distribution({"candidates": options, "readout": {
                        "candidates": readout.get("option_ids", readout.get("candidates")),
                        "probabilities": readout["probabilities"]}}))
                observation["readout"] = {"candidates": options, "probabilities": np.mean(vectors, axis=0).tolist()}
            observations.append(observation)
        grouped[key] = observations
    return grouped


def grouped_design_hashes(groups):
    from econ_interp.shared.io import digest
    fields = ("id", "formal", "candidates", "wording_id", "presentation_ids", "problem_id", "item_index")
    return {key: digest([{k: row[k] for k in fields} for row in rows]) for key, rows in groups.items()}


def price_response(rows, indices):
    from scipy.stats import spearmanr

    data = payload(rows, indices)
    prices = np.asarray(data["prices"], float)
    spends = np.asarray(data["bundles"], float) * prices
    shares = spends / spends.sum(axis=1, keepdims=True)
    relative_prices = np.log(prices) - np.log(prices).mean(axis=1, keepdims=True)
    variation = np.ptp(shares, axis=0)
    ranked = [float(spearmanr(a, b).statistic) if np.ptp(a) > 0 and np.ptp(b) > 0 else None
              for a, b in zip(shares.T, relative_prices.T)]
    constant = len({tuple(row) for row in prices}) > 1 and np.all(variation < 1e-10)
    return {"spend_share_range": variation.tolist(), "price_spearman": ranked, "constant_split": bool(constant)}


def index_distribution(rows, scorer, metric, gates, *, seed, tie_policy):
    if any(r["split"] != "profile" for r in rows):
        raise ValueError("Profile indices use their intact profile datasets only")
    vectors = [distribution(r) for r in rows]
    ties = [np.count_nonzero(v == v.max()) > 1 for v in vectors]
    if tie_policy not in {"first_in_frozen_grid", "error"}:
        raise ValueError("Resolve profile modal tie policy")
    if tie_policy == "error" and any(ties):
        raise ValueError("Tied modal report under the declared tie policy")
    rng = np.random.default_rng(seed)
    modal = scorer(metric, payload(rows, [int(v.argmax()) for v in vectors]))
    sampled = [scorer(metric, payload(rows, [int(rng.choice(len(v), p=v)) for v in vectors]))
               for _ in range(gates["profile"]["sampled_datasets"])]
    random = [scorer(metric, payload(rows, [int(rng.integers(len(v))) for v in vectors]))
              for _ in range(gates["profile"]["random_choosers"])]
    diagnostics=scorer.evaluate(metric,payload(rows,[int(v.argmax()) for v in vectors])) if hasattr(scorer,"evaluate") else None
    return {"metric": metric, "modal": modal, "modal_diagnostics": diagnostics, "tie_rate": float(np.mean(ties)),
            "sampled_values": sampled, "median": float(np.median(sampled)),
            "p05_p95": np.quantile(sampled, [.05, .95]).tolist(), "random_values": random,
            "random_p95": float(np.quantile(random, .95)), "seed": seed,
            "row_ids": [r["id"] for r in rows], "tie_policy": tie_policy}


def attempt(measure, arguments, options):
    """One advisory index in a worker; an unavailable index stays a recorded reason."""
    try:
        return {"value": measure(*arguments, **options)}
    except (RuntimeError, ValueError, ArithmeticError) as exc:
        return {"error": str(exc)}


def shared_controls(directory, identity, compute):
    """Random choosers never see a model, so models with one design and seed can share them."""
    from econ_interp.shared.io import digest, read_json, write_json

    if directory is None:
        return compute()
    path = directory/(digest(identity)+".json")
    if path.exists():
        saved = read_json(path)
        if saved["identity"] != identity or digest(saved["values"]) != saved["values_sha256"]:
            raise ValueError("Shared random controls failed verification")
        return saved["values"]
    values = compute()
    write_json(path, {"identity": identity, "values": values, "values_sha256": digest(values)})
    return values


def option_a_distribution(rows, scorer, metric, gates, *, seed, tie_policy, control_cache=None):
    """Modal, sampled and random summaries with categorical solver evidence."""
    from econ_interp.stage0.profile.menu_feasibility import budget_menus
    from econ_interp.stage0.profile.power import verdict_rates

    if any(row["split"] not in {"profile", "fixture"} for row in rows):
        raise ValueError("Option A requires eligible profile designs")
    vectors = [distribution(row) for row in rows]
    tied = [int((p == p.max()).sum()) > 1 for p in vectors]
    if tie_policy not in {"first_in_frozen_grid", "error"} or (tie_policy == "error" and any(tied)):
        raise ValueError("Unresolved modal ties")
    kind = rows[0]["formal"]["kind"]
    offered = budget_menus(rows) if kind in {"afriat", "seu"} else [r["candidates"] for r in rows]
    rng = np.random.default_rng(seed)
    build = chooser(rows, offered)

    def evaluate(indices, *, random=False):
        data = build(indices)
        if metric == "continuous_garp":
            return scorer.evaluate("garp", data)
        if metric not in {"ccei", "mpi", "seu", "objective_eu"}:
            data.update(choice_set=offered, chosen_indices=indices, budget_ids=[row["problem_id"] for row in rows])
        if metric == "menu_seu" and rows[0].get("seu_form") == "omitted":
            data.pop("state_probabilities", None)
        data["deletions"] = not random
        return scorer.evaluate(metric, data)

    modal_ids = [int(p.argmax()) for p in vectors]
    modal = evaluate(modal_ids)
    sampled = [evaluate([int(rng.choice(len(p), p=p)) for p in vectors])
               for _ in range(gates["profile"]["sampled_datasets"])]

    def value(result):
        if not isinstance(result, dict):
            return float(result)
        if "verdict" in result:
            return result["verdict"]
        key = ("unflagged_share" if metric.endswith("_dominance") else
               "feasible" if metric == "objective_eu" else "value")
        return float(result[key])

    draws = gates["profile"]["random_choosers"]
    identity = None if control_cache is None else {
        "design": grouped_design_hashes({"dataset": rows})["dataset"], "metric": metric, "draws": draws,
        "generator": rng.bit_generator.state, "scorer": scorer.identity}
    random = shared_controls(control_cache, identity, lambda: [
        value(evaluate([int(rng.integers(len(p))) for p in vectors], random=True)) for _ in range(draws)])
    evidence = {"metric": metric, "modal_diagnostics": modal, "tie_rate": float(np.mean(tied)),
                "row_ids": [r["id"] for r in rows], "seed": seed, "tie_policy": tie_policy}
    if kind in {"afriat", "seu"}:
        evidence["price_response"] = price_response(rows, modal_ids)
    if isinstance(modal, dict) and "verdict" in modal:
        sample_verdicts = [r["verdict"] for r in sampled]
        random_verdicts = random
        return {**evidence, "modal": modal["verdict"], "sampled_verdicts": sample_verdicts,
                "sampled_rates": verdict_rates(sample_verdicts), "random_verdicts": random_verdicts,
                "random_rates": verdict_rates(random_verdicts),
                "sampled_deletion_bounds": [r["deletions"]["bounds"] for r in sampled]}

    samples, controls = list(map(value, sampled)), random
    return {**evidence, "modal": value(modal), "sampled_values": samples, "random_values": controls,
            "median": float(np.median(samples)), "p05_p95": np.quantile(samples, [.05, .95]).tolist(),
            "random_p95": float(np.quantile(controls, .95))}

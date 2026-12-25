# Wiring: Consumes verified secondary joint/independent artifacts for history-conditioned fits
# and paired cluster comparisons. Called by scripts/joint_analysis.py.
"""Separate secondary history-conditional fits and cluster-paired comparisons."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from econ_interp.shared.release import verify_joint_handoff
from econ_interp.shared.io import read_json,read_parquet,file_hash,digest
from econ_interp.shared.guards import Blocked
from econ_interp.stage0.behavior.data import binary
from econ_interp.stage0.behavior.fit import fit
from econ_interp.shared.analysis.bootstrap import interval, resample_indices

COVARIATES = ("turn_index", "prior_A_answer_fraction", "cumulative_context_tokens", "traversal")


def paired_arms(joint_directory, independent_directory):
    """Joint turns beside the independent score of the same prompt, from verified artifacts only."""
    joint_directory, independent_directory = Path(joint_directory), Path(independent_directory)
    verify_joint_handoff(joint_directory)
    completion, baseline = (read_json(d/"complete.json") for d in (joint_directory, independent_directory))
    if completion["condition"] != "joint" or baseline["condition"] != "independent":
        raise Blocked("Expected paired joint and independent arms")
    if completion["model"] != baseline["model"]:
        raise Blocked("Paired arms must use the same model")
    bound = digest({"identity": baseline["identity"], "results_sha256": baseline["results_sha256"]})
    if read_json(joint_directory/"records/identity.json")["inputs"]["baseline_sha256"] != bound:
        raise Blocked("Analysis baseline differs from the one bound at collection")

    def rows(directory, report):
        result = []
        for name, sha in report["results_sha256"].items():
            path = (directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path) != sha:
                raise ValueError("Score integrity failure")
            result.extend(read_parquet(path))
        return result
    independent = {r["id"]: r for r in rows(independent_directory, baseline)}
    joint = rows(joint_directory, completion)
    for row in joint:
        if independent[row["joint"]["source_prompt_id"]]["prompt"] != row["prompt"]:
            raise ValueError("Independent/joint formal-presentation join mismatch")
    return joint, independent, {"joint": completion["identity"], "baseline": baseline["identity"]}


def history_covariates(records):
    """Realized history of every turn. The first turn has none and must reproduce its independent score."""
    sequences = defaultdict(list)
    for row in records:
        sequences[row["joint"]["sequence_id"]].append(row)
    result = {}
    for name, rows in sequences.items():
        prior = []
        for row in sorted(rows, key=lambda r: r["joint"]["turn"]):
            labels = row["prompt"]["labels"]
            result[row["id"]] = {"turn_index": row["joint"]["turn"],
                                 "prior_A_answer_fraction": float(np.mean(prior)) if prior else None,
                                 "cumulative_context_tokens": len(row["encoding"]["input_ids"]),
                                 "traversal": -1 if "reverse" in name.split(":") else 1}
            if labels:
                answer = row["history_answer"].removeprefix("Answer:").strip()
                if answer not in labels:
                    raise ValueError("Recorded history answer is not one of its labels")
                prior.append(answer == min(labels))
    return result


def covariate_effects(values, covariates, clusters, *, repetitions, seed):
    """Cluster-bootstrap least squares of a paired history effect on its declared nuisance covariates."""
    eligible = [i for i, c in enumerate(covariates) if c["prior_A_answer_fraction"] is not None]
    rows = [{"cluster_id": clusters[i]} for i in eligible]
    columns = {name: np.asarray([covariates[i][name] for i in eligible], float) for name in COVARIATES}
    varying = [name for name, x in columns.items() if len(x) and np.ptp(x) > 0]
    if len({r["cluster_id"] for r in rows}) < 2:
        return {"status": "TOO_FEW_CLUSTERS", "turns": len(eligible)}
    x = np.column_stack([np.ones(len(eligible)), *[(columns[n]-columns[n].mean())/columns[n].std() for n in varying]])
    y = np.asarray(values, float)[eligible]
    names = ["mean_effect_after_first_turn", *varying]
    if np.linalg.matrix_rank(x) < x.shape[1]:
        return {"status": "COLLINEAR_COVARIATES", "turns": len(eligible), "varying": varying}
    solve = lambda index: np.linalg.lstsq(x[index], y[index], rcond=None)[0]
    rng = np.random.default_rng(seed)
    draws = np.asarray([solve(resample_indices(rows, rng, stratify=False)) for _ in range(repetitions)])
    estimate, bounds = solve(slice(None)), np.quantile(draws, [.025, .975], axis=0).T
    return {"status": "ESTIMATED", "turns": len(eligible), "clusters": len({r["cluster_id"] for r in rows}),
            "units": "per standard deviation of each covariate", "constant_covariates": sorted(set(COVARIATES)-set(varying)),
            "coefficients": {n: {"estimate": float(e), "ci95": b.tolist()} for n, e, b in zip(names, estimate, bounds)}}


def fix_label(spec, estimates):
    """Joint turns use one label assignment, so the crossed independent fit supplies the label term."""
    if "label" not in spec["bounds"]:
        return spec
    if spec["id"] not in estimates:
        raise Blocked("History-conditional fits need the crossed independent label estimate for "+spec["id"])
    free = lambda values: {k: v for k, v in values.items() if k != "label"}
    return {**spec, "bounds": free(spec["bounds"]), "fixed": {**spec["fixed"], "label": estimates[spec["id"]]},
            "initial_points": [free(start) for start in spec["initial_points"]]}


def analyze(joint_directory,independent_directory,cluster_map,specs,gates,*,grouping,bootstrap_seed,label_estimates):
    if grouping not in {'by_turn','by_sequence_and_turn'}: raise ValueError('Declare history-conditional fit grouping')
    records, independent, identity = paired_arms(joint_directory, independent_directory)
    # Every transcript must lie within one supplied dependency cluster. This
    # forces reused histories/lotteries into connected components before bootstrap.
    sequence_clusters=defaultdict(set)
    for row in records: sequence_clusters[row['joint']['sequence_id']].add(cluster_map[row['problem_id']])
    if any(len(v)!=1 for v in sequence_clusters.values()): raise ValueError('Cluster map must connect every full joint sequence and reused problem')
    covariates = history_covariates(records)
    grouped=defaultdict(list); pairs=defaultdict(list); effects=[]; observed=[]; clusters=[]
    for row in records:
        p=row['prompt']
        if p['formal']['kind']!='choice' or len(p['labels'])!=2: continue
        if row['split'] not in {'pilot','train','validation'}: raise Blocked('Fit scope excludes profile/test observations')
        source=independent[row['joint']['source_prompt_id']]
        a=p['label_roles'].index('a'); b=1-a
        gap=lambda r:r['readout']['label_logits'][a]-r['readout']['label_logits'][b]
        cluster=cluster_map[row['problem_id']]
        effects.append(gap(row)-gap(source)); observed.append(covariates[row['id']]); clusters.append(cluster)
        pairs[cluster].append(effects[-1])
        group=str(row['joint']['turn']) if grouping=='by_turn' else row['joint']['sequence_id']+':'+str(row['joint']['turn'])
        grouped[group].append({**p,'id':row['id'],'readout':row['readout'],'model_revision':row['model_revision']})
    if not pairs: raise ValueError('No paired binary observations')
    # Equal dependency-cluster weight; duplicated turns do not inflate sample size.
    cluster_rows=[{'cluster_id':key} for key in sorted(pairs)]
    paired=interval([float(np.mean(pairs[key])) for key in sorted(pairs)],cluster_rows,
        repetitions=gates['bootstrap']['gate_B'],level=.95,seed=bootstrap_seed,stratify=False)
    specs=[fix_label(spec,label_estimates) for spec in specs]
    fits={key:[fit(binary(items,cluster_map,{}),spec,gates,allowed_splits={'pilot','train','validation'}) for spec in specs] for key,items in grouped.items()}
    first=[abs(e) for e,c in zip(effects,observed) if c['prior_A_answer_fraction'] is None]
    return {'analysis':'secondary','condition':'joint','grouping':grouping,'fits':fits,
        'label_term':'fixed_at_the_crossed_independent_estimate',
        'paired_joint_minus_independent_gap':paired,'sampling_unit':'whole connected transcript/problem cluster; equal cluster weight',
        'first_turn_maximum_absolute_difference':max(first) if first else None,
        'history_covariates':covariate_effects(effects,observed,clusters,repetitions=gates['bootstrap']['descriptive_B'],seed=bootstrap_seed),
        'interpretation':'conditional on realized histories; not fresh stochastic conversation rollouts',
        'scientific_gate_evidence':False,'identity':digest({**identity,'clusters':cluster_map,'specs':specs,'grouping':grouping})}


def menu_probabilities(row):
    readout, prompt = row["readout"], row["prompt"]
    options = readout.get("option_ids", readout.get("candidates"))
    if sorted(options) != sorted(prompt["option_ids"]):
        raise ValueError("Menu readout does not cover the offered options")
    by_option = dict(zip(options, readout["probabilities"]))
    return np.asarray([by_option[o] for o in prompt["option_ids"]], float)


def analyze_profile(joint_directory, independent_directory, scorer, gates, *, seu_forms, seed):
    """D15 history exposure: CCEI of each dataset under each traversal, minus its independent CCEI."""
    from econ_interp.stage0.profile.datasets import distribution, payload, profile_groups

    records, independent, identity = paired_arms(joint_directory, independent_directory)
    records = [r for r in records if r["prompt"]["formal"]["kind"] == "afriat"]
    if not records or any(r["split"] != "profile" for r in records):
        raise Blocked("Budget-history analysis requires profile-split D15 turns")
    covariates = history_covariates(records)
    traversals = defaultdict(list)
    for row in records:
        traversals[covariates[row["id"]]["traversal"]].append(row)
    sources = {row["joint"]["source_prompt_id"] for row in records}
    if any(sorted(r["joint"]["source_prompt_id"] for r in rows) != sorted(sources) for rows in traversals.values()):
        raise Blocked("Each traversal must cover every budget prompt exactly once")

    scored = lambda row, source=None: {**row["prompt"], "readout": (source or row)["readout"]}
    baseline = profile_groups([scored(independent[s]) for s in sorted(sources)], seu_forms)
    results, differences = [], defaultdict(list)
    for traversal, rows in sorted(traversals.items(), reverse=True):
        groups = profile_groups([scored(r) for r in rows], seu_forms)
        if groups.keys() != baseline.keys():
            raise ValueError("Joint and independent datasets differ")
        for key, items in groups.items():
            reference = baseline[key]
            if [r["id"] for r in items] != [r["id"] for r in reference]:
                raise ValueError("Joint and independent budgets are not aligned")
            ccei = lambda rows, picks: float(scorer("ccei", payload(rows, picks)))
            joint_p, fresh_p = [distribution(r) for r in items], [distribution(r) for r in reference]
            joint, fresh = (ccei(rows, [int(p.argmax()) for p in vectors])
                            for rows, vectors in ((items, joint_p), (reference, fresh_p)))
            draw = lambda vectors, uniforms: [min(int(np.searchsorted(np.cumsum(p), u, side="right")), len(p)-1)
                                              for p, u in zip(vectors, uniforms)]
            rng = np.random.default_rng(int(digest([seed, list(key), traversal])[:16], 16))
            sampled = []
            for _ in range(gates["profile"]["sampled_datasets"]):
                # Common draws pair the two arms budget by budget.
                uniforms = rng.random(len(items))
                sampled.append(ccei(items, draw(joint_p, uniforms))-ccei(reference, draw(fresh_p, uniforms)))
            _, dataset, role, arm, _ = key
            differences[dataset].append(joint-fresh)
            results.append({"dataset": dataset, "role": role, "arm": arm, "traversal": "forward" if traversal == 1 else "reverse",
                            "joint_ccei": joint, "independent_ccei": fresh, "joint_minus_independent": joint-fresh,
                            "sampled_difference_median": float(np.median(sampled)),
                            "sampled_difference_p05_p95": np.quantile(sampled, [.05, .95]).tolist()})
    # Distance between the two answer distributions of one menu; zero means history changed nothing.
    distance = [float(np.abs(menu_probabilities(r)-menu_probabilities(independent[r["joint"]["source_prompt_id"]])).sum()/2) for r in records]
    observed = [covariates[r["id"]] for r in records]
    first = [d for d, c in zip(distance, observed) if c["prior_A_answer_fraction"] is None]
    names = sorted(differences)
    paired = (interval([float(np.mean(differences[n])) for n in names], [{"cluster_id": n} for n in names],
                       repetitions=gates["bootstrap"]["descriptive_B"], level=.95, seed=seed, stratify=False)
              if len(names) > 1 else {"mean": float(np.mean(differences[names[0]])), "ci": None, "clusters": 1})
    return {"analysis": "secondary", "condition": "joint", "index": "ccei", "datasets": results,
            "paired_joint_minus_independent_ccei": paired, "sampling_unit": "budget dataset; equal weight",
            "first_turn_maximum_distance": max(first),
            "answer_distribution_distance": covariate_effects(
                distance, observed, [r["prompt"]["formal"]["dataset_id"] for r in records],
                repetitions=gates["bootstrap"]["descriptive_B"], seed=seed),
            "history": "contiguous eight-budget blocks; the model's own modal answers",
            "interpretation": "conditional on realized histories; does not replace the independent coherence gate",
            "scientific_gate_evidence": False, "identity": digest({**identity, "seed": seed})}

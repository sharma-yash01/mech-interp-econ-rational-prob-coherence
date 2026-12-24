# Wiring: Interprets design-specific synthetic-agent power evidence for Stage 0 scorer gate
# reports. Called by econ_interp.stage0.runner.
"""Gate interpretation for design-specific scorer synthetic-agent results."""
import numpy as np


def check(results, gates, *, equality_tolerance):
    if results.get("schema_version") == 3:
        return check_families(results, gates, equality_tolerance=equality_tolerance)
    if results.get('schema_version') == 2:
        from econ_interp.stage0.profile.synthetic import evaluate
        datasets = results.get('datasets', [])
        if not datasets or not results.get('seed_ledger'):
            raise ValueError('Complete per-dataset synthetic evidence required')
        seen = set(); checks = {}
        for dataset in datasets:
            key = tuple(dataset['dataset'])
            if key in seen:
                raise ValueError('Duplicate synthetic dataset')
            seen.add(key)
            expected = {'afriat': set(), 'seu': {'eu','maxmin','state_dependent'},
                        'belief': {'coherent','independent_noise'}}[key[0]]
            if {a['kind'] for a in dataset['agents']} != expected:
                raise ValueError('Missing required synthetic agent family')
            if any(a['seeds'] != results['seed_ledger'] for a in dataset['agents']):
                raise ValueError('Synthetic agent seed ledger mismatch')
            outcome = evaluate(dataset, gates, equality_tolerance)
            checks[str(key)] = bool(outcome) and all(outcome.values())
        return {'decision': 'PASS' if all(checks.values()) else 'FAIL', 'checks': checks,
                'design_sha256': results['design_sha256'], 'scorer_sha256': results['scorer_sha256'],
                'synthetic_evidence': results, 'equality_tolerance': equality_tolerance}
    required = {"garp_random_holds", "seu_eu", "seu_maxmin", "seu_state_dependent",
                "seu_random", "belief_coherent", "belief_independent_noise", "design_sha256", "scorer_sha256"}
    if set(results) != required or equality_tolerance < 0:
        raise ValueError("Complete design-specific synthetic checks and numerical tolerance required")
    n = gates["profile"]["random_choosers"]
    if len(results["garp_random_holds"]) != n or len(results["seu_random"]) != n:
        raise ValueError("Random-chooser power checks have the wrong sample count")
    for key in required-{"design_sha256", "scorer_sha256"}:
        if not len(results[key]) or not np.isfinite(np.asarray(results[key], float)).all():
            raise ValueError(f"Empty/nonfinite synthetic result: {key}")
    settings = gates["profile"]["seu"]
    checks = {
        "garp": float(1-np.mean(results["garp_random_holds"])) >= gates["profile"]["garp_power_random_fail_min"],
        "seu_eu": bool(np.all(np.abs(np.asarray(results["seu_eu"])-settings["eu_agent_E"]) <= equality_tolerance)),
        "seu_maxmin": float(np.mean(np.asarray(results["seu_maxmin"]) <= settings["non_seu_E_max"])) >= settings["non_seu_seed_share_min"],
        "seu_state_dependent": float(np.mean(np.asarray(results["seu_state_dependent"]) <= settings["non_seu_E_max"])) >= settings["non_seu_seed_share_min"],
        "seu_random": bool(np.all(np.asarray(results["seu_random"]) < settings["random_E_max"])),
        "belief_coherent": bool(np.all(np.abs(results["belief_coherent"]) <= equality_tolerance)),
        "belief_noise": bool(np.all(np.asarray(results["belief_independent_noise"]) > 0)),
    }
    return {"decision": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
            "design_sha256": results["design_sha256"], "scorer_sha256": results["scorer_sha256"],
            "synthetic_evidence": results, "equality_tolerance": equality_tolerance}


FAMILIES = ("afriat", "seu", "belief")


def verdict_rates(verdicts):
    if not verdicts or set(verdicts) - {"accept", "reject", "unresolved"}:
        raise ValueError("Expected nonempty three-verdict evidence")
    return {key: verdicts.count(key) / len(verdicts) for key in ("accept", "reject", "unresolved")}


def family_admission(families):
    return {family: families.get(family, {}).get("decision") == "PASS" for family in FAMILIES}


def require_afriat(reports, policy, payloads, gates=None):
    from econ_interp.shared.guards import Blocked
    from econ_interp.shared.io import digest

    version = policy.get("profile", {}).get("acceptance_schema")
    gate = "profile.power.afriat" if version == 3 else "profile.power"
    candidates = [r for r in reports if r["gate_id"] == gate and r["model"] is None]
    if len(candidates) != 1 or candidates[0]["decision"] != "PASS":
        raise Blocked("Passing Afriat instrument acceptance is required for cohort closure")
    if version == 3:
        payloads = [p for p in payloads if isinstance(p, dict)]
        matches = [p for p in payloads if digest(p) == candidates[0]["inputs_sha256"]]
        if (len(matches) != 1 or matches[0].get("kind") != "profile_power_family"
                or matches[0].get("family") != "afriat" or matches[0].get("fixture") is not False
                or matches[0].get("decision") != "PASS" or matches[0].get("policy_sha256") != digest(policy)):
            raise Blocked("Afriat evidence is missing, stale or fixture-only")
        acceptance = matches[0]
        full = [p for p in payloads if p.get("schema_version") == 3 and "datasets" in p
                and evidence_digest(p) == acceptance.get("synthetic_evidence_sha256")]
        if len(full) != 1 or full[0].get("fixture") is not False or gates is None:
            raise Blocked("Afriat gate requires the bound, complete synthetic evidence")
        try:
            afriat = check_families(full[0], gates, equality_tolerance=float(policy["synthetic_agents"]["equality_tolerance"]))["afriat"]
        except (ValueError, KeyError, TypeError):
            raise Blocked("Afriat synthetic evidence failed verification") from None
        if afriat != acceptance or afriat["decision"] != "PASS":
            raise Blocked("Afriat report differs from the recomputed synthetic evidence")


def evidence_digest(results):
    from econ_interp.shared.io import digest

    return digest({key: results[key] for key in ("schema_version", "fixture", "design_sha256",
                  "scorer_sha256", "policy_sha256", "gates_sha256", "seed_ledger", "datasets")})


def check_families(results, gates, *, equality_tolerance):
    from collections import defaultdict
    from scipy.stats import t
    from econ_interp.shared.io import digest

    if results.get("schema_version") != 3 or type(results.get("fixture")) is not bool:
        raise ValueError("Versioned design-bound profile evidence required")
    if results["gates_sha256"] != digest(gates):
        raise ValueError("Gate criteria changed since the synthetic run")
    profile = gates["profile"]
    thresholds = profile["option_a"]
    tables = {family: [] for family in FAMILIES}
    seen = set()
    for report in results["datasets"]:
        key = tuple(report["dataset"])
        if len(key) != 5 or key[0] not in tables or key in seen or not report["row_ids"]:
            raise ValueError("Duplicate or invalid acceptance dataset")
        seen.add(key)
        if key[0] != "belief" and "measurement_error" not in report and len(report["random_values"]) != profile["random_choosers"]:
            raise ValueError("Incomplete random-chooser evidence")
        tables[key[0]].append(report)

    def afriat(report):
        random_holds = [v["garp"]["feasible"] if isinstance(v["garp"], dict) else v["garp"] for v in report["random_values"]]
        eu = [a for a in report["agents"] if a["kind"] == "eu"]
        return {"random_fail_share": 1. - float(np.mean(random_holds)),
                "random_garp": bool(1. - np.mean(random_holds) >= profile["garp_power_random_fail_min"]),
                "eu": len(eu) > 0 and all(a["scores"]["garp"] is True
                       and a["scores"]["ccei"]["value"] >= profile["coherence_precondition"]["ccei_min"] for a in eu)}

    def belief(report):
        by_kind = {a["kind"]: a for a in report["agents"]}
        return {"coherent": all(v["dutch_book_interval"]["coherent"] is True
                                and v["dutch_book_interval"]["value"] <= equality_tolerance
                                for v in by_kind["coherent"]["scores"]),
                "independent_noise": all(v["dutch_book_interval"]["value"] > equality_tolerance
                                         for v in by_kind["independent_noise"]["scores"])}

    families = {}
    evidence_sha = evidence_digest(results)
    for family, datasets in tables.items():
        errors = {str(r["dataset"]): r["measurement_error"] for r in datasets if "measurement_error" in r}
        measured = [r for r in datasets if "measurement_error" not in r]
        if family == "seu" and measured:
            rates = defaultdict(list)
            dominance = {}
            for report in measured:
                key = tuple(report["dataset"])
                metrics = ["menu_seu", "menu_objective_eu"] if key[-1] == "stated" else ["menu_seu"]
                eu_agents = [a for a in report["agents"] if a["kind"] == "eu"]
                random = np.asarray([r["dominance"] for r in report["random_values"]], float)
                n = len(random)
                average = float(random.mean())
                level = thresholds["dominance_ci_level"]
                margin = float(t.ppf((1+level)/2, n-1)*random.std(ddof=1)/np.sqrt(n)) if n > 1 else 1.
                dominance[str(key)] = {"eu": bool(eu_agents) and all(
                    float(np.mean(a["scores"]["dominance"])) <= thresholds["dominance_eu_flags_max"] for a in eu_agents),
                    "random": max(0., average-margin) > thresholds["dominance_random_ci_lower_gt"],
                    "ci95": [max(0., average-margin), min(1., average+margin)]}
                for metric in metrics:
                    rates[(key[-1], metric, "random", "random")].extend(r[metric] for r in report["random_values"])
                    for a in report["agents"]:
                        if metric in a["scores"]:
                            rates[(key[-1], metric, a["kind"], a["id"])].append(a["scores"][metric]["verdict"])
            controls = {}
            for key, verdicts in sorted(rates.items()):
                summary = verdict_rates(verdicts)
                kind = key[2]
                if kind == "eu":
                    ok = summary["accept"] >= thresholds["eu_accept_min"]
                elif kind == "state_varying":
                    ok = summary["reject"] >= thresholds["state_varying_reject_min"]
                elif kind == "random":
                    ok = summary["reject"] >= thresholds["random_reject_min"]
                else:
                    ok = None
                if ok is not None:
                    ok = ok and summary["unresolved"] <= thresholds["unresolved_max"]
                controls[str(key)] = {"kind": kind, "rates": summary, "count": len(verdicts), "accepted": ok}
            checks = {"rates": controls, "dominance": dominance}
            passed = ({"stated", "omitted"} == {r["dataset"][-1] for r in measured}
                      and {"eu", "state_varying", "random"} <= {key[2] for key in rates}
                      and all(v["accepted"] is not False for v in controls.values())
                      and all(v["eu"] and v["random"] for v in dominance.values()))
        else:
            assess = {"afriat": afriat, "belief": belief}.get(family)
            checks = {str(r["dataset"]): assess(r) for r in measured} if assess else {}
            passed = bool(checks) and all(all(v for k, v in values.items() if not k.endswith("_share")) for values in checks.values())
        if errors:
            checks["measurement_errors"] = errors
        families[family] = {"kind": "profile_power_family", "family": family, "fixture": results["fixture"],
                           "decision": "UNRESOLVED" if errors or not measured else "PASS" if passed else "FAIL",
                           "checks": checks, "design_sha256": results["design_sha256"],
                           "policy_sha256": results["policy_sha256"], "scorer_sha256": results["scorer_sha256"],
                           "gates_sha256": results["gates_sha256"],
                           "datasets_sha256": digest(datasets), "synthetic_evidence_sha256": evidence_sha}
    return families

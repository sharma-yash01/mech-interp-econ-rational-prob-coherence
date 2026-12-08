# Wiring: Interprets design-specific synthetic-agent power evidence for Stage 0 scorer gate
# reports. Called by econ_interp.stage0.runner.
"""Gate interpretation for design-specific scorer synthetic-agent results."""
import numpy as np


def check(results, gates, *, equality_tolerance):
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
            "design_sha256": results["design_sha256"], "scorer_sha256": results["scorer_sha256"]}

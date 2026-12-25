"""Fast revealed-preference scoring must reproduce the original algorithms exactly."""
from fractions import Fraction
from pathlib import Path
import unittest

import numpy as np
import yaml

from econ_interp.stage0.profile import menu_feasibility, option_a, scorers
from econ_interp.stage0.profile.adapter import Scorer
from econ_interp.stage0.profile.datasets import chooser, payload
from econ_interp.stage0.profile.synthetic import option_a_evidence
from test_stage0_v25_grid import source

ROOT = Path(__file__).resolve().parents[1]


def closure(cost, efficiency):
    """Original Warshall GARP test."""
    budget = efficiency*np.diag(cost)
    reach = np.asarray(cost <= budget[:, None], dtype=bool)
    for k in range(len(cost)):
        reach |= reach[:, [k]] & reach[[k], :]
    return bool(not np.any(reach & np.asarray(cost < budget[:, None], dtype=bool).T))


def original_ccei(bundles, prices):
    exact = np.array([[sum(a*b for a, b in zip(p, x)) for x in bundles] for p in prices], dtype=object)
    if closure(exact, Fraction(1)):
        return 1., True
    cost = np.asarray(prices, float)@np.asarray(bundles, float).T
    lo, hi = 0., 1.
    for _ in range(48):
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if closure(cost, mid) else (lo, mid)
    return hi, False


def original_menu_garp(ranks, indices):
    chosen = np.array([m[i] for m, i in zip(ranks, indices)])
    strict, weak = (np.zeros((len(ranks),)*2, dtype=bool) for _ in range(2))
    for i, menu in enumerate(ranks):
        at_least = (menu[:, None, :] >= chosen[None]).all(axis=2)
        weak[i] = at_least.any(axis=0)
        strict[i] = (at_least & (menu[:, None, :] > chosen[None]).any(axis=2)).any(axis=0)
    reach = weak.copy()
    for k in range(len(ranks)):
        reach |= reach[:, [k]] & reach[[k], :]
    conflicts = np.argwhere(strict & reach.T)
    return None if not len(conflicts) else conflicts[0].tolist()


def budgets(rng, count, kind="afriat"):
    rows = []
    for i in range(count):
        row = source(kind)
        returns = [str(Fraction(int(v), 100)) for v in rng.integers(30, 301, len(row["formal"]["rounded"]))]
        rows.append({**row, "id": str(i), "problem_id": str(i//2), "formal": {**row["formal"], "rounded": returns}})
    return rows


class OriginalAlgorithms(unittest.TestCase):
    def test_garp_and_ccei_are_bit_identical(self):
        rng = np.random.default_rng(12)
        seen = set()
        for trial in range(40):
            rows = budgets(rng, int(rng.integers(2, 26)))
            # Near-constant choices give almost consistent data, so both verdicts occur.
            spread = [1, 4, 21][trial % 3]
            data = payload(rows, [int(v) for v in rng.integers(0, spread, len(rows))])
            result = scorers.ccei(data["bundles"], data["prices"])
            self.assertEqual((result["value"], result["exact_garp"]), original_ccei(data["bundles"], data["prices"]))
            for efficiency in (.9, 1, "0.37"):
                exact = scorers._exact_cost(data["bundles"], data["prices"]).astype(object)
                self.assertEqual(scorers.garp(data["bundles"], data["prices"], float(efficiency)),
                                 closure(exact, Fraction(str(float(efficiency)))))
            seen.add(result["exact_garp"])
        self.assertEqual(seen, {True, False})

    def test_costs_beyond_native_integers_stay_exact(self):
        tiny = Fraction(1, 10**30)
        x, p = [[1, 0], [0, 1]], [[1, 1], [1, 1]]
        self.assertTrue(scorers.garp(x, p))
        # A 1e-30 price difference makes one comparison strict, which floats cannot see.
        self.assertFalse(scorers.garp(x, [[1, 1-tiny], [1, 1]]))

    def test_menu_garp_finds_the_same_first_conflict_on_full_data_and_subsets(self):
        rng = np.random.default_rng(3)
        for trial in range(30):
            rows = budgets(rng, 12, ["afriat", "seu"][trial % 2])
            menus = menu_feasibility.budget_menus(rows)
            indices = [int(rng.integers(len(m))) for m in menus]
            selected = tuple(sorted(int(i) for i in rng.choice(12, 7, replace=False)))
            for chosen in (None, selected):
                knots, ranks, picks = menu_feasibility._indexed_menus(menus, indices, chosen)
                if chosen:
                    plain = [[tuple(v) for v in menus[i]] for i in chosen]
                    rebuilt = menu_feasibility._indexed_menus(plain, [indices[i] for i in chosen])
                    self.assertEqual((knots, picks), (rebuilt[0], rebuilt[2]))
                    self.assertTrue(all(np.array_equal(a, b) for a, b in zip(ranks, rebuilt[1])))
                expected = original_menu_garp(ranks, picks)
                self.assertEqual(menu_feasibility._garp(ranks, picks).get("strict_edge"), expected)
                table = menu_feasibility._cycle(*menus.revealed(picks, chosen))
                self.assertEqual(table, menu_feasibility._garp(ranks, picks))

    def test_dominance_flags_match_the_original_definition(self):
        from econ_interp.stage0.profile import menu_statistics

        rng = np.random.default_rng(5)
        menus = menu_feasibility.budget_menus(budgets(rng, 8, "seu"))
        beliefs = menu_statistics._simplex(3, 20)
        for _ in range(4):
            indices = [int(rng.integers(len(m))) for m in menus]
            expected = []
            for menu, index in zip(menus, indices):
                x = np.asarray(menu, float)
                cut = np.unique(x)[None, :, None]
                loss = np.maximum(cut-x[index], 0)-np.maximum(cut-x[:, None, :], 0)
                expected.append((((x-x[index])@beliefs.T > scorers.SOLVER_TOL) &
                                 (loss@beliefs.T >= -scorers.SOLVER_TOL).all(axis=1)).any(axis=0))
            expected = np.asarray(expected)
            result = menu_statistics.seu_dominance(menus, indices)
            self.assertEqual(result["flags"], expected[:, expected.sum(axis=0).argmin()].tolist())
            self.assertEqual(result, menu_statistics.seu_dominance([[tuple(v) for v in m] for m in menus], indices))

    def test_shared_acceptance_and_controls_are_verified_before_reuse(self):
        import copy
        import tempfile
        from econ_interp.shared.guards import Blocked
        from econ_interp.shared.io import read_json, write_json
        from econ_interp.stage0.profile.datasets import option_a_distribution, profile_groups
        from econ_interp.stage0.profile.synthetic import reuse_evidence

        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        policy["synthetic_agents"]["afriat_eu_alpha_grid"] = [.5]
        gates = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
        gates["profile"].update(random_choosers=6, sampled_datasets=3)
        rows = [{**r, "formal": {**r["formal"], "dataset_id": "d"}} for r in budgets(np.random.default_rng(1), 6)]
        rows = [{**r, "problem_id": r["id"]} for r in rows]
        binding = {"design_sha256": "design", "scorer_sha256": "scorer"}
        evidence = option_a_evidence(rows, policy, gates, Scorer(), fixture=False, **binding)
        self.assertIs(reuse_evidence(evidence, rows, policy, gates, **binding), evidence)
        for change in ({"fixture": True}, {"scorer_sha256": "other"}, {"gates_sha256": "other"}, {"datasets": []}):
            with self.assertRaises(Blocked):
                reuse_evidence({**evidence, **change}, rows, policy, gates, **binding)
        altered = copy.deepcopy(rows)
        altered[0]["formal"]["rounded"][0] = "9"
        with self.assertRaisesRegex(Blocked, "different offered datasets"):
            reuse_evidence(evidence, altered, policy, gates, **binding)

        def answered(top):
            spread = [.5/20]*21
            spread[top] = .5
            scored = [{**r, "readout": {"candidates": r["candidates"], "probabilities": spread}} for r in rows]
            grouped, = profile_groups(scored, policy["profile"]["seu_forms"]).values()
            return grouped
        score = lambda top, **k: option_a_distribution(answered(top), Scorer(), "ccei", gates, seed=4,
                                                       tie_policy="first_in_frozen_grid", **k)
        with tempfile.TemporaryDirectory() as folder:
            cache = Path(folder)
            first, second = score(3, control_cache=cache), score(17, control_cache=cache)
            path, = cache.glob("*.json")  # a second model with other answers shares one control file
            self.assertEqual((first, second), (score(3), score(17)))
            self.assertEqual(first["random_values"], second["random_values"])
            self.assertNotEqual(first["sampled_values"], second["sampled_values"])
            write_json(path, {**read_json(path), "values": [0.]*6})
            with self.assertRaisesRegex(ValueError, "verification"):
                score(3, control_cache=cache)

    def test_reused_menus_build_the_same_payload(self):
        rng = np.random.default_rng(8)
        for kind in ("afriat", "seu"):
            rows = budgets(rng, 6, kind)
            build = chooser(rows, menu_feasibility.budget_menus(rows))
            for _ in range(5):
                indices = [int(rng.integers(len(r["candidates"]))) for r in rows]
                fast, slow = build(indices), payload(rows, indices)
                self.assertEqual(fast.keys(), slow.keys())
                self.assertTrue(all(np.array_equal(fast[k], slow[k]) for k in slow))

    def test_long_certificates_are_rounded_to_valid_bounds(self):
        long = Fraction(10**5000+1, 3*10**5000)
        for value in (long, -long, Fraction(1, 7**7000), Fraction(-1, 7**7000)):
            low, high = (Fraction(option_a._bound(value, up=up)) for up in (False, True))
            self.assertTrue(low <= value <= high)
            self.assertTrue(low > 0 if value > 0 else high < 0)
            self.assertLess(high-low, abs(value)/10**12)
        self.assertEqual(option_a._bound(Fraction(1, 3), up=True), "1/3")

    def test_workers_do_not_change_acceptance_evidence(self):
        policy = yaml.safe_load((ROOT/"config/scientific-spec.yaml").read_text())
        policy["synthetic_agents"]["afriat_eu_alpha_grid"] = [.5]
        gates = yaml.safe_load((ROOT/"config/gates.yaml").read_text())
        gates["profile"]["random_choosers"] = 5
        rows = [{**r, "formal": {**r["formal"], "dataset_id": d}, "id": d+r["id"], "problem_id": d+r["id"]}
                for d in ("d0", "d1") for r in budgets(np.random.default_rng(1), 6)]
        one, two = (option_a_evidence(rows, policy, gates, Scorer(), design_sha256="fixture", scorer_sha256="fixture",
                                      fixture=True, workers=n) for n in (1, 2))
        self.assertEqual(one, two)


if __name__ == "__main__":
    unittest.main()

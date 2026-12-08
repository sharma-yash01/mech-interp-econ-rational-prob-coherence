# Wiring: Exercises econ_interp.stage0.profile, econ_interp.stage0.profile.vendor via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from econ_interp.stage0.profile import scorers as s
from econ_interp.stage0.profile.vendor import verify


class Scorers(unittest.TestCase):
    def test_available_without_external_template(self):
        self.assertFalse(verify('/nonexistent')['template_runtime_dependency'])

    def test_garp_ccei_and_tied_budget_supremum(self):
        x=[[1,0],[0,1]]
        self.assertFalse(s.garp(x,[[2,1],[1,2]]))
        self.assertAlmostEqual(s.ccei(x,[[2,1],[1,2]])['value'],.5)
        tied=s.ccei(x,[[1,1],[1,2]])
        self.assertFalse(tied['exact_garp']); self.assertEqual(tied['value'],1)
        self.assertTrue(s.garp(x,[[1,2],[2,1]]))
        self.assertEqual(s.ccei(x,[[20,10],[.1,.2]])['value'],s.ccei(x,[[2,1],[1,2]])['value'])

    def test_dutch_book_non_square_orientation_and_certificate(self):
        inc=np.array([[1,0,0],[0,1,1]])
        self.assertAlmostEqual(s.dutch_book([.4,.6],inc)['value'],0)
        report=s.dutch_book([.8,.8],inc)
        self.assertAlmostEqual(report['value'],.3)
        self.assertGreaterEqual(min(report['atom_gains']),.3-1e-9)
        self.assertLessEqual(report['stake_l1'],1+1e-9)
        with self.assertRaises(ValueError): s.dutch_book([.8,.8],inc.T)

    def test_expected_utility_synthetic_and_corners(self):
        rng=np.random.default_rng(13); p=rng.uniform(.3,3,(12,3)); mu=np.array([.2,.3,.5])
        x=np.sqrt(mu/p); x=x/(p*x).sum(1)[:,None]
        self.assertTrue(s.objective_eu(x,p,mu)['feasible'])
        self.assertTrue(s.sarseu(x,p)['feasible'])
        self.assertEqual(s.seu(x,p)['value'],1)
        self.assertTrue(s.objective_eu([[1,0]],[[1,1]],[.5,.5])['feasible'])
        self.assertFalse(s.objective_eu([[0,1]],[[1,2]],[.5,.5])['feasible'])
        self.assertTrue(s.sarseu([[0,1]],[[1,2]])['feasible'])
        self.assertFalse(s.sarseu([[1,2],[2,1]],[[1,2],[2,1]])['feasible'])
        self.assertEqual(s.seu([[1,2],[2,1]],[[1,2],[2,1]])['value'],.5)

    def test_ordering_hull_instead_of_weak_transitivity(self):
        self.assertTrue(s.ordering_mixture([.5,.5,.5])['compatible'])
        cycle=s.ordering_mixture([1,1,0])
        self.assertFalse(cycle['compatible']); self.assertAlmostEqual(cycle['linf_adjustment'],1/3)
        for p in ([1,1,1],[1,0,1],[0,1,0]): self.assertTrue(s.ordering_mixture(p)['compatible'])

    def test_mpi_units_and_budget(self):
        r=s.mpi([[1,0],[0,1]],[[2,1],[1,2]],max_cycle_length=2,max_cycles=10,aggregation='mean',normalization='expenditure_fraction')
        self.assertEqual(r['cycle_count'],1); self.assertEqual(r['value'],.5)
        with self.assertRaises(TypeError): s.mpi([[1,0],[0,1]],[[2,1],[1,2]])

    def test_solver_failure_is_not_a_verdict(self):
        with patch.object(s,'linprog',return_value=SimpleNamespace(status=4,message='numerical failure')):
            with self.assertRaisesRegex(RuntimeError,'failed'): s.dutch_book([.4],[[1,0]])
        for x,p in [([[float('nan')]],[[1]]),([[1]],[[0]]),([[0]],[[1]])]:
            with self.assertRaises(ValueError): s.garp(x,p)

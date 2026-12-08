# Wiring: Exercises econ_interp.shared.adaptive, econ_interp.shared.io via scripts/validate_local.py and unittest discovery;
# checks this part of the experiment before target acceptance.
import unittest
import tempfile
from econ_interp.shared.adaptive import SearchConfig,search
from econ_interp.shared.io import RecordStore


class Adaptive(unittest.TestCase):
    def config(self,**changes):
        return SearchConfig.model_validate(dict(grid=[str(i) for i in range(101)],anchors=[25,50,75],local_checks=[40,60],query_budget=20,stopping_width='1',midpoint_tie='lower',monotonicity_tolerance=0,**{})|changes)
    def run_search(self,fn,**changes):
        cfg=self.config(**changes)
        with tempfile.TemporaryDirectory() as d:
            calls=[]
            def evaluate(x): calls.append(x); return {'lottery_gap':fn(float(x)),'valid_label_mass':1}
            store=RecordStore(d,{'config':cfg.model_dump()})
            result=search(cfg,evaluate,store,'exploratory-unit',minimum_valid_mass=.95)
            resumed=search(cfg,evaluate,store,'exploratory-unit',minimum_valid_mass=.95)
            self.assertEqual(result,resumed); self.assertEqual(len(calls),len(set(calls)))
            return result
    def test_known_crossings_exhaustive_grid_and_exact_ties(self):
        for crossing in (0,17.25,49.75,83.25,100):
            r=self.run_search(lambda x:crossing-x)
            self.assertIn(r['status'],{'bracket_resolved','exact_tie_observed'})
            lo,hi=map(float,r['bracket']); self.assertLessEqual(lo,crossing); self.assertGreaterEqual(hi,crossing)
            self.assertLessEqual(hi-lo,1)
        self.assertEqual(self.run_search(lambda x:0)['status'],'exact_tie_observed')
    def test_failure_semantics(self):
        self.assertEqual(self.run_search(lambda x:1)['status'],'no_crossing_in_domain')
        self.assertEqual(self.run_search(lambda x:-1)['status'],'no_crossing_in_domain')
        self.assertEqual(self.run_search(lambda x:x-50)['status'],'nonmonotonic_observed')
        self.assertEqual(self.run_search(lambda x:57-x,query_budget=1)['status'],'budget_exhausted')
        self.assertEqual(self.run_search(lambda x:float('nan'))['status'],'numerical_error')
    def test_interrupted_resume(self):
        cfg=self.config(); calls=[]
        def evaluate(x):
            calls.append(x)
            if len(calls)==3: raise KeyboardInterrupt()
            return {'lottery_gap':57.2-float(x),'valid_label_mass':1}
        with tempfile.TemporaryDirectory() as d:
            store=RecordStore(d,{'config':cfg.model_dump()})
            with self.assertRaises(KeyboardInterrupt): search(cfg,evaluate,store,'exploratory-unit',minimum_valid_mass=.95)
            r=search(cfg,evaluate,store,'exploratory-unit',minimum_valid_mass=.95)
            self.assertEqual(calls.count('0'),1); self.assertEqual(calls.count('100'),1)
            self.assertEqual(r['status'],'bracket_resolved')

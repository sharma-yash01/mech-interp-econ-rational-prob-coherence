# Wiring: Exercises econ_interp.shared.adaptive, econ_mechanistic.shared.paired_search via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
import tempfile
import unittest
from econ_interp.shared.adaptive import SearchConfig
from econ_mechanistic.shared.paired_search import paired_search


class PairedSearch(unittest.TestCase):
    def test_same_amount_pairs_resume_and_known_shift(self):
        cfg=SearchConfig(grid=[str(i) for i in range(11)],anchors=[5],local_checks=[],query_budget=10,stopping_width='1',midpoint_tie='lower',monotonicity_tolerance=0)
        calls=[]
        def evaluate(amount):
            calls.append(amount)
            return {arm:{'lottery_gap':crossing-float(amount),'valid_label_mass':1} for arm,crossing in [('baseline',3.2),('intervention',6.7)]}
        with tempfile.TemporaryDirectory() as d:
            result=paired_search(cfg,evaluate,d,{'fixture':True},'u',fixed_panel_indices=[0,5,10],minimum_valid_mass=.95)
            resumed=paired_search(cfg,evaluate,d,{'fixture':True},'u',fixed_panel_indices=[0,5,10],minimum_valid_mass=.95)
            self.assertEqual(result,resumed); self.assertEqual(len(calls),len(set(calls)))
            lo,hi=map(float,result['crossing_shift_bound']); self.assertLessEqual(lo,3.5); self.assertGreaterEqual(hi,3.5)

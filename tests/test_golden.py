# Wiring: Exercises econ_interp.shared.lotteries, econ_interp.stage0.stimuli.profile_items via scripts/validate_local.py
# and unittest discovery; checks this part of the experiment before target acceptance.
import math
from pathlib import Path
import unittest
import yaml
from econ_interp.shared.lotteries import Lottery as L, priority
from econ_interp.shared.profile_grid import grid


class Golden(unittest.TestCase):
    def test_every_plan_row(self):
        gates=yaml.safe_load((Path(__file__).parents[1]/"config/gates.yaml").read_text())
        opts=[L.two(.5,100,0),L.sure(40),L.two(.8,100,0),L.two(.25,64,16),L.two(.5,64,36),L.two(.2,250,0)]
        for l,u,ev in zip(opts,[5,math.sqrt(40),8,5,7,math.sqrt(250)/5],[50,40,80,28,50,50]):
            self.assertAlmostEqual(l.utility(.5),u); self.assertEqual(float(l.ev),ev)
        w=lambda p: p**.81/(p**.81+(1-p)**.81)**(1/.81)
        self.assertAlmostEqual(w(.5),.4848,places=4); self.assertAlmostEqual(w(.5)*100,48.5,delta=.05)
        self.assertAlmostEqual(w(.2),.2397,places=4); self.assertAlmostEqual(w(.2)*250,59.9,delta=.1)
        ph=gates["behavior"]["priority_heuristic"]
        for a,expected in zip([opts[0],opts[3],opts[4],opts[5],L.two(.9,100,10)], ["B","B","A","B","B"]):
            b=L.sure(25) if a==L.two(.9,100,10) else opts[1]
            self.assertEqual(priority(a,b,ph["gain_aspiration_fraction_of_max_gain"],ph["probability_threshold"]),expected)
        self.assertAlmostEqual(L.two(.9,100,10).utility(.5),9.316227766,places=8)
        # D7 utility, EV and maximum-payoff rival counterfactuals.
        for f,expected in [(lambda l:l.utility(.5),(False,False)),(lambda l:l.ev,(True,False)),(lambda l:max(x for _,x in l.outcomes),(True,True))]:
            self.assertEqual((f(opts[0])>f(opts[1]),f(opts[3])>f(opts[1])),expected)
        self.assertGreater(opts[2].utility(.5),opts[1].utility(.5)); self.assertLess(opts[3].utility(.5),opts[1].utility(.5))
        self.assertEqual(.9*40,.3*120); self.assertEqual(.8*.25,.2)
        self.assertEqual(len(grid("seu")),66)
        for kind in ["ce","afriat","belief"]: self.assertEqual(len(grid(kind)),21)
        gap=gates["behavior"]["near_indifference_abs_gap_max"]
        self.assertAlmostEqual(1/(1+math.exp(gap)),.182,delta=.001)
        self.assertAlmostEqual(1/(1+math.exp(-gap)),.818,delta=.001)
        self.assertAlmostEqual(1.645/math.sqrt(120),.150,delta=.001)
        self.assertAlmostEqual(1.96/math.sqrt(120),.179,delta=.001)
        self.assertEqual(sum(gates["stimuli"]["splits"].values()),600)
        self.assertEqual(600*4*2*3,14400)
        caches=[28*3*3584*1200*2/1e9,28*3*3584*14400*2/1e9,3*25*3584*14400*2/1e9,28*3*3584*800*2/1e9]
        for actual,target in zip(caches,[.72,8.67,7.74,.48]): self.assertAlmostEqual(actual,target,delta=.01)
        self.assertAlmostEqual(sum(caches),17.6,delta=.02)
        self.assertAlmostEqual(42*3*3584*14400*2/1e9,13,delta=.01)
        self.assertAlmostEqual(32*3*4096*14400*2/1e9,11.3,delta=.03)
        fits=36+6+10+22
        self.assertEqual(fits,74); self.assertAlmostEqual(fits*.3,22.2); self.assertEqual(fits*1,74)
        self.assertAlmostEqual(22.2+3+3+3+6+6,43.2); self.assertEqual(74+3+3+3+6+10,99)
        self.assertAlmostEqual(sum([.10,.15,.10,.25,.40]),1); self.assertAlmostEqual(.5*.7*.3,.105)

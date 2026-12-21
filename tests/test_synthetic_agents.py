from copy import deepcopy
from pathlib import Path
import unittest
import numpy as np
import yaml

from econ_interp.stage0.profile.synthetic import beliefs, choose, generate
from econ_interp.stage0.profile.adapter import Scorer
from econ_interp.stage0.profile.power import check

ROOT = Path(__file__).resolve().parents[1]


class SyntheticAgents(unittest.TestCase):
    def row(self):
        return {'id':'a','split':'fixture','wording_id':0,'template':'canonical','frame':'canonical',
                'order':'forward','item_index':0,'candidates':['0','50','100'],
                'formal':{'kind':'afriat','dataset_id':'d','rounded':['1','1'],'state_probabilities':['1/2','1/2']}}

    def test_agent_uses_rounded_feasible_grid_and_retains_ties(self):
        r=self.row()
        indices,ties=choose([r],'eu',.5)
        self.assertEqual(indices,[1]);self.assertEqual(ties,[[1]])
        indices,ties=choose([r],'eu',1)
        self.assertEqual(indices,[0]);self.assertEqual(ties,[[0,1,2]])

    def test_coherent_report_is_additive_without_redraw(self):
        r=self.row();r['candidates']=[str(i) for i in range(0,101,5)]
        rows=[]
        for i,members in enumerate(([0],[1],[0,1])):
            rows.append({**r,'id':str(i),'formal':{'kind':'belief','atoms':['a','b'],'members':members}})
        indices=beliefs(rows,np.random.default_rng(7),False,{})
        values=[int(row['candidates'][index]) for row,index in zip(rows,indices)]
        self.assertEqual(values[0]+values[1],values[2]);self.assertEqual(values[2],100)
        with self.assertRaises(ValueError):
            beliefs([{**rows[2],'candidates':['0']}],np.random.default_rng(7),False,{})

    def test_failed_design_is_reported_without_agent_retuning(self):
        policy=yaml.safe_load((ROOT/'config/scientific-spec.yaml').read_text())
        gates=yaml.safe_load((ROOT/'config/gates.yaml').read_text());gates['profile']['random_choosers']=10
        rows=[self.row(),{**self.row(),'id':'b','item_index':1}]
        result=generate(rows,policy,gates,Scorer(ROOT),design_sha256='design',scorer_sha256='scorer')
        self.assertEqual(result['decision'],'FAIL')
        self.assertEqual(check(result,gates,equality_tolerance=1e-8)['decision'],'FAIL')
        self.assertEqual(len(result['datasets'][0]['random_values']),10)
        bad=deepcopy(result);bad['datasets']*=2
        with self.assertRaises(ValueError):check(bad,gates,equality_tolerance=1e-8)

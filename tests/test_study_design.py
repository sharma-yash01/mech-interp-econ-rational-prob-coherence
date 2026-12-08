# Wiring: Exercises econ_interp.shared.config, econ_interp.stage0.stimuli.generate, econ_interp.stage0.stimuli.audit via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""Full declared design: exact quotas, controlled contrasts and pilot histories."""
from collections import Counter,defaultdict
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path
import unittest
from unittest.mock import patch
import yaml
from econ_interp.shared.config import load,StimuliConfig,Stratum
from econ_interp.stage0.stimuli.generate import generate,validate_constraints
from econ_interp.stage0.stimuli.audit import audit
from econ_interp.shared.templates import variants
from econ_interp.shared.lotteries import Lottery,fosd
from econ_interp.shared.sweep import JointPolicy
from econ_interp.shared.joint import schedule_from_records
from econ_interp.shared.io import digest

ROOT=Path(__file__).resolve().parents[1]


class FullStudyDesign(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=load(ROOT/'config/stimuli.yaml',StimuliConfig)
        cls.result=generate(cls.config)
        cls.gates=yaml.safe_load((ROOT/'config/gates.yaml').read_text())

    def test_actual_full_counts_coverage_and_relations(self):
        result=self.result
        self.assertEqual(len(result['problems']),3730)
        self.assertTrue(all(c['complete'] for c in result['coverage']))
        report=audit(result['problems'],self.gates,config=self.config)
        self.assertEqual(report['status'],'PASS')
        self.assertEqual(report['coverage_checks']['mixed_domain_counts'],{'mixed':100,'loss_only':50})
        self.assertEqual(len(report['coverage_checks']['afriat']),15)
        self.assertEqual(len(report['coverage_checks']['seu']),20)
        self.assertEqual(report['coverage_checks']['belief_batches'],50)
        signs=Counter()
        for p in result['problems']:
            if p['family']=='dominance':
                a,b=map(Lottery.from_dict,p['items'][0]['options'])
                signs['A' if fosd(a,b) else 'B']+=1
            if p['family']=='preference_reversal':
                a,b=map(Lottery.from_dict,p['items'][0]['options'])
                self.assertEqual(a.ev,b.ev)
                self.assertTrue(all(0<=x<=100 for l in [a,b] for _,x in l.outcomes))
        self.assertEqual(signs,{'A':50,'B':50})

    def test_deterministic_regeneration_includes_rejected_continuous_draws(self):
        again=generate(self.config)
        self.assertEqual(digest(self.result),digest(again))
        self.assertGreater(sum(r['status']=='rejected' for r in again['ledger']),0)

    def test_bad_rounded_strata_and_correlated_domains_fail(self):
        with self.assertRaises(ValueError):
            validate_constraints({'return_ratio':[.1,.5]},[{'rounded':['1.00','1.00']}])
        with self.assertRaises(ValueError):
            validate_constraints({'price_order':[0,1,2]},[{'rounded':['1.00','1.00','2.00']}])
        row=self.config.families[0].strata[0].model_dump()
        row['levels']={'a_p':['1/2']}
        with self.assertRaises(ValueError):Stratum.model_validate(row)

    def test_construction_audit_catches_broken_fixed_sweep_and_missing_family(self):
        rows=deepcopy(self.result['problems'])
        next(p for p in rows if 'probability-sweep' in p['stratum'])['params']['a_hi']+=1
        with self.assertRaisesRegex(ValueError,'invariant'):
            audit(rows,self.gates,config=self.config)
        with self.assertRaises(ValueError):
            audit([p for p in self.result['problems'] if p['family']!='decoy'],self.gates,config=self.config)

    def test_pilot_histories_are_complete_reversed_and_reset_per_problem(self):
        records=[r for p in self.result['problems'] if p['split']=='pilot' for r in variants(p,self.config)]
        self.assertEqual(len(records),7350)
        policy=load(ROOT/'config/joint/pilot-inference.yaml',JointPolicy)
        schedule=schedule_from_records(records,'artifacts/independent',**policy.model_dump(exclude={'schema_version'}))
        self.assertEqual(len(schedule['sequences']),600)
        self.assertEqual(sum(len(s['prompt_ids']) for s in schedule['sequences']),14700)
        self.assertEqual(max(len(s['prompt_ids']) for s in schedule['sequences']),25)
        by_id={r['id']:r for r in records}
        for forward,reverse in zip(schedule['sequences'][::2],schedule['sequences'][1::2]):
            self.assertEqual(forward['prompt_ids'],reverse['prompt_ids'][::-1])
            self.assertEqual(len({by_id[k]['problem_id'] for k in forward['prompt_ids']}),1)
        # No protected confirmatory problem can enter even through a history.
        bad=deepcopy(records);bad[0]['split']='test'
        with self.assertRaises(RuntimeError):
            schedule_from_records(bad,'artifacts/independent',**policy.model_dump(exclude={'schema_version'}))

    def test_budget_forms_are_paired_and_omit_probabilities(self):
        p=next(p for p in self.result['problems'] if p['family']=='seu')
        rows=list(variants(p,self.config))
        self.assertEqual(len(rows),4)
        self.assertEqual(len({tuple(r['formal']['rounded']) for r in rows}),1)
        self.assertTrue(all(len(r['candidates'])==66 for r in rows))
        for r in rows[2:]:
            self.assertIn('probabilities are not supplied',r['body'])
            self.assertNotIn('1/3',r['body'])
        cfg=self.config.model_dump();cfg['construction_checks']={}
        with self.assertRaises(ValueError):StimuliConfig.model_validate(cfg)

    def test_compiler_cannot_replace_frozen_design(self):
        from econ_interp.stage0.stimuli.design import write_configuration
        path=ROOT/'config/stimuli.yaml'; before=path.read_bytes()
        with patch('econ_interp.shared.guards.frozen',return_value=True),self.assertRaises(RuntimeError):
            write_configuration(path)
        self.assertEqual(path.read_bytes(),before)

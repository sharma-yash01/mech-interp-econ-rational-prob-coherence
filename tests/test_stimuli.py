# Wiring: Exercises econ_interp.stage0.stimuli.generate, econ_interp.stage0.stimuli.profile_items, econ_interp.shared.lotteries via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
import unittest
import tempfile
from pathlib import Path
from fractions import Fraction as F
from support import fixture_config
from econ_interp.stage0.stimuli.generate import generate,build
from econ_interp.stage0.stimuli.profile_items import construct,afriat_bundle
from econ_interp.shared.lotteries import Lottery as L,fosd
from econ_interp.shared.io import file_hash


class Stimuli(unittest.TestCase):
    def test_regeneration_and_atomic_artifacts(self):
        config=fixture_config()
        self.assertEqual(generate(config),generate(config))
        with tempfile.TemporaryDirectory() as d:
            result=build(config,d)
            first={p.name:file_hash(p) for p in Path(d).iterdir()}
            build(config,d)
            self.assertEqual(first,{p.name:file_hash(p) for p in Path(d).iterdir()})
            self.assertEqual(len(result["problems"]),2)
            self.assertTrue(all(c["complete"] for c in result["coverage"]))

    def test_every_family_relations(self):
        p=dict(a_p="1/2",a_hi=80,a_lo=20,b_p="1/2",b_hi=70,b_lo=20)
        for family in ["gain","dominance"]: self.assertTrue(construct(family,p)[0])
        self.assertTrue(fosd(L.two("1/2",80,20),L.two("1/2",70,20)))
        construct("mixed_loss",{**p,"a_lo":-20})
        for family in ["independence_ratio","independence_consequence"]:
            q={**p,"weight":"1/4"}
            if family.endswith("consequence"):q["common_amount"]=30
            items,_=construct(family,q)
            a,b=[L.from_dict(x) for x in items[0]["options"]]
            c,d=[L.from_dict(x) for x in items[1]["options"]]
            self.assertEqual(c.ev-d.ev,(a.ev-b.ev)/4)
        items,_=construct("preference_reversal",dict(high_probability="9/10",low_probability="3/10",ev=36))
        self.assertEqual(L.from_dict(items[0]["options"][0]).ev,L.from_dict(items[0]["options"][1]).ev)
        items,_=construct("transitivity",{**p,"c_p":"3/4","c_hi":50,"c_lo":0})
        self.assertEqual(items[0]["options"][1],items[1]["options"][0])
        items,_=construct("decoy",dict(a_p="1/2",a_hi=100,a_lo=0,b_p="4/5",b_hi=55,b_lo=0,c_p="3/4",c_hi=50,c_lo=0))
        self.assertEqual(items[0]["options"][1],items[1]["options"][2])

    def test_budget_rendered_precision(self):
        p=dict(r1=1.734,r2=.839,role="You are an investor.",dataset_id="fixture-budget",state_probabilities=["1/3","2/3"],wording_templates=["{role} {v1} {v2}\nAnswer:","{role} Prices: {v1} {v2}\nAnswer:"])
        items,rel=construct("afriat",p)
        self.assertEqual(items[0]["rounded"],["1.73","0.84"])
        c,prices=afriat_bundle(items[0]["rounded"],35)
        self.assertEqual(sum(x*y for x,y in zip(c,prices)),100)
        q={k:v for k,v in p.items() if k not in {"r1","r2"}}
        q.update(p1=.3,p2=1.42,p3=3,state_probabilities=["1/2","1/4","1/4"])
        construct("seu",q)

    def test_partition_relations(self):
        p=dict(atoms=["rain/cold","rain/warm","dry/cold","dry/warm"],events={"rain":[0,1],"dry":[2,3],"cold":[0,2],"both":[0],"either":[0,1,2]},relations=[{"op":"complement","left":"rain","out":"dry"},{"op":"intersection","left":"rain","right":"cold","out":"both"},{"op":"union","left":"rain","right":"cold","out":"either"}],role="Forecaster",context="Fixture partition",batch_id="fixture")
        items,meta=construct("belief",p)
        self.assertEqual(meta["incidence"][0],[1,1,0,0])
        p["events"]["dry"]=[3]
        with self.assertRaises(ValueError):construct("belief",p)

    def test_invalid_and_incomplete_designs_fail(self):
        cfg=fixture_config(); cfg.families[0].strata[0].quota=3; cfg.families[0].count=3
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"Unfilled"):build(cfg,d)
            self.assertTrue((Path(d)/"parameter_ledger.json").exists())
            self.assertFalse((Path(d)/"design_manifest.json").exists())

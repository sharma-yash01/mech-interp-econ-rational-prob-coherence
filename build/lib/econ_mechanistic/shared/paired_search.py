# Wiring: Pairs an exploratory adaptive controller with frozen path-policy interventions;
# consumes collection readouts and retains crossing/failure records. Bundled here so deployment
# does not require the sibling analysis checkout.
"""Exploratory paired controller; crossing bounds are not confidence intervals.

A caller supplies a fixed, gated intervention evaluator and the controls required
by the study. No effect aggregation or gate result is inferred here.
"""
from pathlib import Path
from econ_interp.shared.adaptive import search
from econ_interp.shared.io import RecordStore,digest,write_json


def paired_search(config,evaluate,output,identity,unit_id,*,fixed_panel_indices,minimum_valid_mass):
    if not fixed_panel_indices or len(set(fixed_panel_indices))!=len(fixed_panel_indices) or any(i<0 or i>=len(config.grid) for i in fixed_panel_indices):
        raise ValueError('Explicit unique response-independent evaluation panel required')
    root=Path(output)
    binding={**identity,'search':config.model_dump(),'unit':unit_id,'fixed_panel_indices':fixed_panel_indices,
             'paired_policy':'evaluate both arms at every queried amount'}
    pairs=RecordStore(root/'paired_observations',binding)
    def query(amount,reason):
        key='exploratory-'+digest([unit_id,amount]); existing=pairs.get(key)
        if existing is not None: return existing
        result=evaluate(amount)
        if set(result)!={'baseline','intervention'}: raise ValueError('Paired evaluator must return both arms transactionally')
        value={'amount':amount,'arms':result,'first_selection_reason':reason}
        # Only one paired record commits; a failed/missing arm cannot masquerade as a pair.
        pairs.put(key,value)
        return value
    panel=[query(config.grid[i],'fixed_panel') for i in fixed_panel_indices]
    results={}
    for arm in ('baseline','intervention'):
        ledger=RecordStore(root/arm,{**binding,'arm':arm})
        results[arm]=search(config,lambda amount:query(amount,'adaptive_union')['arms'][arm],ledger,
                            'exploratory-'+unit_id,minimum_valid_mass=minimum_valid_mass)
    successful={'bracket_resolved','exact_tie_observed'}
    shift=None
    if all(r['status'] in successful for r in results.values()):
        from fractions import Fraction
        lo0,hi0=map(Fraction,results['baseline']['bracket']); lo1,hi1=map(Fraction,results['intervention']['bracket'])
        shift=[str(lo1-hi0),str(hi1-lo0)]
    value={'analysis':'exploratory','arms':results,'crossing_shift_bound':shift,
           'bound_definition':'interval subtraction of monetary search bounds, not statistical uncertainty',
           'fixed_panel':panel,'scientific_gate_result':None,'causal_controls':'must be supplied and evaluated separately before interpretation'}
    write_json(root/'exploratory-paired-search.json',value)
    return value

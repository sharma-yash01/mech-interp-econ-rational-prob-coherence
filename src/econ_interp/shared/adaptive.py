# Wiring: Runs the exploratory finite-grid indifference controller through collection readouts;
# writes resumable query records for paired-search analysis. Called by econ_interp.cli,
# econ_mechanistic.shared.paired_search.
"""Deterministic exploratory indifference search on an explicit finite grid."""
from fractions import Fraction
from pathlib import Path
from typing import Literal
import math
from pydantic import Field,model_validator
from econ_interp.shared.config import Strict,Template,require_step
from econ_interp.shared.io import RecordStore,digest,write_json,read_json
from econ_interp.shared.guards import Blocked


class SearchConfig(Strict):
    grid: list[str] = Field(min_length=2)
    anchors: list[int]
    local_checks: list[int]
    query_budget: int = Field(gt=0)
    stopping_width: str
    midpoint_tie: Literal['lower','upper']
    monotonicity_tolerance: float = Field(ge=0)

    @model_validator(mode='after')
    def valid(self):
        grid=[Fraction(v) for v in self.grid]
        if grid!=sorted(set(grid)) or Fraction(self.stopping_width)<0: raise ValueError('Grid must be strictly increasing; width nonnegative')
        if not math.isfinite(self.monotonicity_tolerance): raise ValueError('Nonfinite monotonicity tolerance')
        if any(i<0 or i>=len(grid) for i in self.anchors+self.local_checks): raise ValueError('Check index outside grid')
        if len(set(self.anchors))!=len(self.anchors) or len(set(self.local_checks))!=len(self.local_checks): raise ValueError('Duplicate checks')
        return self


def decide(config,observations):
    """All terminal statuses retain observed failures; no smoothing or extrapolation."""
    grid=[Fraction(v) for v in config.grid]
    for row in observations:
        if row['status']!='usable': return {'status':row['status'],'bracket':None}
    values={r['grid_index']:r['q_lottery'] for r in observations}
    ordered=sorted(values)
    contradictions=[[a,b] for a,b in zip(ordered,ordered[1:]) if values[b]>values[a]+config.monotonicity_tolerance]
    if contradictions: return {'status':'nonmonotonic_observed','bracket':None,'contradictions':contradictions}
    for i in list(dict.fromkeys([0,len(grid)-1]+config.anchors+config.local_checks)):
        if i not in values:
            if len(observations)>=config.query_budget: return {'status':'budget_exhausted','bracket':None}
            return {'status':'query','index':i,'reason':'prespecified_anchor','bracket':None}
    ties=[i for i in ordered if values[i]==.5]
    if ties: return {'status':'exact_tie_observed','bracket':[config.grid[ties[0]],config.grid[ties[-1]]],'tied_points':[config.grid[i] for i in ties]}
    if values[0]<.5 or values[len(grid)-1]>.5: return {'status':'no_crossing_in_domain','bracket':None}
    lo=max(i for i in ordered if values[i]>.5); hi=min(i for i in ordered if values[i]<.5)
    bracket=[config.grid[lo],config.grid[hi]]
    if hi-lo==1 or grid[hi]-grid[lo]<=Fraction(config.stopping_width): return {'status':'bracket_resolved','bracket':bracket}
    if len(observations)>=config.query_budget: return {'status':'budget_exhausted','bracket':bracket}
    midpoint=(grid[hi]+grid[lo])/2
    candidates=[i for i in range(lo+1,hi) if i not in values]
    index=min(candidates,key=lambda i:(abs(grid[i]-midpoint),i if config.midpoint_tie=='lower' else -i))
    return {'status':'query','index':index,'reason':'bisection','bracket':bracket}


def search(config,evaluator,store,unit_id,*,minimum_valid_mass):
    """Evaluator returns lottery-oriented gap and full-vocabulary label mass.

    Query observation and derived next state commit together. No committed query
    is evaluated again. Arbitrary exceptions leave a resumable interrupted unit.
    """
    observations=[]; parent=None
    while True:
        state=decide(config,observations)
        if state['status']!='query': return {'unit_id':unit_id,**state,'observations':observations,'queries':len(observations),
            'interval_definition':'monetary search bound, not a confidence interval','assumption':'monotonicity between sampled points'}
        key=unit_id+'-'+str(len(observations)); previous=store.get(key)
        binding={'parent_sha256':parent,'state_before':state,'amount':config.grid[state['index']],'grid_index':state['index']}
        if previous:
            if any(previous[k]!=v for k,v in binding.items()): raise ValueError('Adaptive resume state mismatch')
            observation=previous
        else:
            response=evaluator(config.grid[state['index']])
            gap=float(response['lottery_gap']); mass=float(response['valid_label_mass'])
            finite=math.isfinite(gap) and math.isfinite(mass) and 0<=mass<=1
            if not finite:
                status='numerical_error'; response={'error':'nonfinite/out-of-range readout','raw_repr':repr(response)}; q=None
            else:
                status='usable' if mass>=minimum_valid_mass else 'format_unusable'
                q=1/(1+math.exp(-gap)) if gap>=0 else math.exp(gap)/(1+math.exp(gap))
            observation={**binding,'response':response,'q_lottery':q,'status':status}
            observation['state_after']=decide(config,observations+[observation])
            store.put(key,observation)
        if observation['state_after']!=decide(config,observations+[observation]): raise ValueError('Adaptive next state checksum/logic mismatch')
        observations.append(observation); parent=digest(observation)


class Presentation(Strict):
    template: Template
    frame: Literal['canonical','units','fraction','labels']
    order: Literal['forward','reverse']
    lottery_role: Literal['a','b']


class AdaptiveConfig(Strict):
    schema_version: Literal[1]
    source_prompt_ids: list[str] = Field(min_length=1)
    search: SearchConfig
    presentations: list[Presentation] = Field(min_length=1)
    output_path: str


def execute(root,run,config_path,*,preflight=False,dry_run=False):
    from econ_interp.shared import collection as c
    from econ_interp.shared.models.adapters import tokenize
    from econ_interp.shared.lotteries import Lottery
    from econ_interp.shared.templates import render
    from econ_interp.shared.response_protocol import PROTOCOL
    from econ_interp.shared.readout.choice import batch_score
    import yaml
    require_step(f"collect.{run.phase}")
    root=Path(root); cfg=AdaptiveConfig.model_validate(yaml.safe_load(Path(config_path).read_text()))
    if run.purpose!='exploratory' or run.phase!='pilot-inference' or run.context_mode!='independent' or run.capture!='off' or run.response_protocol!=PROTOCOL:
        raise Blocked('Adaptive mode requires exploratory independent pilot, adopted protocol, capture off')
    if not Path(cfg.output_path).name.startswith('exploratory'): raise ValueError('Adaptive output must be exploratory')
    model_config,records,identity=c.inputs(root,run)
    selected={r['id']:r for r in records}
    if len(set(cfg.source_prompt_ids))!=len(cfg.source_prompt_ids) or not set(cfg.source_prompt_ids)<=selected.keys(): raise Blocked('Adaptive source must be unique eligible prompt IDs')
    registry={}
    for identifier in cfg.source_prompt_ids:
        row=selected[identifier]
        if row['formal']['kind']!='ce': raise ValueError('Adaptive registry sources are CE lotteries')
        lottery=Lottery.from_dict(row['formal']['lottery'])
        canonical={'outcomes':sorted(lottery.as_dict()['outcomes'],key=lambda v:Fraction(v[1]))}
        key=digest(canonical); entry=registry.setdefault(key,{'lottery':canonical,'sources':[]})
        entry['sources'].append(identifier)
        amounts=[Fraction(x) for x in cfg.search.grid]; support=[x for p,x in lottery.outcomes]
        if min(amounts)<min(support) or max(amounts)>max(support): raise ValueError('Adaptive grid must stay within lottery support')
    identity={**identity,'extension':'V14-01','adaptive':cfg.model_dump(),'registry':registry}
    if dry_run: return {'status':'DRY_RUN','lotteries':len(registry),'max_forwards':len(registry)*len(cfg.presentations)*cfg.search.query_budget,'identity':digest(identity)}
    blockers=c.implementation_blockers(run)
    if blockers: raise Blocked('; '.join(blockers))
    identity['runtime']=c.inspect_runtime(run.device,run.precision); run_id=digest(identity)
    report_path=root/'reports/preflight'/('exploratory-adaptive-'+run_id+'.json')
    if not preflight and (not report_path.exists() or read_json(report_path).get('status')!='PASS'): raise Blocked('Run adaptive --preflight for this identity first')
    tokenizer=c.load_tokenizer(model_config); c.validate_labels(tokenizer,model_config)
    def prompt(entry,presentation,amount):
        options=[entry['lottery'],Lottery.sure(amount).as_dict()]
        if presentation.lottery_role=='b': options.reverse()
        item={'kind':'choice','options':options}
        return {'formal':item,**render(item,presentation.template,presentation.frame,presentation.order)}
    # All finite-grid prompts get tokenizer validation before any weight loading.
    max_length=0
    for entry in registry.values():
        for presentation in cfg.presentations:
            for amount in cfg.search.grid:
                e=tokenize(tokenizer,prompt(entry,presentation,amount),model_config,assistant_prefill=None)
                max_length=max(max_length,len(e['input_ids']))
    model,tokenizer=c.load_model(model_config,run.device,run.precision,tokenizer=tokenizer)
    if max_length>model.config.max_position_embeddings: raise Blocked('Adaptive context exceeds model capacity')
    pad=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    gates=yaml.safe_load((root/'config/gates.yaml').read_text())
    import tempfile
    from contextlib import nullcontext
    temp=tempfile.TemporaryDirectory(prefix='y1-adaptive-') if preflight else nullcontext(str(root/cfg.output_path))
    with temp as work:
        work=Path(work); store=RecordStore(work/'queries',identity); write_json(work/'resolved.json',identity)
        results=[]
        try:
            for key,entry in registry.items():
                for presentation in cfg.presentations:
                    unit='exploratory-'+digest([key,presentation.model_dump()])
                    def evaluate(amount):
                        c.require_headroom(run.device,run.minimum_free_memory_bytes)
                        row=prompt(entry,presentation,amount); e=tokenize(tokenizer,row,model_config,assistant_prefill=None)
                        out=batch_score(model,[e],pad,run.device)[0]
                        if preflight: c.assert_readout_close(out,batch_score(model,[e],pad,run.device)[0],run)
                        i=row['label_roles'].index(presentation.lottery_role); j=1-i
                        return {'lottery_gap':out['label_logits'][i]-out['label_logits'][j],
                            'valid_label_mass':out['valid_label_mass'],'readout':out,'prompt':row,'encoding':e,
                            'sources':entry['sources'],'lottery_id':key,'presentation':presentation.model_dump()}
                    result=search(cfg.search,evaluate,store,unit,minimum_valid_mass=gates['behavior']['valid_label_mass_min'])
                    results.append(result); write_json(work/(unit+'.json'),result)
        except BaseException as exc:
            write_json(work/'partial.json',{'status':'interrupted','complete_units':len(results),'reason':str(exc)}); raise
        report={'status':'PASS' if preflight else 'COMPLETE_EXPLORATORY','identity':run_id,'component':'V14-01',
            'units':len(results),'queries':sum(r['queries'] for r in results),'outcomes':{status:sum(r['status']==status for r in results) for status in {r['status'] for r in results}},
            'scientific_gate_evidence':False,'intervals':'search bounds only; statistical inference unresolved'}
        if preflight and any(r['status'] in {'format_unusable','numerical_error'} for r in results):
            report['status']='FAILED'
            write_json(report_path,report)
            raise Blocked('Adaptive preflight encountered unusable readouts')
        write_json(report_path if preflight else work/'complete.json',report)
        return report

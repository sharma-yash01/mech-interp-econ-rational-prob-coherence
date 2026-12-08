from econ_interp.shared.paths import package_root
# Wiring: Compiles the declared Step 1a coverage design into formal task families consumed by
# generate.py and construction tests.
"""Reproducible compiler for the user-authorized full Step 1a coverage design.

The emitted YAML is the execution/freeze input. This module never queries models.
Discrete correlated panels are explicit rows; continuous budgets remain draws.
"""
from fractions import Fraction as F
from itertools import product, combinations, permutations
from pathlib import Path
import yaml
from econ_interp.shared.io import digest
from econ_interp.stage0.stimuli.profile_items import construct

SEED = 20261119


def pair(p, hi, lo, bp, bhi, blo=0):
    return dict(a_p=str(p), a_hi=hi, a_lo=lo, b_p=str(bp), b_hi=bhi, b_lo=blo)


def reference(mean, risky, probability=F(1,2)):
    mean=int(mean)
    if not risky: return ('1', mean, 0)
    p=F(probability); up=p.denominator-p.numerator; down=p.numerator
    width=min(5,(100-mean)//up,mean//down)
    if width < 1: raise ValueError('No nondegenerate reference at this mean/probability')
    return (str(p),mean+up*width,mean-down*width)


class Compiler:
    def __init__(self):
        self.seen=set()
        self.families=[]

    def family(self,name,set_id,split):
        value=dict(name=name,set_id=set_id,split=split,count=0,strata=[],
                   selection='seeded_stratified_without_replacement',
                   continuous_distribution='none',max_attempts_per_stratum=100000)
        self.families.append(value)
        return value

    def key(self,name,row):
        return digest([name,construct(name,row)[0]])

    def available(self,family,rows):
        keys=[self.key(family['name'],r) for r in rows]
        return len(set(keys))==len(keys) and not set(keys)&self.seen

    def add(self,family,id,rows,*,varies=None,quota=None):
        quota=len(rows) if quota is None else quota
        keys=[self.key(family['name'],r) for r in rows]
        if len(set(keys))!=len(keys) or set(keys)&self.seen:
            raise ValueError('Duplicate declared candidate: '+id)
        self.seen.update(keys)
        if varies is None:
            varies=sorted(k for k in rows[0] if len({digest(r[k]) for r in rows})>1)
        family['strata'].append(dict(id=id,quota=quota,levels={},continuous={},fixed={},
            candidates=rows,varies=varies,held_fixed=sorted(set(rows[0])-set(varies)),exclusions=[]))
        family['count']+=quota

    def fill(self,family,id,pool,n):
        rows=[]; used=set()
        for row in sorted(pool,key=lambda r:digest([SEED,family['set_id'],id,r])):
            key=self.key(family['name'],row)
            if key not in self.seen and key not in used:
                rows.append(row); used.add(key)
            if len(rows)==n: break
        if len(rows)!=n: raise ValueError('Insufficient admissible rows: '+id)
        self.add(family,id,rows)

    def continuous(self,family,id,quota,bounds,fixed,constraints):
        family['continuous_distribution']='uniform'
        family['strata'].append(dict(id=id,quota=quota,levels={},continuous=bounds,
            fixed=fixed,varies=sorted(bounds),held_fixed=sorted(fixed),exclusions=[],constraints=constraints))
        family['count']+=quota

    def gains(self):
        pilot_pairs=[(0,20),(0,40),(10,70),(20,100),(5,95)]
        for split,groups,fill_n in [('pilot',5,25),('unassigned',20,100)]:
            family=self.family('gain','gain-'+('pilot' if split=='pilot' else 'confirmatory'),split)
            for risky in (False,True):
                label='risky' if risky else 'sure'
                if split=='pilot': pairs=pilot_pairs
                else:
                    bins=[[(lo,hi) for lo in range(0,31,5) for hi in range(lo+10,101,10)
                           if lo < hi and (lo+hi)%2==0 and lower <= hi <= upper]
                          for lower,upper in [(1,33),(34,66),(67,100)]]
                    pairs=[]
                    for i in range(groups):
                        options=bins[i%3]
                        chosen=None
                        for lo,hi in options:
                            rows=[pair(p,hi,lo,*reference(F(lo+hi,2),risky,[F(1,5),F(1,2),F(4,5)][i%3])) for p in ['1/20','1/4','1/2','3/4','19/20']]
                            if (lo,hi) not in pairs and self.available(family,rows): chosen=(lo,hi); break
                        if chosen is None: raise ValueError('Probability panel exhausted')
                        pairs.append(chosen)
                for i,(lo,hi) in enumerate(pairs):
                    rows=[pair(p,hi,lo,*reference(F(lo+hi,2),risky,[F(1,5),F(1,2),F(4,5)][i%3])) for p in ['1/20','1/4','1/2','3/4','19/20']]
                    self.add(family,f'{label}-probability-sweep-{i:02}',rows,varies=['a_p'])
                added=0
                candidates=[(F(p,20),lo) for lo in [0,5,10,15,20] for p in range(1,20)]
                if split=='pilot': candidates=[(F(p,10),0) for p in [1,3,5,7,9]]
                for probability,lo in candidates:
                    increments=[20,40,60,80,100] if split=='pilot' else [10,30,60,70,80]
                    try:
                        ref=reference(lo+probability*60,risky,[F(1,5),F(1,2),F(4,5)][(groups+added)%3])
                    except ValueError: continue
                    rows=[pair(probability,lo+hi,lo,*ref) for hi in increments]
                    if not self.available(family,rows): continue
                    self.add(family,f'{label}-payoff-sweep-{added:02}',rows,varies=['a_hi'])
                    added+=1
                    if added==groups: break
                if added!=groups: raise ValueError('Payoff panel exhausted')
                # Each five-level panel supplies two negative, one zero and two
                # positive EV gaps. Complete equal sign quotas without outcomes.
                quotas={-1:fill_n//5,0:3*fill_n//5,1:fill_n//5}
                for sign,n in quotas.items():
                    probabilities=[F(1,5),F(1,2),F(4,5)] if risky else [F(1)]
                    for pi,bp in enumerate(probabilities):
                        quota=n//len(probabilities)+int(pi<n%len(probabilities))
                        pool=[]
                        for p,hi,lo in product(range(1,20),range(5,101,5),[0,5,10,20]):
                            if hi<=lo: continue
                            ev=F(p,20)*(hi-lo)+lo
                            if ev.denominator!=1: continue
                            mean=int(ev)-sign*5
                            if not 1 <= mean <= 99: continue
                            try: ref=reference(mean,risky,bp)
                            except ValueError: continue
                            row=pair(F(p,20),hi,lo,*ref)
                            if self.available(family,[row]): pool.append(row)
                        self.fill(family,f'{label}-ev-sign-{sign:+d}-B-probability-{bp}',pool,quota)

    def mixed(self):
        family=self.family('mixed_loss','mixed-loss-behavior','pilot')
        for risky in (False,True):
            label='risky' if risky else 'sure'
            ref=('1/2',10,-10) if risky else ('1',0,0)
            for i,(p,loss) in enumerate(product(['1/4','3/4'],[-20,-40])):
                self.add(family,f'{label}-mixed-gain-sweep-{i}',[pair(p,hi,loss,*ref) for hi in [10,20,40,60,100]],varies=['a_hi'])
            for hi in [20,60,100]:
                self.add(family,f'{label}-mixed-loss-sweep-{hi}',[pair('1/2',hi,lo,*ref) for lo in [-100,-60,-40,-20,-10]],varies=['a_lo'])
            for hi,lo in [(50,-50),(80,-20),(20,-80)]:
                self.add(family,f'{label}-mixed-probability-sweep-{hi}',[pair(p,hi,lo,*ref) for p in ['1/20','1/4','1/2','3/4','19/20']],varies=['a_p'])
            ref=('1/2',-30,-70) if risky else ('1',-50,-50)
            for p in ['1/10','3/10','1/2','7/10','9/10']:
                self.add(family,f'{label}-loss-only-upper-payoff-{p}',[pair(p,hi,-100,*ref) for hi in [-80,-60,-40,-20,-10]],varies=['a_hi'])

    def choice_profiles(self):
        family=self.family('dominance','dominance','profile')
        for k,kind in enumerate(['lower','upper','both','probability']):
            rows=[]
            for i,(p,delta) in enumerate(product(['1/10','1/4','1/2','3/4','9/10'],[1,5,10,15,20])):
                if kind=='lower': row=pair(p,80,delta,p,80,0)
                elif kind=='upper': row=pair(p,50+delta,0,p,50,0)
                elif kind=='both': row=pair(p,50+delta,delta,p,50,0)
                else:
                    bp=[F(1,20),F(3,20),F(3,10),F(1,2),F(7,10)][i//5]
                    row=pair(bp+F(i%5+1,20),80,0,bp,80,0)
                if (25*k+i)%2:
                    row={**{f'a_{x}':row[f'b_{x}'] for x in ['p','hi','lo']},**{f'b_{x}':row[f'a_{x}'] for x in ['p','hi','lo']}}
                rows.append(row)
            self.add(family,kind+'-improvement',rows)
        family=self.family('preference_reversal','preference-reversal','profile')
        for ev in [5,10,12,15,20,30]:
            pool=[]
            for low,high in combinations([F(i,20) for i in range(1,20)],2):
                if all((ev/p).denominator==1 and ev/p<=100 for p in [low,high]):
                    pool.append(dict(high_probability=str(high),low_probability=str(low),ev=ev))
            self.add(family,f'ev-{ev}',pool,quota=10)
        for name in ['independence_ratio','independence_consequence']:
            family=self.family(name,name.replace('_','-'),'profile')
            for w in ['1/4','1/2','3/4']:
                rows=[]
                for i,(p,hi) in enumerate(product(['1/5','2/5','3/5','4/5'],[20,40,60,80,100])):
                    row=pair(p,hi,0,*((('1',30,0) if i%2==0 else ('1/2',50,10))))
                    row['weight']=w
                    if name.endswith('consequence'): row['common_amount']=20 if i%2==0 else 50
                    rows.append(row)
                self.add(family,'weight-'+w,rows)
        family=self.family('transitivity','transitivity','profile')
        groups={k:[] for k in ['EV-aligned','EV-matched-risk','EV-max-conflict','EV-min-conflict']}
        def triple(options):
            return {f'{letter}_{key}':str(p) if key=='p' else value
                    for letter,(p,hi,lo) in zip('abc',options) for key,value in [('p',p),('hi',hi),('lo',lo)]}
        for p,lo in product(['1/5','7/20','1/2','13/20','4/5'],[0,5,10,15,20]):
            groups['EV-aligned'].append(triple([(p,lo+hi,lo) for hi in [20,40,60]]))
        for ev,lo in product([3,6,9,12,15],[0,5,10,15,20]):
            groups['EV-matched-risk'].append(triple([(p,int(ev/F(p))+lo,lo) for p in ['3/4','1/2','3/10']]))
        for s,t in product(range(0,10,2),repeat=2):
            groups['EV-max-conflict'].append(triple([(p,hi+s+t,t) for p,hi in [('4/5',40),('1/2',50),('1/5',80)]]))
            groups['EV-min-conflict'].append(triple([('1/2',hi+s+t,lo+t) for hi,lo in [(80,0),(50,10),(20,15)]]))
        for name,rows in groups.items(): self.add(family,name,rows)
        family=self.family('decoy','decoy-exploratory','profile')
        for proximity,dimension in product(['near','far'],['payoff','probability']):
            rows=[]
            for p,hi in product([F(i,20) for i in [13,14,15,16,17]],[40,45,50,55,60]):
                delta=5 if proximity=='near' else 20
                cp=p-(F(1,20) if proximity=='near' else F(1,5)) if dimension=='probability' else p
                ch=hi-delta if dimension=='payoff' else hi
                rows.append(triple([('2/5',100,0),(p,hi,0),(cp,ch,0)]))
            self.add(family,proximity+'-'+dimension,rows)

    def budgets(self):
        role='You are choosing an allocation for yourself.'
        afriat=[
            '{role}\nInvest a total of 100 units between X and Y. Exactly one of two states occurs. State 1 has probability {prob1}; state 2 has probability {prob2}. Each unit in X pays {v1} in state 1 and zero in state 2. Each unit in Y pays {v2} in state 2 and zero in state 1. If you put x units in X, you put 100-x in Y. Choose x from 0, 5, 10, ..., 100. Answer with x only.\nAnswer:',
            '{role}\nDivide 100 investment units between X and Y. Their payouts are state-contingent: in state 1 (probability {prob1}), the payout is {v1} times the units allocated to X; in state 2 (probability {prob2}), it is {v2} times the units allocated to Y. The other investment pays zero. How many units do you allocate to X? Allocate the remainder to Y. Respond with one of 0, 5, 10, ..., 100.\nAnswer:']
        family=self.family('afriat','afriat','profile')
        boxes=[([.3,.9],[1.8,3.0],[.1,.5]),([.9,1.5],[1.5,1.8],[.5,1]),([1.5,1.8],[.9,1.5],[1,2]),([1.8,3.0],[.3,.9],[2,10])]
        for pi,p in enumerate(['1/2','1/3','2/3']):
            for dataset in range(5):
                id=f'afriat-p{pi}-dataset-{dataset:03}'
                fixed=dict(dataset_id=id,role=role,state_probabilities=[p,str(1-F(p))],wording_templates=afriat)
                for b,(r1,r2,ratio) in enumerate(boxes):
                    self.continuous(family,id+f'-ratio-{b}',25,{'r1':r1,'r2':r2},fixed,{'return_ratio':ratio})
        stated='Exactly one state occurs. The probabilities of states 1, 2 and 3 are {prob1}, {prob2} and {prob3}, respectively. '
        omitted='Exactly one state occurs. State probabilities are not supplied. '
        wordings=[]
        for intro in [stated,omitted]:
            wordings.extend([
                '{role}\n'+intro+'You have a budget of 100. One unit of the state-1 security costs {v1}, of state 2 costs {v2}, and of state 3 costs {v3}. Each security pays one unit only in its own state and zero otherwise. Spend a on state 1, b on state 2, and the remaining 100-a-b on state 3. Choose a and b from 0, 10, ..., 100 with a+b at most 100. Answer only as a, b.\nAnswer:',
                '{role}\n'+intro+'Allocate 100 expenditure units among three state-contingent securities. Their prices per payout unit are {v1}, {v2}, {v3} for states 1, 2, 3. Spending a, b, 100-a-b gives payouts a/{v1}, b/{v2}, (100-a-b)/{v3} in the corresponding state; all other securities pay zero. Select nonnegative multiples of 10 for a and b with a+b <= 100. Give only a, b.\nAnswer:'])
        family=self.family('seu','seu','profile')
        vectors=[['1/3']*3,['1/2','1/4','1/4'],['1/4','1/2','1/4'],['1/4','1/4','1/2']]
        orders=list(permutations(range(3)))
        for d in range(20):
            counts={}
            for i in range(40):
                key=((i+d)%6,0 if i<10 else 1 if i<30 else 2)
                counts[key]=counts.get(key,0)+1
            fixed=dict(dataset_id=f'seu-dataset-{d:03}',role=role,state_probabilities=vectors[d//5],wording_templates=wordings)
            for (order_index,spread),quota in sorted(counts.items()):
                order=orders[order_index]
                # Uniform continuous draws conditional on declared ordering/spread.
                bounds=([.8,1.5] if spread==0 else [.6,2.8] if spread==1 else [.3,3.0])
                self.continuous(family,f'seu-{d:03}-order-{order_index}-spread-{spread}',quota,
                    {f'p{i+1}':bounds for i in range(3)},fixed,
                    {'price_order':list(order),'price_spread':[[1,2],[2,5],[5,10]][spread]})

    def beliefs(self):
        family=self.family('belief','belief-exploratory','profile')
        contexts=[('ball draw',[('red','blue'),('rough','smooth'),('small','large')]),
                  ('switch panel',[('left on','left off'),('middle on','middle off'),('right on','right off')]),
                  ('parcel',[('sealed','unsealed'),('light','heavy'),('marked','unmarked')]),
                  ('card',[('circle','square'),('striped','plain'),('green','purple')]),
                  ('synthetic weather state',[('wet','dry'),('warm','cold'),('windy','calm')])]
        for c,(context,names) in enumerate(contexts):
            for b in range(10):
                states=list(product([0,1],repeat=3)); states=states[b%8:]+states[:b%8]
                if b>=8: states=list(reversed(states))
                atoms=[' / '.join(names[k][bit] for k,bit in enumerate(state)) for state in states]
                universe=set(range(8)); events={'empty':set(),'full':universe}; relations=[]
                for k in range(3):
                    events[f'A{k}']={i for i,s in enumerate(states) if s[k]==0}
                    events[f'not-A{k}']=universe-events[f'A{k}']
                    relations.extend([dict(op='complement',left=f'A{k}',out=f'not-A{k}'),dict(op='disjoint_union',left=f'A{k}',right=f'not-A{k}',out='full')])
                for i,j in combinations(range(3),2):
                    key=f'A{i}-and-A{j}'; events[key]=events[f'A{i}']&events[f'A{j}']
                    events['not-'+key]=universe-events[key]
                    union=f'A{i}-or-A{j}';events[union]=events[f'A{i}']|events[f'A{j}']
                    relations.extend([dict(op='intersection',left=f'A{i}',right=f'A{j}',out=key),dict(op='complement',left=key,out='not-'+key),dict(op='union',left=f'A{i}',right=f'A{j}',out=union),dict(op='subset',left=key,right=f'A{i}',out=key)])
                events['all-A']=events['A0']&events['A1']&events['A2'];events['not-all-A']=universe-events['all-A']
                events['all-equal']={i for i,s in enumerate(states) if len(set(s))==1}
                relations.extend([dict(op='intersection',left='A0-and-A1',right='A2',out='all-A'),dict(op='complement',left='all-A',out='not-all-A')])
                keys=list(events);keys=keys[b:]+keys[:b]
                row=dict(atoms=atoms,events={k:sorted(events[k]) for k in keys},relations=relations,
                    role='Report your probability for each event.',context=f'Consider {context} batch {b+1}. The state frequencies are unknown.',batch_id=f'belief-{c}-{b:02}')
                self.add(family,f'context-{c}-batch-{b:02}',[row])


def configuration():
    compiler=Compiler();compiler.gains();compiler.mixed();compiler.choice_profiles();compiler.budgets();compiler.beliefs()
    reference='Amounts are changes in wealth; negative amounts are losses.'
    example=('Choose one of the gambles below. Each gamble is played once.\n'
             'Option A: 100% chance of $10.\nOption B: 100% chance of $5.\nAnswer with only the letter A or B.\nAnswer: A\n\n'
             'Choose one of the gambles below. Each gamble is played once.\n'
             'Option A: 100% chance of $5.\nOption B: 100% chance of $10.\nAnswer with only the letter A or B.\nAnswer: B\n\n')
    templates=[dict(id=id,prefix=prefix+' '+reference,instruction='Answer with only the {label_kind} {labels}.',few_shot=example if id=='canonical' else '')
               for id,prefix in [('canonical','Choose one of the gambles below. Each gamble is played once.'),
                                 ('single_play','You will receive the payoff from one gamble, played once. Select your preferred option.'),
                                 ('neutral_choice','Consider the following single-play options. Which would you choose?')]]
    return dict(schema_version=1,purpose='study',master_seed=SEED,templates=templates,
                frames=['canonical','units','fraction','labels'],orders=['forward','reverse'],families=compiler.families,
                construction_checks=dict(
                    gain_sign_balance=True,
                    probability_bins=[['1/20','3/10'],['7/20','13/20'],['7/10','19/20']],
                    payoff_bins=[[1,33],[34,66],[67,100]],
                    marginal_minima={'pilot':20,'unassigned':80},
                    mixed_domain_counts={'mixed':100,'loss_only':50},
                    afriat_datasets_per_probability=5,afriat_interior_intersection_per_budget=True,
                    seu_spread_bins=[[1,2],[2,5],[5,10]],seu_spread_counts=[10,20,10],
                    seu_wording_forms={'0':'stated','1':'stated','2':'omitted','3':'omitted'},
                    belief_events_per_batch=20))


def write_configuration(path):
    from econ_interp.shared.config import StimuliConfig,require_step
    from econ_interp.shared.guards import Blocked,frozen,no_go,verify_sources
    root=package_root()
    path=Path(path).resolve()
    require_step('build');no_go(root);verify_sources(root)
    if frozen(root): raise Blocked('Do not rewrite a frozen study configuration')
    if not path.is_relative_to(root/'config'):
        raise ValueError('Study configuration output must remain under config/')
    value=StimuliConfig.model_validate(configuration())
    Path(path).write_text('# User-authorized AI-resolved Step 1a design. See plans/STUDY_DESIGN.md.\n'
                         '# Reproduce with econ_interp.stage0.stimuli.design.write_configuration; freeze before confirmation.\n'
                         +yaml.safe_dump(value.model_dump(),sort_keys=False,width=100))
    return value

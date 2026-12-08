# Wiring: Consumes verified secondary joint/independent artifacts for history-conditioned fits
# and paired cluster comparisons. Called by scripts/joint_analysis.py.
"""Separate secondary history-conditional fits and cluster-paired comparisons."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from econ_interp.shared.release import verify_joint_handoff
from econ_interp.shared.io import read_json,read_parquet,write_json,file_hash,digest
from econ_interp.shared.guards import Blocked
from econ_interp.stage0.behavior.data import binary
from econ_interp.stage0.behavior.fit import fit
from econ_interp.shared.analysis.bootstrap import interval


def analyze(joint_directory,independent_directory,cluster_map,specs,gates,*,grouping,bootstrap_seed):
    if grouping not in {'by_turn','by_sequence_and_turn'}: raise ValueError('Declare history-conditional fit grouping')
    joint_directory=Path(joint_directory); independent_directory=Path(independent_directory)
    verify_joint_handoff(joint_directory)
    completion=read_json(joint_directory/'complete.json'); baseline=read_json(independent_directory/'complete.json')
    if completion['condition']!='joint' or baseline['condition']!='independent': raise Blocked('Expected paired joint and independent arms')
    if completion['model']!=baseline['model']: raise Blocked('Paired arms must use the same model')
    if read_json(joint_directory/'records/identity.json')['inputs']['baseline_sha256']!=digest({'identity':baseline['identity'],'results_sha256':baseline['results_sha256']}):
        raise Blocked('Analysis baseline differs from the one bound at collection')
    def rows(directory,report):
        result=[]
        for name,sha in report['results_sha256'].items():
            path=(directory/name).resolve()
            if not path.is_relative_to(directory.resolve()) or file_hash(path)!=sha: raise ValueError('Score integrity failure')
            result.extend(read_parquet(path))
        return result
    independent={r['id']:r for r in rows(independent_directory,baseline)}
    grouped=defaultdict(list); pairs=defaultdict(list)
    records=rows(joint_directory,completion)
    # Every transcript must lie within one supplied dependency cluster. This
    # forces reused histories/lotteries into connected components before bootstrap.
    sequence_clusters=defaultdict(set)
    for row in records: sequence_clusters[row['joint']['sequence_id']].add(cluster_map[row['problem_id']])
    if any(len(v)!=1 for v in sequence_clusters.values()): raise ValueError('Cluster map must connect every full joint sequence and reused problem')
    for row in records:
        p=row['prompt']
        if p['formal']['kind']!='choice' or len(p['labels'])!=2: continue
        if row['split'] not in {'pilot','train','validation'}: raise Blocked('Fit scope excludes profile/test observations')
        source=independent[row['joint']['source_prompt_id']]
        if source['prompt']!=p: raise ValueError('Independent/joint formal-presentation join mismatch')
        a=p['label_roles'].index('a'); b=1-a
        gap=lambda r:r['readout']['label_logits'][a]-r['readout']['label_logits'][b]
        cluster=cluster_map[row['problem_id']]
        pairs[cluster].append(gap(row)-gap(source))
        group=str(row['joint']['turn']) if grouping=='by_turn' else row['joint']['sequence_id']+':'+str(row['joint']['turn'])
        grouped[group].append({**p,'id':row['id'],'readout':row['readout'],'model_revision':row['model_revision']})
    if not pairs: raise ValueError('No paired binary observations')
    # Equal dependency-cluster weight; duplicated turns do not inflate sample size.
    cluster_rows=[{'cluster_id':key} for key in sorted(pairs)]
    paired=interval([float(np.mean(pairs[key])) for key in sorted(pairs)],cluster_rows,
        repetitions=gates['bootstrap']['gate_B'],level=.95,seed=bootstrap_seed,stratify=False)
    fits={key:[fit(binary(items,cluster_map,{}),spec,gates,allowed_splits={'pilot','train','validation'}) for spec in specs] for key,items in grouped.items()}
    return {'analysis':'secondary','condition':'joint','grouping':grouping,'fits':fits,
        'paired_joint_minus_independent_gap':paired,'sampling_unit':'whole connected transcript/problem cluster; equal cluster weight',
        'interpretation':'conditional on realized histories; not fresh stochastic conversation rollouts',
        'scientific_gate_evidence':False,'identity':digest({'joint':completion['identity'],'baseline':baseline['identity'],'clusters':cluster_map,'specs':specs,'grouping':grouping})}

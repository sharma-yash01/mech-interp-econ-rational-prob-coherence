# Wiring: Operator CLI for secondary saved-history analysis through econ_interp.stage0.joint_analysis; writes
# analysis outputs under explicit grouping/configuration.
import argparse
from pathlib import Path
import yaml
from econ_interp.shared.io import read_json,read_parquet,write_json
from econ_interp.shared.paths import package_root
from econ_interp.stage0.joint_analysis import analyze,analyze_profile
p=argparse.ArgumentParser(description='Explicit secondary history-conditional analysis')
p.add_argument('--kind',choices=['choice','profile'],default='choice')
p.add_argument('--joint',type=Path,required=True); p.add_argument('--independent',type=Path,required=True)
p.add_argument('--gates',type=Path,required=True); p.add_argument('--bootstrap-seed',type=int,required=True)
p.add_argument('--clusters',type=Path); p.add_argument('--specs',type=Path)
p.add_argument('--label-fits',type=Path,help='fits.parquet from the crossed independent fit of the same data')
p.add_argument('--grouping',choices=['by_turn','by_sequence_and_turn']); p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if 'secondary' not in a.output.name and 'exploratory' not in a.output.name: p.error('Output must be labeled secondary or exploratory')
gates=yaml.safe_load(a.gates.read_text())
if a.kind=='choice':
    if not all((a.clusters,a.specs,a.label_fits,a.grouping)): p.error('Choice histories need --clusters, --specs, --label-fits and --grouping')
    labels={r['id']:r['params']['label'] for r in read_parquet(a.label_fits)}
    specs=[s for s in read_json(a.specs) if s['id'] in labels]
    result=analyze(a.joint,a.independent,read_json(a.clusters),specs,gates,grouping=a.grouping,bootstrap_seed=a.bootstrap_seed,label_estimates=labels)
else:
    from econ_interp.stage0.profile.adapter import Scorer
    root=package_root(); policy=yaml.safe_load((root/'config/scientific-spec.yaml').read_text())
    scorer=Scorer(root,read_json(root/'config/analysis/profile-bindings.json'))
    result=analyze_profile(a.joint,a.independent,scorer,gates,seu_forms=policy['profile']['seu_forms'],seed=a.bootstrap_seed)
write_json(a.output,result)

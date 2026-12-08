# Wiring: Operator CLI for secondary saved-history fitting through econ_interp.stage0.joint_analysis; writes
# analysis outputs under explicit grouping/configuration.
import argparse
from pathlib import Path
import yaml
from econ_interp.shared.io import read_json,write_json
from econ_interp.stage0.joint_analysis import analyze
p=argparse.ArgumentParser(description='Explicit secondary history-conditional fits')
p.add_argument('--joint',type=Path,required=True); p.add_argument('--independent',type=Path,required=True)
p.add_argument('--clusters',type=Path,required=True); p.add_argument('--specs',type=Path,required=True)
p.add_argument('--gates',type=Path,required=True); p.add_argument('--grouping',choices=['by_turn','by_sequence_and_turn'],required=True)
p.add_argument('--bootstrap-seed',type=int,required=True); p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if 'secondary' not in a.output.name and 'exploratory' not in a.output.name: p.error('Output must be labeled secondary or exploratory')
write_json(a.output,analyze(a.joint,a.independent,read_json(a.clusters),read_json(a.specs),yaml.safe_load(a.gates.read_text()),grouping=a.grouping,bootstrap_seed=a.bootstrap_seed))

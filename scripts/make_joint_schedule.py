# Wiring: Uses econ_interp.shared.joint to turn a completed independent baseline and explicit history policy
# into a joint sequence manifest.
"""Explicit operator-declared sequence construction from a completed baseline."""
import argparse
from pathlib import Path
from econ_interp.shared.io import read_json,write_json
from econ_interp.shared.joint import schedule_from_baseline
p=argparse.ArgumentParser()
p.add_argument('--baseline',type=Path,required=True)
p.add_argument('--baseline-relative-path',required=True,help='Baseline directory relative to the execution package root')
p.add_argument('--group-by',choices=['problem_id','matched_set_id','profile_dataset'],required=True)
p.add_argument('--sort-by',nargs='+',required=True,choices=['template','frame','order','item_index','wording_id','id'])
p.add_argument('--maximum-turns',type=int,required=True); p.add_argument('--maximum-context-tokens',type=int,required=True)
p.add_argument('--analysis-grouping',required=True); p.add_argument('--output',type=Path,required=True)
p.add_argument('--profile-afriat-block-turns',type=int)
p.add_argument('--sequence-orders',nargs='+',choices=['forward','reverse'],default=['forward'])
a=p.parse_args()
try:
    value=schedule_from_baseline(a.baseline,a.baseline_relative_path,
        group_by=a.group_by,sort_by=a.sort_by,maximum_turns=a.maximum_turns,
        maximum_context_tokens=a.maximum_context_tokens,analysis_grouping=a.analysis_grouping,sequence_orders=a.sequence_orders,
        profile_afriat_block_turns=a.profile_afriat_block_turns)
except (ValueError, OSError, KeyError) as exc:
    p.error(str(exc))
if a.output.exists() and read_json(a.output)!=value: p.error('Existing sequence manifest differs; use a new path')
write_json(a.output,value)

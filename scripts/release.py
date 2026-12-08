#!/usr/bin/env python3
# Wiring: Dispatches econ_interp.shared.release bundling/readiness/verification so deployment remains
# self-contained.
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.release import bundle,verify_bundle,readiness,verify_joint_handoff
from econ_interp.shared.io import write_json

p=argparse.ArgumentParser(description='Y1 release integrity and scoped readiness')
p.add_argument('action',choices=['readiness','bundle','verify-bundle','verify-joint'])
p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
p.add_argument('--output',type=Path)
p.add_argument('--source-only',action='store_true',help='bundle: omit generated stimuli; rebuild them before collection')
a=p.parse_args()
if a.source_only and a.action!='bundle': p.error('--source-only requires bundle')
if a.action=='bundle':
    if a.output is None: p.error('--output is required')
    result=bundle(a.root,a.output,include_stimuli=not a.source_only)
elif a.action=='verify-bundle': result=verify_bundle(a.root)
elif a.action=='verify-joint': result=verify_joint_handoff(a.root)
else:
    result=readiness(a.root)
    if a.output: write_json(a.output,result)
print(json.dumps(result,indent=2))
raise SystemExit(2 if result.get('status')=='NOT_FULL_SUITE_READY' else 0)

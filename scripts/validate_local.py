# Wiring: Discovers package tests and writes source-bound local-software evidence consumed by
# sweep readiness; no production inference.
"""Offline acceptance with machine-readable evidence. Does not query study models."""
import argparse
from pathlib import Path
import platform
import sys
import time
import unittest
import importlib.metadata
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.io import write_json,source_hash,file_hash,digest

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=Path('reports/readiness/local-software.json'))
a=p.parse_args(); root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'tests'))
analysis=root/'src/econ_mechanistic'
started=time.monotonic()
suite=unittest.defaultTestLoader.discover(str(root/'tests'))
if not (analysis/'shared/path_patching.py').is_file(): raise SystemExit('Missing bundled analysis module')
result=unittest.TextTestRunner(verbosity=2).run(suite)
# Optional MPS checks can skip on other platforms. Architecture/component/path
# dependencies must not skip: no successful local acceptance with missing HF.
mandatory_skips=[(str(t),why) for t,why in result.skipped if any(key in str(t) for key in ('HuggingFace','Components','PathPatching','Joint','Adaptive','Scorers'))]
report={'status':'OFFLINE_VERIFIED' if result.wasSuccessful() and not mandatory_skips else 'FAILED',
    'tests':result.testsRun,'failures':[(str(t),msg) for t,msg in result.failures],
    'errors':[(str(t),msg) for t,msg in result.errors],'skipped':[(str(t),why) for t,why in result.skipped],
    'source_sha256':source_hash(),'analysis_source_sha256':digest({str(p.relative_to(analysis)):file_hash(p) for p in sorted(analysis.rglob('*.py'))}),'platform':platform.platform(),'machine':platform.machine(),
    'seconds':time.monotonic()-started,'study_model_inference':False,'cloud_acceptance':False}
from econ_interp.shared.config import PARALLEL_DEPENDENCIES
versions={}
for name in PARALLEL_DEPENDENCIES:
    try:versions[name]=importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:versions[name]=None
report['parallel_acceptance']={'sdk_installed_versions':versions,'sdk_pins_installed':versions==PARALLEL_DEPENDENCIES,
    'sdk_contract_tests':'injected clients; not live AWS','gpu_target_accepted':False,'multi_host_target_accepted':False}
write_json(a.output,report)
raise SystemExit(0 if report['status']=='OFFLINE_VERIFIED' else 1)

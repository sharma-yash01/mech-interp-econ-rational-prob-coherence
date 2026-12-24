# Wiring: Exercises econ_interp.shared.capture_config, econ_interp.shared.capture_budget, econ_interp.shared.config via
# scripts/validate_local.py and unittest discovery; checks this part of the experiment before
# target acceptance.
"""Production capture policy, CLI precedence, storage sizing and identity isolation."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import yaml

from econ_interp.shared.capture_config import CAPTURE_COMPONENTS, CAPTURE_MODES, capture_recording
from econ_interp.shared.capture_budget import check_capacity
from econ_interp.shared.config import RunConfig, add_collection_arguments, load, run_from_arguments
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import RecordStore, read_json
from econ_interp.shared.sweep import Sweep, jobs, output_root

ROOT = Path(__file__).resolve().parents[1]


class CapturePolicy(unittest.TestCase):
    def setUp(self):
        self.sweep = load(ROOT/'config/experiment/full-sweep.yaml', Sweep)

    def test_one_mode_controls_every_model_condition_and_phase(self):
        roots = set()
        for mode in CAPTURE_MODES:
            sweep = Sweep.model_validate({**self.sweep.model_dump(), 'capture': mode})
            expanded = jobs(ROOT, sweep)
            self.assertEqual(len(expanded), 36)
            roots.add(str(output_root(sweep)))
            for job in expanded:
                run = job['run']
                self.assertEqual(run.capture, mode)
                self.assertEqual(run.recording.components, CAPTURE_COMPONENTS[mode])
                self.assertTrue(Path(run.output_path).is_relative_to(output_root(sweep)))
                if mode != 'off':
                    self.assertEqual(run.recording.trajectories, 'all_candidates')
                    self.assertEqual(run.recording.storage_dtype, 'bfloat16')
                    self.assertGreaterEqual(run.recording.temporary_bytes, run.recording.shard_bytes)
                    self.assertEqual((run.batch_size,run.candidate_batch_size),(1,1))
        self.assertEqual(len(roots), 3)

    def test_policy_is_not_shared_mutable_state(self):
        first=capture_recording('components'); first['components'].clear()
        self.assertEqual(len(capture_recording('components')['components']),6)
        with self.assertRaises(ValueError): capture_recording('none')

    def test_individual_cli_resolves_same_profile_as_production(self):
        parser=argparse.ArgumentParser(); add_collection_arguments(parser)
        for mode in CAPTURE_MODES:
            args=parser.parse_args(['--config',str(ROOT/'config/experiment/stage0.yaml'),'--capture',mode])
            run,_=run_from_arguments(args)
            sweep=Sweep.model_validate({**self.sweep.model_dump(),'capture':mode})
            self.assertEqual(run.recording, jobs(ROOT,sweep,'pilot-inference')[0]['run'].recording)

    def test_changed_capture_cannot_resume_existing_identity(self):
        self.assertEqual(self.sweep.capture, 'off')
        full=jobs(ROOT,self.sweep.model_copy(update={'capture': 'components'}),'pilot-inference')[0]['run']
        off=Sweep.model_validate({**self.sweep.model_dump(),'capture':'off'})
        behavior=jobs(ROOT,off,'pilot-inference')[0]['run']
        with tempfile.TemporaryDirectory() as d:
            RecordStore(d,behavior.model_dump()).put('p',{'value':1})
            with self.assertRaisesRegex(ValueError,'identity mismatch'):
                RecordStore(d,full.model_dump())

    def test_cli_mode_replaces_stale_file_recording_settings(self):
        parser=argparse.ArgumentParser(); add_collection_arguments(parser)
        document=yaml.safe_load((ROOT/'config/experiment/stage0.yaml').read_text())
        document.update(capture='residual',recording={'components':['residual'],'trajectories':'prompt','shard_bytes':4096})
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.yaml'; path.write_text(yaml.safe_dump(document))
            for mode in CAPTURE_MODES:
                run,_=run_from_arguments(parser.parse_args(['--config',str(path),'--capture',mode]))
                self.assertEqual(run.recording.components,CAPTURE_COMPONENTS[mode])
                if mode!='off':
                    self.assertEqual(run.recording.trajectories,'all_candidates')
                    self.assertEqual(run.recording.shard_bytes,64*1024**2)

    def test_full_job_budget_counts_all_lengths_and_quadratic_components(self):
        capture_sweep = self.sweep.model_copy(update={'capture': 'components'})
        run=jobs(ROOT,capture_sweep,'pilot-inference')[0]['run']
        fake_sites=[SimpleNamespace(name='attention'),SimpleNamespace(name='residual')]
        def shape(site,length,model,config):
            return [1,2,length,length] if site.name=='attention' else [1,length,4]
        with tempfile.TemporaryDirectory() as d, redirect_stdout(StringIO()), \
                patch('econ_interp.shared.components.sites',return_value=fake_sites), \
                patch('econ_interp.shared.components.shape',side_effect=shape), \
                patch('econ_interp.shared.capture_budget.shutil.disk_usage',return_value=SimpleNamespace(free=10**15)) as disk:
            output=Path(d)/'mounted/job'; report=Path(d)/'capacity.json'
            result=check_capacity(output,report,[2,3,3],None,None,run)
            self.assertEqual(result['trajectory_count'],3)
            self.assertEqual(result['tensor_bytes'],2*((2*2*2+2*4)+2*(2*3*3+3*4)))
            self.assertEqual(disk.call_args.args[0],output.parent)
            self.assertEqual(read_json(report),result)
            disk.return_value=SimpleNamespace(free=1)
            with self.assertRaisesRegex(Blocked,'Insufficient disk'):
                check_capacity(output,report,[2,3,3],None,None,run)
            self.assertEqual(read_json(report)['available_bytes'],1)

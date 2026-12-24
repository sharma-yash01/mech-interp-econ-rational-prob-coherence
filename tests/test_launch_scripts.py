# Wiring: Exercises shell launchers and CLI forwarding via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Shell launch contracts, without installs, CUDA, or study inference."""
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class LaunchScripts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='y1 launch test ')
        self.addCleanup(self.tmp.cleanup)
        path = Path(self.tmp.name)
        self.log = path/'calls.jsonl'
        self.fake = path/'python stub'
        # bash stub records argv exactly (including paths with spaces), then
        # consumes environment-validation stdin without executing its Python.
        self.fake.write_text('''#!/usr/bin/env bash
set -eu
/usr/bin/env python3 -c 'import json,os,sys; open(os.environ["Y1_TEST_LOG"],"a").write(json.dumps(sys.argv[1:])+"\\n")' "$@"
if [[ "${1:-}" == - ]]; then cat >/dev/null; fi
if [[ "${1:-}" == scripts/run_sweep.py && "${2:-}" == check ]]; then
    exit "${Y1_TEST_CHECK_EXIT:-0}"
fi
''')
        self.fake.chmod(0o755)
        self.env = {**os.environ, 'Y1_ROOT': str(ROOT), 'Y1_PYTHON': str(self.fake),
                    'Y1_TEST_LOG': str(self.log), 'Y1_SWEEP_CONFIG': 'config/path with spaces.yaml'}

    def run_script(self, name, *args):
        return subprocess.run(['bash', str(ROOT/'scripts'/name), *args],
                              env=self.env, cwd=self.tmp.name, capture_output=True, text=True)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_each_launcher_selects_only_its_own_phase(self):
        for script, phase in [('run_behavioral_pilot.sh', 'pilot-inference'),
                              ('run_rationality_profile.sh', 'profile-inference'),
                              ('run_behavioral_train_validation.sh', 'train-validation-inference')]:
            with self.subTest(script=script):
                self.log.unlink(missing_ok=True)
                result = self.run_script(script)
                self.assertEqual(result.returncode, 0, result.stderr)
                commands = self.calls()
                self.assertEqual(len(commands), 3)  # pip check, env audit, one phase
                self.assertEqual(commands[-1][:5], ['-u', 'scripts/run_interruptible.py',
                                 'scripts/run_sweep.py', 'collect', '--config'])
                self.assertIn('config/path with spaces.yaml', commands[-1])
                self.assertEqual(commands[-1][commands[-1].index('--phase')+1], phase)

    def test_inputs_only_never_queries_models(self):
        result = self.run_script('preflight_h100.sh', 'pilot-inference', '--inputs-only')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.calls()), 1)
        self.assertEqual(self.calls()[0][:2], ['scripts/run_sweep.py', 'check'])

    def test_failed_input_check_never_starts_model_preflight(self):
        self.env['Y1_TEST_CHECK_EXIT'] = '2'
        result = self.run_script('preflight_h100.sh', 'pilot-inference')
        self.assertEqual(result.returncode, 2)
        self.assertFalse(any('scripts/run_interruptible.py' in call for call in self.calls()))

    def test_preflight_dispatches_no_collection(self):
        result = self.run_script('preflight_h100.sh', 'pilot-inference')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('preflight', self.calls()[-1])
        self.assertIn('--apparatus-only', self.calls()[-2])
        self.assertFalse(any('collect' in call for call in self.calls()))

    def test_protected_or_unknown_phases_are_rejected_before_python(self):
        for script in ('run_experiment.sh', 'preflight_h100.sh'):
            for phase in ('test-inference', 'localization', 'all'):
                self.assertEqual(self.run_script(script, phase).returncode, 2)
        self.assertEqual(self.run_script('run_behavioral_pilot.sh', 'test-inference').returncode, 2)
        self.assertEqual(self.calls(), [])

    def test_help_does_not_install_or_query(self):
        for script in ('bootstrap_h100.sh', 'preflight_h100.sh', 'run_experiment.sh',
                       'run_behavioral_pilot.sh', 'run_rationality_profile.sh',
                       'run_behavioral_train_validation.sh'):
            self.assertEqual(self.run_script(script, '--help').returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_bootstrap_installs_one_project_without_siblings(self):
        root=Path(self.tmp.name)/'standalone'
        for name in ('src/econ_mechanistic/shared/path_patching.py','config/contracts/proposal.md','PLAN.md'):
            path=root/name; path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text('fixture')
        (root/'scripts').mkdir()
        shutil.copyfile(ROOT/'scripts/preflight_h100.sh',root/'scripts/preflight_h100.sh')
        venv=root/'.venv'; (venv/'bin').mkdir(parents=True)
        (venv/'pyvenv.cfg').write_text('include-system-site-packages = false\n')
        (venv/'bin/python').symlink_to(self.fake)
        fake_bin=Path(self.tmp.name)/'bin'; fake_bin.mkdir()
        uname=fake_bin/'uname'; uname.write_text('#!/bin/sh\necho Linux\n'); uname.chmod(0o755)
        self.env.update(Y1_ROOT=str(root),Y1_VENV=str(venv),PATH=str(fake_bin)+os.pathsep+self.env['PATH'])
        result=self.run_script('bootstrap_h100.sh')
        self.assertEqual(result.returncode,0,result.stderr)
        editable=[c for c in self.calls() if c[:4]==['-m','pip','install','--no-deps']]
        self.assertEqual(editable,[['-m','pip','install','--no-deps','-e',str(root)]])

    def test_capture_cli_overrides_environment_in_check_and_execution(self):
        self.env['Y1_CAPTURE']='off'
        result=self.run_script('preflight_h100.sh','pilot-inference','--capture','components','--inputs-only')
        self.assertEqual(result.returncode,0,result.stderr)
        call=self.calls()[0]
        self.assertEqual(call[call.index('--capture')+1],'components')
        self.log.unlink()
        result=self.run_script('run_behavioral_pilot.sh','--capture','residual')
        self.assertEqual(result.returncode,0,result.stderr)
        call=self.calls()[-1]
        self.assertEqual(call[call.index('--capture')+1],'residual')
        self.assertEqual(call.count('--capture'),1)

    def test_malformed_capture_option_never_dispatches(self):
        for script in ('run_experiment.sh','preflight_h100.sh'):
            result=self.run_script(script,'pilot-inference','--capture')
            self.assertEqual(result.returncode,2)
        self.assertEqual(self.calls(),[])

    def test_cloud_and_slurm_wrappers_preserve_capture_selection(self):
        self.env['Y1_PHASE']='pilot-inference'
        for script in ('launch/aws.sh','launch/carc.slurm'):
            self.log.unlink(missing_ok=True)
            result=self.run_script(script,'--capture','components')
            self.assertEqual(result.returncode,0,result.stderr)
            call=self.calls()[-1]
            self.assertEqual(call[call.index('--capture')+1],'components')

    def test_storage_selector_reaches_preflight_and_cloud_supervisor(self):
        result=self.run_script('preflight_h100.sh','pilot-inference','--inputs-only','--storage-env')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--storage-env',self.calls()[-1])
        self.log.unlink()
        self.env['Y1_PHASE']='pilot-inference'
        result=self.run_script('launch/aws.sh','--capture','components','--storage-env')
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('--storage-env',self.calls()[-1])

    def test_parallel_gpu_selection_reaches_cloud_supervisor(self):
        self.env['Y1_PHASE']='pilot-inference'
        result=self.run_script('launch/aws.sh','--parallel','--gpus','8','--storage-env')
        self.assertEqual(result.returncode,0,result.stderr)
        args=self.calls()[-1]
        self.assertIn('--parallel',args);self.assertEqual(args[args.index('--gpus')+1],'8')

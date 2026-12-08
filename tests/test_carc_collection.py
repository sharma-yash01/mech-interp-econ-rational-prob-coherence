# Wiring: Exercises CARC supervisor subprocess handling via scripts/validate_local.py and
# unittest discovery; checks this part of the experiment before target acceptance.
"""Exercise batch orchestration with subprocesses, without installs or inference."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT/'scripts/run_carc_collection.py'
PHASES = ['pilot-inference', 'profile-inference', 'train-validation-inference']


class CarcCollection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='y1 carc test ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)/'package'
        (self.root/'scripts').mkdir(parents=True)
        for path in ('src/econ_mechanistic/shared/path_patching.py', 'config/contracts/proposal.md', 'PLAN.md'):
            target = self.root/path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        venv = self.root.parent/'venv with spaces'
        (venv/'bin').mkdir(parents=True)
        (venv/'bin/python').symlink_to(sys.executable)
        self.log = self.root/'calls.jsonl'
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(('Y1_', 'SLURM_'))}
        self.env.update(Y1_ROOT=str(self.root), Y1_VENV=str(venv), SLURM_JOB_ID='1234',
                        Y1_CARC_MODULES='', Y1_BOOTSTRAP_PYTHON=sys.executable,
                        Y1_SWEEP_CONFIG='config with spaces.yaml')
        self.worker = self.root/'worker.py'
        self.worker.write_text('''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
with Path('calls.jsonl').open('a') as f:
    f.write(json.dumps(args)+'\\n')
stage = args[0]
if stage == 'check':
    phase = args[args.index('--phase')+1]
    Path(args[args.index('--output')+1]).write_text('{}')
    sys.exit(2 if phase == os.environ.get('FAIL_PHASE') else 0)
if stage == 'collect' and os.environ.get('INTERRUPT_TEST'):
    import signal, subprocess, time
    child = subprocess.Popen([sys.executable, '-c', "import signal,time; from pathlib import Path; signal.signal(signal.SIGTERM, lambda *a: (Path('child-stopped').touch(), exit(0))); Path('child-ready').touch(); time.sleep(30)"])
    def stop(*args):
        child.wait(timeout=5)
        Path('parent-stopped').touch()
        sys.exit(130)
    signal.signal(signal.SIGTERM, stop)
    while not Path('child-ready').exists(): time.sleep(.01)
    Path('ready').touch()
    time.sleep(30)
sys.exit(int(os.environ.get('FAIL_'+stage.upper(), '0')))
''')
        for name, stage in [('bootstrap_h100.sh', 'bootstrap'), ('run_experiment.sh', 'collect')]:
            (self.root/'scripts'/name).write_text(
                f'exec {shlex.quote(sys.executable)} {shlex.quote(str(self.worker))} {stage} "$@"\n')
        (self.root/'scripts/run_sweep.py').write_text(self.worker.read_text())
        (self.root/'scripts/run_carc_collection.py').write_text(RUNNER.read_text())

    def run_job(self, *args):
        return subprocess.run([sys.executable, str(RUNNER), *args], env=self.env,
                              capture_output=True, text=True, timeout=15)

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def report(self):
        return next(json.loads(path.read_text()) for path in (self.root/'reports/readiness').glob('carc-*.json')
                    if 'stages' in json.loads(path.read_text()))

    def test_default_bootstraps_then_checks_then_collects_pilot(self):
        result = self.run_job()
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual([call[0] for call in calls], ['bootstrap', 'check', 'collect'])
        self.assertIn('--target', calls[1])
        self.assertIn('config with spaces.yaml', calls[1])
        self.assertEqual(calls[-1], ['collect', 'pilot-inference'])
        self.assertEqual(self.report()['status'], 'REQUESTED_COLLECTION_COMPLETE')
        self.assertFalse(self.report()['full_experiment_complete'])

    def test_all_checks_every_phase_before_collecting_any(self):
        result = self.run_job('--all')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([c[0] for c in self.calls()], ['bootstrap']+['check']*3+['collect']*3)
        self.assertEqual([c[1] for c in self.calls()[-3:]], PHASES)

    def test_missing_later_inputs_prevent_even_pilot_collection(self):
        self.env['FAIL_PHASE'] = 'profile-inference'
        self.assertEqual(self.run_job('--all').returncode, 2)
        self.assertEqual([c[0] for c in self.calls()], ['bootstrap']+['check']*3)
        self.assertEqual(self.report()['status'], 'BLOCKED')

    def test_bootstrap_and_collection_failures_stop_followup_work(self):
        self.env['FAIL_BOOTSTRAP'] = '17'
        self.assertEqual(self.run_job('--all').returncode, 17)
        self.assertEqual(self.calls(), [['bootstrap']])
        self.log.unlink()
        del self.env['FAIL_BOOTSTRAP']
        self.env['FAIL_COLLECT'] = '19'
        self.assertEqual(self.run_job('--all').returncode, 19)
        self.assertEqual([c for c in self.calls() if c[0] == 'collect'], [['collect', PHASES[0]]])

    def test_explicit_subset_has_canonical_order_without_implicit_next_phase(self):
        result = self.run_job('--phase', PHASES[1], '--phase', PHASES[0])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([c for c in self.calls() if c[0] == 'collect'],
                         [['collect', p] for p in PHASES[:2]])

    def test_invalid_or_protected_phase_and_mixed_selection_are_rejected(self):
        for args in [('--phase', 'test-inference'), ('--all', '--phase', PHASES[0]),
                     ('--phase', PHASES[0], '--phase', PHASES[0])]:
            self.assertEqual(self.run_job(*args).returncode, 2)
        self.assertEqual(self.calls(), [])

    def test_no_allocation_or_missing_workspace_or_wrong_python_cannot_install(self):
        del self.env['SLURM_JOB_ID']
        self.assertEqual(self.run_job().returncode, 2)
        self.env['SLURM_JOB_ID'] = '1234'
        self.env['Y1_PYTHON'] = '/unrelated/python'
        self.assertEqual(self.run_job().returncode, 2)
        del self.env['Y1_PYTHON']
        (self.root/'config/contracts/proposal.md').unlink()
        self.assertEqual(self.run_job().returncode, 2)
        self.assertEqual(self.calls(), [])

    def test_competing_job_is_refused_before_bootstrap(self):
        directory = self.root/'reports/readiness'
        directory.mkdir(parents=True)
        with (directory/'.carc-collection.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.run_job()
        self.assertEqual(result.returncode, 2)
        self.assertIn('Another combined CARC collector', result.stderr)
        self.assertEqual(self.calls(), [])

    def test_usr1_reaches_child_group_and_no_next_phase_starts(self):
        self.env['INTERRUPT_TEST'] = '1'
        proc = subprocess.Popen([sys.executable, str(RUNNER), '--all'], env=self.env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic()+10
            while not (self.root/'ready').exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertTrue((self.root/'ready').exists())
            proc.send_signal(signal.SIGUSR1)
            out, err = proc.communicate(timeout=10)
            self.assertEqual(proc.returncode, 128+signal.SIGUSR1, out+err)
            self.assertTrue((self.root/'child-stopped').exists())
            self.assertTrue((self.root/'parent-stopped').exists())
            self.assertEqual(self.report()['status'], 'INTERRUPTED')
            self.assertEqual(len([c for c in self.calls() if c[0] == 'collect']), 1)
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.communicate(timeout=10)

    def test_slurm_wrapper_uses_submission_root_and_requires_allocation(self):
        wrapper = ROOT/'scripts/launch/carc_collection.slurm'
        del self.env['Y1_ROOT']
        self.env['SLURM_SUBMIT_DIR'] = str(self.root)
        result = subprocess.run(['bash', str(wrapper)], env=self.env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        del self.env['SLURM_JOB_ID']
        result = subprocess.run(['bash', str(wrapper)], env=self.env, capture_output=True, text=True, timeout=15)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.calls()), 3)

    def test_help_is_available_without_an_allocation(self):
        del self.env['SLURM_JOB_ID']
        self.assertEqual(self.run_job('--help').returncode, 0)
        result = subprocess.run(['bash', str(ROOT/'scripts/launch/carc_collection.slurm'), '--help'],
                                env=self.env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_capture_forwarded_identically_to_checks_and_collection(self):
        self.env['Y1_CAPTURE']='off'
        result=self.run_job('--capture','components')
        self.assertEqual(result.returncode,0,result.stderr)
        for call in self.calls()[1:]:
            self.assertEqual(call[call.index('--capture')+1],'components')

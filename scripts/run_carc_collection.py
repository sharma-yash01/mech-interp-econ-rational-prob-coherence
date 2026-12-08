# Wiring: Scheduler-facing supervisor for setup and eligible collection phases; forwards capture
# settings to the existing launchers.
"""Bootstrap and supervise complete behavioral phases inside one CARC allocation.

Standard library only: this runs before the isolated environment exists. Scientific
eligibility, full model coverage and resume validation stay in the existing sweep.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_interp.shared.capture_config import CAPTURE_MODES


PHASES = ('pilot-inference', 'profile-inference', 'train-validation-inference')


def now():
    return datetime.now(timezone.utc).isoformat()


class Interrupted(Exception):
    pass


class Supervisor:
    def __init__(self, root, env, phases, report):
        self.root, self.env, self.report = root, env, report
        self.child = None
        self.signum = None
        self.interrupted_at = None
        self.state = dict(schema_version=1, status='STARTING', job_id=env['SLURM_JOB_ID'],
                          phases=phases, started_at=now(), stages=[],
                          scientific_gate_evidence=False, full_experiment_complete=False)

    def save(self, status):
        self.state.update(status=status, updated_at=now())
        temporary = self.report.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.state, indent=2)+'\n')
        temporary.replace(self.report)

    def stop(self, signum, _frame):
        if self.signum is None:
            self.signum = signum
            self.interrupted_at = time.monotonic()
        self.signal_child(signal.SIGTERM)

    def signal_child(self, signum):
        if self.child is not None:
            try:
                os.killpg(self.child.pid, signum)
            except ProcessLookupError:
                pass

    def run(self, stage, command):
        if self.signum is not None:
            raise Interrupted
        entry = dict(stage=stage, started_at=now())
        self.state['stages'].append(entry)
        self.save('RUNNING')
        print(f'[{now()}] {stage}', flush=True)
        # No shell interpolation or output capture: children stream into Slurm's
        # combined stdout/stderr. A process group includes bootstrap's pip children.
        self.child = subprocess.Popen(command, cwd=self.root, env=self.env, start_new_session=True)
        if self.signum is not None:
            self.signal_child(signal.SIGTERM)
        while True:
            try:
                code = self.child.wait(timeout=1)
                break
            except subprocess.TimeoutExpired:
                if self.interrupted_at is not None and time.monotonic()-self.interrupted_at >= 90:
                    self.signal_child(signal.SIGKILL)
        # A shell can exit before its pip/Python descendants finish cleanup.
        # Keep supervising the group even after the immediate child is reaped.
        while self.interrupted_at is not None:
            try:
                os.killpg(self.child.pid, 0)
            except ProcessLookupError:
                break
            if time.monotonic()-self.interrupted_at >= 90:
                self.signal_child(signal.SIGKILL)
                break
            time.sleep(.1)
        self.child = None
        entry.update(exit_code=code, finished_at=now())
        self.save('RUNNING')
        if self.signum is not None:
            raise Interrupted
        return code

    def execute(self):
        previous = {s: signal.signal(s, self.stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
        try:
            capture_args = ['--capture', self.env['Y1_CAPTURE']] if self.env.get('Y1_CAPTURE') else []
            code = self.run('bootstrap', ['bash', 'scripts/bootstrap_h100.sh'])
            if code:
                self.save('BOOTSTRAP_FAILED')
                return code if code > 0 else 1
            # Check every requested phase, including eligibility and the installed
            # lock, before ANY checkpoint is loaded. Report all missing prerequisites.
            failed = False
            for phase in self.state['phases']:
                code = self.run('inputs:'+phase, [self.env['Y1_PYTHON'], '-u',
                    'scripts/run_sweep.py', 'check', '--target',
                    '--config', self.env.get('Y1_SWEEP_CONFIG', 'config/experiment/full-sweep.yaml'),
                    '--phase', phase, *capture_args, '--output', str(self.report.parent/(self.report.stem+'-'+phase+'.json'))])
                failed = bool(code) or failed
            if failed:
                self.save('BLOCKED')
                print('Requested phases have unresolved prerequisites; no collection started.', flush=True)
                return 2
            for phase in self.state['phases']:
                code = self.run('collect:'+phase, ['bash', 'scripts/run_experiment.sh', phase, *capture_args])
                if code:
                    self.save('COLLECTION_STOPPED')
                    return code if code > 0 else 1
            self.save('REQUESTED_COLLECTION_COMPLETE')
            return 0
        except Interrupted:
            self.state['signal'] = signal.Signals(self.signum).name
            self.save('INTERRUPTED')
            print('Interrupted. Resubmit unchanged inputs to resume verified records.', flush=True)
            return 128+self.signum
        except OSError as exc:
            self.state['reason'] = str(exc)
            self.save('FAILED')
            print(str(exc), flush=True)
            return 2
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--phase', action='append', choices=PHASES,
                           help='Repeat for already eligible phases; defaults to pilot-inference')
    selection.add_argument('--all', action='store_true', help='Require all three phases ready before any collection')
    parser.add_argument('--capture', choices=CAPTURE_MODES,
                        help='Central capture policy; overrides Y1_CAPTURE')
    args = parser.parse_args()
    env = dict(os.environ)
    if args.capture is not None:
        env['Y1_CAPTURE'] = args.capture
    if env.get('Y1_CAPTURE') and env['Y1_CAPTURE'] not in CAPTURE_MODES:
        parser.error('Invalid Y1_CAPTURE')
    if not re.fullmatch(r'[0-9]+', env.get('SLURM_JOB_ID', '')):
        parser.error('Run inside a Slurm allocation using scripts/launch/carc_collection.slurm')
    requested = PHASES if args.all else (args.phase or ['pilot-inference'])
    if len(set(requested)) != len(requested):
        parser.error('Do not repeat a phase')
    phases = [phase for phase in PHASES if phase in requested]
    root = Path(env.get('Y1_ROOT', Path(__file__).resolve().parents[1])).resolve()
    for path in ('scripts/bootstrap_h100.sh', 'scripts/run_experiment.sh', 'scripts/run_sweep.py',
                 'src/econ_mechanistic/shared/path_patching.py', 'config/contracts/proposal.md', 'PLAN.md'):
        if not (root/path).is_file():
            parser.error(f'Missing standalone package prerequisite: {root/path}.')
    # Absolute environment paths avoid cwd-dependent bootstrap/collection mismatch.
    venv = Path(os.path.abspath(root/env.get('Y1_VENV', '.venv')))
    python = str(venv/'bin/python')
    if env.get('Y1_PYTHON') and os.path.abspath(root/env['Y1_PYTHON']) != python:
        parser.error('Y1_PYTHON must equal Y1_VENV/bin/python; unset it to use the bootstrapped environment')
    env.update(Y1_ROOT=str(root), Y1_VENV=str(venv), Y1_PYTHON=python,
               PYTHONUNBUFFERED='1', TOKENIZERS_PARALLELISM='false')
    directory = root/'reports/readiness'
    directory.mkdir(parents=True, exist_ok=True)
    # Concurrent jobs on one checkout could alter shared locks, manifests and output.
    # Keep the inode after exit; unlinking a flock file introduces a locking race.
    with (directory/'.carc-collection.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('Another combined CARC collector is using this checkout')
        report = directory/f"carc-{env['SLURM_JOB_ID']}-{time.time_ns()}.json"
        print(f'Execution report: {report}', flush=True)
        return Supervisor(root, env, phases, report).execute()


if __name__ == '__main__':
    raise SystemExit(main())

"""Exercise the detached shell pipeline using mocks; no installation or inference."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


SCRIPT = Path(__file__).resolve().parents[1]/'scripts/run_lambda_residual_nov29.sh'


class LambdaLauncher(unittest.TestCase):
    def executable(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text); path.chmod(0o700)

    def launch(self, failure='', concurrent=False):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        base = Path(temp.name).resolve(); root = base/'package'; binaries = base/'bin'
        root.mkdir(); binaries.mkdir()
        interpreter = base/'test-python'; interpreter.symlink_to(sys.executable)
        for name in ('src/econ_interp/shared/storage_filesystem.py','src/econ_interp/shared/storage_runtime.py',
                     'scripts/step01a_build.py','scripts/step02_behavior.py','scripts/run_interruptible.py'):
            path = root/name; path.parent.mkdir(parents=True, exist_ok=True); path.touch()
        self.executable(root/'scripts/bootstrap_h100.sh', '''#!/bin/bash
echo bootstrap >> "$LAUNCH_EVENTS"
if [[ "${LAUNCH_HOLD:-}" == 1 ]]; then sleep 2; fi
[[ "$LAUNCH_FAILURE" != bootstrap ]]
''')
        self.executable(root/'.venv/bin/python', '''#!/bin/bash
echo "$*" >> "$LAUNCH_EVENTS"
if [[ "$*" == *step01a_build.py* ]]; then
    mkdir -p artifacts/stimuli
    echo '{}' > artifacts/stimuli/design_manifest.json
    echo '{"status":"PASS"}' > artifacts/stimuli/construction_acceptance.json
elif [[ "$*" == *--preflight* && "$LAUNCH_FAILURE" == preflight ]]; then
    exit 7
elif [[ "$*" == *run_interruptible.py* ]]; then
    echo JOB_HANDOFF_COMMITTED
    touch "$LAUNCH_DONE"
elif [[ "$*" == '-' ]]; then
    cat > /dev/null
    test -f artifacts/stimuli/construction_acceptance.json
fi
''')
        (root/'.venv/pyvenv.cfg').touch()
        self.executable(binaries/'uname', '#!/bin/sh\necho Linux\n')
        self.executable(binaries/'mountpoint', '#!/bin/sh\nexit 0\n')
        self.executable(binaries/'findmnt', '#!/bin/sh\necho ext4\n')
        self.executable(binaries/'df', '#!/bin/sh\necho fixture-disk\n')
        self.executable(binaries/'realpath', '#!'+str(interpreter)+'\nimport os,sys\nprint(os.path.realpath(sys.argv[-1]))\n')
        self.executable(binaries/'flock', '#!'+str(interpreter)+'''
import fcntl,sys
try: fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError: sys.exit(1)
''')
        events = base/'events'; done = base/'done'
        env = {**os.environ, 'PATH':str(binaries)+os.pathsep+os.environ['PATH'],
               'Y1_ROOT':str(root), 'Y1_RUN':'fixture-residual',
               'Y1_OPERATOR_ENV':str(base/'operator.env'),
               'Y1_STORAGE_REMOTE_BUDGET_BYTES':'700000000000',
               'LAUNCH_EVENTS':str(events), 'LAUNCH_DONE':str(done), 'LAUNCH_FAILURE':failure,
               'LAUNCH_HOLD':'1' if concurrent else '0'}
        started = subprocess.run(['bash',str(SCRIPT)], env=env, text=True, capture_output=True, timeout=10)
        self.assertEqual(started.returncode,0,started.stderr)
        self.assertIn('You can log off',started.stdout)
        if concurrent:
            duplicate = subprocess.run(['bash',str(SCRIPT)], env=env, text=True, capture_output=True, timeout=10)
            self.assertNotEqual(duplicate.returncode,0)
            self.assertIn('Another Lambda residual launcher is active',duplicate.stderr)
        log = root/'reports/readiness/fixture-residual-collection.log'
        deadline = time.monotonic()+10
        while time.monotonic() < deadline:
            content = log.read_text() if log.exists() else ''
            if done.exists() or 'Pipeline stopped' in content: break
            time.sleep(.05)
        else: self.fail('Detached mock worker did not finish: '+content)
        return events.read_text().splitlines(), content, root, base

    def test_bootstrap_build_preflight_and_residual_collection_are_ordered(self):
        events, log, root, base = self.launch()
        self.assertEqual(events[0],'bootstrap')
        self.assertIn('step01a_build.py',events[1])
        preflight = next(i for i,s in enumerate(events) if '--preflight' in s)
        collection = next(i for i,s in enumerate(events) if 'run_interruptible.py' in s)
        self.assertLess(preflight,collection)
        for i in (preflight,collection):
            self.assertIn('--capture residual',events[i])
            self.assertIn('--storage-env',events[i])
            self.assertIn('--model-config-path config/models/qwen2.5-1.5b-instruct.yaml',events[i])
            self.assertIn('--context-mode independent',events[i])
        self.assertIn('JOB_HANDOFF_COMMITTED',log)
        self.assertIn('Y1_STORAGE_REMOTE_BUDGET_BYTES=700000000000',(base/'operator.env').read_text())
        self.assertEqual((base/'operator.env').stat().st_mode & 0o777,0o600)

    def test_failed_bootstrap_never_reaches_generation_or_collection(self):
        events, log, _, _ = self.launch('bootstrap')
        self.assertEqual(events,['bootstrap'])
        self.assertIn('Pipeline stopped',log)

    def test_failed_preflight_never_starts_collection(self):
        events, log, _, _ = self.launch('preflight')
        self.assertTrue(any('--preflight' in s for s in events))
        self.assertFalse(any('run_interruptible.py' in s for s in events))
        self.assertIn('Pipeline stopped',log)

    def test_duplicate_launch_is_rejected_before_bootstrap(self):
        events, _, _, _ = self.launch(concurrent=True)
        self.assertEqual(events.count('bootstrap'),1)

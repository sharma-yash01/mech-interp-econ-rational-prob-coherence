"""Bound a cooperative joint-job drain even when a worker cannot be interrupted."""
import json
import os
import platform
from pathlib import Path
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from econ_interp.shared.io import write_json


def main(arguments):
    directory = None
    if '--run-directory' in arguments:
        directory = Path(arguments[arguments.index('--run-directory') + 1]).resolve()
    action = arguments[0] if arguments else None
    interpreter = [sys.executable]
    if platform.system() == 'Darwin' and platform.machine() == 'arm64':
        interpreter = ['arch', '-arm64', *interpreter]
    child = subprocess.Popen([*interpreter, '-u', str(Path(__file__).with_name('run_joint_job.py')), *arguments],
                             start_new_session=True)
    def forward(number, frame):
        if child.poll() is None:
            os.killpg(child.pid, number)
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, forward)
    timed_out = False
    started = time.time()
    while child.poll() is None:
        path = directory / 'shutdown-deadline.json' if directory else None
        if action in {'run', 'resume'} and path and path.exists() and path.stat().st_mtime >= started:
            value = json.loads(path.read_text())
            if value.get('deadline') is not None and time.time() >= value['deadline']:
                os.killpg(child.pid, signal.SIGKILL)
                timed_out = True
                break
        time.sleep(.2)
    result = child.wait()
    code = 124 if timed_out else (128 - result if result < 0 else result)
    if directory and directory.exists() and action in {'run', 'resume'}:
        write_json(directory / 'supervisor-exit.json', {'exit_code': code, 'deadline_expired': timed_out,
            'recovery': 'Use the last verified checkpoint; inspect protected intents before continuation'})
    return code


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))

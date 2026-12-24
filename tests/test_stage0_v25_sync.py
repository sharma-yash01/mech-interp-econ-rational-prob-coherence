"""Standalone S3 sync through an offline AWS CLI fixture."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class StandaloneSync(unittest.TestCase):
    def run_sync(self, *, pending):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/"artifacts").mkdir()
            (root/"reports").mkdir()
            commands = root/"commands.jsonl"
            mock = root/"aws"
            mock.write_text(f"#!{Path(sys.executable).resolve()}\n" + """
import json, os, sys, time
from pathlib import Path
log = Path(os.environ['Y1_TEST_COMMANDS'])
first = not log.exists()
with log.open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if first:
    time.sleep(.15)
    print('fixture transient failure', file=sys.stderr)
    sys.exit(7)
if '--dryrun' in sys.argv and os.environ['Y1_TEST_PENDING'] == '1':
    print('(dryrun) upload: pending fixture object')
""")
            mock.chmod(0o700)
            config = root/"sync.json"
            config.write_text(json.dumps({"artifacts": str(root/"artifacts"), "reports": str(root/"reports"),
                                          "destination": "s3://fixture-bucket/fixture-run", "interval_seconds": .01,
                                          "aws": str(mock)}))
            env = {**os.environ, "Y1_TEST_COMMANDS": str(commands), "Y1_TEST_PENDING": str(int(pending))}
            command = [sys.executable, str(ROOT/"scripts/job_s3_sync.py"), "--config", str(config)]
            with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) as process:
                deadline = time.monotonic()+6
                try:
                    while (not commands.is_file() or len(commands.read_text().splitlines()) < 3) and process.poll() is None:
                        if time.monotonic() >= deadline:
                            self.fail("Fixture never retried")
                        time.sleep(.02)
                    self.assertIsNone(process.poll())
                    process.send_signal(signal.SIGTERM)
                    stdout, stderr = process.communicate(timeout=8)
                finally:
                    if process.poll() is None:
                        process.kill()
            entries = [json.loads(line) for line in commands.read_text().splitlines()]
            self.assertTrue(all(args[:2] == ["s3", "sync"] and "--no-follow-symlinks" in args
                                and "--delete" not in args for args in entries))
            self.assertTrue(all([args[i+1] for i, arg in enumerate(args) if arg == "--exclude"]
                                == ["*.partial", "*.partial-*"] for args in entries))
            self.assertEqual([args[3].rsplit("/", 1)[-1] for args in entries[-4:]],
                             ["artifacts", "reports", "artifacts", "reports"])
            self.assertTrue(all("--dryrun" not in args for args in entries[:-2]))
            self.assertTrue(all("--dryrun" in args for args in entries[-2:]))
            self.assertIn("fixture transient failure", stderr)
            self.assertEqual(process.returncode, int(pending), stdout+stderr)

    def test_retries_and_drains_then_verifies(self):
        self.run_sync(pending=False)

    def test_pending_dryrun_returns_failure(self):
        self.run_sync(pending=True)

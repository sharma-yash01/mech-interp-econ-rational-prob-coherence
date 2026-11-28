# Wiring: Wraps another Python entrypoint and translates scheduler TERM/INT signals into
# recoverable collection interruption.
"""Translate scheduler/instance TERM into recoverable Python interruption."""
import runpy
import signal
import sys

def stop(signum,frame):
    raise KeyboardInterrupt(f'Execution interrupted by signal {signum}; resume committed records')

for signum in (signal.SIGTERM,signal.SIGINT): signal.signal(signum,stop)
if hasattr(signal,'SIGUSR1'): signal.signal(signal.SIGUSR1,stop)
if len(sys.argv)<2: raise SystemExit('Pass a phase script followed by its arguments')
sys.argv=sys.argv[1:]
try: runpy.run_path(sys.argv[0],run_name='__main__')
except KeyboardInterrupt as exc:
    print(str(exc),file=sys.stderr)
    raise SystemExit(130)

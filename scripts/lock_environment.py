# Wiring: Dispatches y1.stage0 environment actions to lock/verify the installed dependencies
# used in run identities.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from y1.stage0 import main

if __name__ == "__main__":
    raise SystemExit(main("environment"))

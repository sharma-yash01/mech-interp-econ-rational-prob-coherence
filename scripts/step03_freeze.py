# Wiring: Dispatches y1.stage0 freeze review/finalization after behavioral and pair evidence;
# requires signed HUMAN-2 for finalization.
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from y1.stage0 import main

if __name__ == "__main__":
    raise SystemExit(main("freeze"))

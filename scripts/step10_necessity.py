"""Prepare train readouts or run frozen Step 10 and Stage 2a closeout."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from econ_mechanistic.shared.followup_cli import main

if __name__ == '__main__':
    raise SystemExit(main(10, __doc__))

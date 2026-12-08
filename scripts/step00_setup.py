# Wiring: Dispatches econ_interp.cli setup/model resolution to verify infrastructure and record
# unresolved HUMAN-0 requirements.
"""Run from an installed package or directly from this checkout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from econ_interp.cli import main
if __name__ == "__main__":
    raise SystemExit(main("setup"))

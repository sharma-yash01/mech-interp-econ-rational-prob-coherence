"""Resolve/save data-only settings; does not launch the combined workflow."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from econ_interp.shared.run_snapshot import main

if __name__ == "__main__":
    raise SystemExit(main())

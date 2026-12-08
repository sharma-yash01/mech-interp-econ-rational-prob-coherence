# Wiring: Dispatches econ_interp.cli build into stimuli.generate; produces accepted stimulus manifests
# consumed by collection.
"""Run from an installed package or directly from this checkout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from econ_interp.cli import main
if __name__ == "__main__":
    raise SystemExit(main("build"))

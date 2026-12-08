# Wiring: Dispatches collection/diagnostics through econ_interp.cli or saved-behavior analysis through
# econ_interp.stage0.runner when --action is supplied.
"""Run from an installed package or directly from this checkout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from econ_interp.cli import main
if __name__ == "__main__":
    if any(arg == "--action" or arg.startswith("--action=") for arg in sys.argv):
        from econ_interp.stage0.runner import main as analysis_main
        raise SystemExit(analysis_main("behavior"))
    raise SystemExit(main("collect"))

# Wiring: Dispatches collection/diagnostics through y1.cli or saved-behavior analysis through
# y1.stage0 when --action is supplied.
"""Run from an installed package or directly from this checkout."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from y1.cli import main
if __name__ == "__main__":
    if any(arg == "--action" or arg.startswith("--action=") for arg in sys.argv):
        from y1.stage0 import main as analysis_main
        raise SystemExit(analysis_main("behavior"))
    raise SystemExit(main("collect"))

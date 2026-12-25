# Wiring: Writes the label-swapped supplement consumed by collection and Stage 0 fits.
"""Build label-swapped copies of the original two-option prompts. No model access.

    python scripts/step01c_label_swap.py [--source artifacts/stimuli] [--output artifacts/stimuli-label-swap]
"""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from econ_interp.shared.io import file_hash
from econ_interp.stage0.stimuli.label_swap import build

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=ROOT/"artifacts/stimuli")
    parser.add_argument("--output", type=Path, default=ROOT/"artifacts/stimuli-label-swap")
    args = parser.parse_args()
    result = build(args.source, args.output)
    print(f"{result['prompts']} prompts, {result['problems']} problems")
    print(f"design_manifest.json sha256 {file_hash(args.output/'design_manifest.json')}")

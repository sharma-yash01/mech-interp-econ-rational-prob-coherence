# Wiring: Operator-run summary of exported bundles from exploratory_data_check.py. Not a gate.
"""Separate letter bias from option preference, using all four versions of each problem.

    python scripts/exploratory_label_swap.py BUNDLE_DIR [BUNDLE_DIR ...]

Pass the directory with the original pilot and the one with the label-swapped pilot.
Uses canonical gain problems. Gaps are logit(option a) minus logit(option b).
"""
import argparse
import gzip
import json
import re
from collections import defaultdict
from pathlib import Path


def summarize(rows, close=1.5):
    problems = defaultdict(dict)
    for r in rows:
        if r["kind"] != "choice" or r["family"] != "gain" or (r["template"], r["frame"]) != ("canonical", "canonical"):
            continue
        a = r["label_roles"].index("a")
        version = (r["listing_order"][0] == "a", r["labels"][a] == min(r["labels"]))
        if version in problems[r["problem_id"]]:
            raise ValueError("Duplicate problem version")
        problems[r["problem_id"]][version] = r["label_logits"][a]-r["label_logits"][1-a]
    full = [g for g in problems.values() if len(g) == 4]
    if not full or len(full) != len(problems):
        return {"problems": len(problems), "complete": len(full)}
    n = len(full)
    average = [sum(g.values())/4 for g in full]
    first = [(g[True, True]+g[True, False])/2 for g in full]
    return {"problems": n, "complete": n,
            "letter_effect": sum(g[o, True]-g[o, False] for g in full for o in (True, False))/(4*n),
            "order_effect": sum(g[True, s]-g[False, s] for g in full for s in (True, False))/(4*n),
            "a_chosen": sum(x > 0 for x in average)/n,
            "letter_flips": sum((g[True, True] > 0) != (g[True, False] > 0) for g in full)/n,
            "close_a_first": sum(abs(x) <= close for x in first),
            "close_all_four": sum(abs(x) <= close for x in average)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundles", nargs="+", type=Path)
    args = parser.parse_args(argv)
    models = defaultdict(list)
    for directory in args.bundles:
        for path in sorted(directory.glob("exploratory-*.jsonl.gz")):
            match = re.fullmatch(r"exploratory-(pilot|scaling|label-swap)-(.+)\.jsonl\.gz", path.name)
            if match:
                with gzip.open(path, "rt") as stream:
                    models[match[2]].extend(json.loads(line) for line in stream)
    keys = ("letter_effect", "order_effect", "a_chosen", "letter_flips", "close_a_first", "close_all_four")
    print(f"{'exploratory':28} {'n':>5} "+" ".join(f"{k:>14}" for k in keys))
    if not models:
        parser.error("No pilot or label-swap exports found")
    complete = True
    for model, rows in sorted(models.items()):
        s = summarize(rows)
        cells = " ".join(f"{s[k]:14.3f}" if isinstance(s[k], float) else f"{s[k]:14d}" for k in keys) if "a_chosen" in s \
            else f"  incomplete: {s['complete']} of {s['problems']} problems have all four versions"
        print(f"{model:28} {s['problems']:5d} {cells}")
        complete = complete and "a_chosen" in s
    return 0 if complete else 1


if __name__ == "__main__":
    raise SystemExit(main())

# Wiring: Operator-run, read-only check of saved Stage 0 collections through behavior.data.join;
# writes an exploratory bundle outside the checkout. Not a gate and not consumed by any stage.
"""Report which collections finished, verify them, and export a bundle to analyze elsewhere.

    python scripts/exploratory_data_check.py [--sets pilot scaling profile label-swap train-validation tv-label-swap] [--output DIR]

Exit code 0: every requested collection is complete and verified. 1: at least one is not.
"""
import argparse
import gzip
import json
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

CORE = ["qwen2.5-1.5b-instruct", "qwen2.5-3b-instruct", "qwen2.5-7b-instruct",
        "qwen2.5-14b-instruct", "gemma-2-9b-it", "llama-3.1-8b-instruct"]
SCALING = ["exploratory-qwen2.5-32b-instruct", "exploratory-qwen2.5-72b-instruct",
           "exploratory-gemma-2-27b-it", "exploratory-llama-3.1-70b-instruct",
           "exploratory-qwen3-8b", "exploratory-qwen3-14b", "exploratory-qwen3-32b",
           "exploratory-olmo-3-7b-instruct"]
CAUSAL_EXPANSION = ["exploratory-qwen3-8b", "exploratory-olmo-3-7b-instruct", "exploratory-qwen2.5-32b-instruct",
                    "exploratory-gemma-2-27b-it"]
# Behavior-only Qwen models with train/validation collected later (v2.6-exec 3.7e). Exploratory only.
TV_BEHAVIOR_ONLY = ["exploratory-qwen2.5-72b-instruct", "exploratory-qwen3-32b", "exploratory-qwen3-14b"]
SETS = {"pilot": (CORE, "artifacts/full-sweep-grid-v2-parallel-*/{}/pilot-inference/independent"),
        "scaling": (SCALING, "artifacts/exploratory-expansion/{}/pilot-independent"),
        "profile": (CORE, "artifacts/job1-profile/{}/independent"),
        "label-swap": (CORE+SCALING, "artifacts/label-swap/{}/pilot-independent"),
        # Development halves (train and validation problems only; the test split is never scored here).
        "train-validation": (CORE+CAUSAL_EXPANSION+TV_BEHAVIOR_ONLY, "artifacts/job1-train-validation/{}/independent"),
        "tv-label-swap": (CORE+CAUSAL_EXPANSION+TV_BEHAVIOR_ONLY, "artifacts/label-swap/{}/train-validation-independent")}
SPLIT_SETS = {"train-validation", "tv-label-swap"}
SPLITS = "artifacts/full-sweep-grid-v2/{}/pairs/splits.json"
STIMULI = {"label-swap": "artifacts/stimuli-label-swap", "tv-label-swap": "artifacts/stimuli-label-swap"}


def locate(root, name, model):
    """Newest completed directory, else newest partial one, else None."""
    found = sorted(Path(root).glob(SETS[name][1].format(model)), key=lambda p: p.stat().st_mtime)
    done = [p for p in found if (p/"complete.json").exists()]
    return (done or found or [None])[-1]


def masses(row):
    q = row["readout"]
    return [s["valid_label_mass"] for s in q["steps"]] if "steps" in q else [q["valid_label_mass"]]


def compact(row):
    """Per-prompt export without prompt text; enough for local analysis."""
    q, kind = row["readout"], row["formal"]["kind"]
    out = {k: row.get(k) for k in ("id", "source_prompt_id", "problem_id", "matched_set_id", "split", "analysis",
                                   "family", "template", "frame", "order", "listing_order", "labels", "label_roles")}
    out.update(kind=kind, valid_label_mass=masses(row))
    if kind == "choice":
        out.update(options=row["formal"]["options"], probabilities=q["conditional_probabilities"],
                   label_logits=q["label_logits"])
    else:
        out.update(option_ids=q.get("option_ids", q.get("candidates")), probabilities=q["probabilities"])
    return out


def binary_summary(rows):
    p_first, p_a, gaps, higher_ev, groups = [], [], [], [], defaultdict(dict)
    for r in rows:
        if r["kind"] != "choice" or sorted(r["label_roles"]) != ["a", "b"]:
            continue
        a, b = r["label_roles"].index("a"), r["label_roles"].index("b")
        p, gap = r["probabilities"][a], r["label_logits"][a]-r["label_logits"][b]
        ev = [sum(Fraction(x)*Fraction(y) for x, y in o["outcomes"]) for o in r["options"]]
        first = r["listing_order"][0]
        p_a.append(p); gaps.append(gap); p_first.append(p if first == "a" else 1-p)
        if ev[a] != ev[b] and gap != 0:
            higher_ev.append((gap > 0) == (ev[a] > ev[b]))
        groups[r["problem_id"], r["family"], r["template"], r["frame"]][first] = gap
    if not p_a:
        return None
    p_a, pairs = np.array(p_a), [g for g in groups.values() if len(g) == 2]
    mean = lambda x: round(float(np.mean(x)), 4) if len(x) else None
    return {"choices": len(p_a), "problems": len({k[0] for k in groups}), "order_pairs": len(pairs),
            "p_first_listed": mean(p_first),
            "order_flip_rate": mean([(g["a"] > 0) != (g["b"] > 0) for g in pairs]),
            "higher_ev_rate": mean(higher_ev),
            "saturated_share": mean((p_a < .01) | (p_a > .99)),
            "near_indifferent_share": mean([abs(g["a"]+g["b"])/2 <= 1.5 for g in pairs]),
            "logit_gap_sd": round(float(np.std(gaps)), 4)}


def check(task):
    root, name, model, destination = task
    result = {"set": name, "model": model, "status": "NOT_STARTED"}
    directory = locate(root, name, model)
    if directory is None:
        return result
    result["path"] = str(directory.relative_to(root))
    if not (directory/"complete.json").exists():
        progress = directory/"progress.json"
        state = json.loads(progress.read_text()) if progress.exists() else {}
        return {**result, "status": "FAILED" if state.get("status") == "FAILED" else "INCOMPLETE",
                **{k: state.get(k) for k in ("completed", "requested", "error")}}
    from econ_interp.stage0.behavior.data import join
    try:
        completion = json.loads((directory/"complete.json").read_text())
        if completion["model"]["name"] != model:
            raise ValueError("Completed model does not match its directory")
        manifest = None
        if name in SPLIT_SETS:
            # The authoritative split decides train versus validation; join refuses these rows without it.
            from econ_interp.shared.io import digest
            manifest = json.loads((root/SPLITS.format(model)).read_text())
            if digest(manifest["assignments"]) != manifest["sha256"]:
                raise ValueError("Corrupt split manifest")
        rows = [compact(r) for r in join(root/STIMULI.get(name, "artifacts/stimuli"), directory, manifest)]
        by_group = defaultdict(list)
        for r in rows:
            by_group[r["family"], r["template"]].extend(r["valid_label_mass"])
        result.update(run_id=completion["identity"], prompts=len(rows), model_revision=completion["model"]["revision"],
                      label_mass={"/".join(k): {"mean": round(float(np.mean(v)), 4), "min": round(float(min(v)), 4)}
                                  for k, v in sorted(by_group.items())},
                      binary=binary_summary(rows) if name != "profile" else None)
        with gzip.open(destination/f"exploratory-{name}-{model.removeprefix('exploratory-')}.jsonl.gz", "wt") as stream:
            for row in rows:
                stream.write(json.dumps(row)+"\n")
        result["status"] = "COMPLETE_VERIFIED"
    except Exception as exc:  # Report one bad collection without hiding the others.
        result.update(status="VERIFICATION_FAILED", error=f"{type(exc).__name__}: {exc}")
    return result


def table(results, logs):
    lines = [f"{'set':16} {'model':36} {'status':20} {'prompts':>13} {'first':>6} {'flip':>6} {'EV':>6} {'satur':>6} {'indiff':>6}"]
    for r in results:
        b = r.get("binary") or {}
        count = str(r["prompts"]) if "prompts" in r else f"{r['completed']}/{r['requested']}" if r.get("requested") else "-"
        cells = " ".join(f"{b[k]:6.3f}" if b.get(k) is not None else f"{'-':>6}" for k in
                         ("p_first_listed", "order_flip_rate", "higher_ev_rate", "saturated_share", "near_indifferent_share"))
        lines.append(f"{r['set']:16} {r['model']:36} {r['status']:20} {count:>13} {cells}")
        if r.get("error"):
            lines.append(f"         error: {r['error']}")
    lines += ["", "job logs (exit code; 'no exit file' means running or killed):"]
    lines += [f"  {name}: {code}" for name, code in logs.items()] or ["  none found"]
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--sets", nargs="+", choices=list(SETS), default=["pilot", "scaling", "profile", "label-swap"])
    parser.add_argument("--models", nargs="+", help="Only check these model IDs within the requested sets")
    parser.add_argument("--output", type=Path, help="Default: exploratory-data-check beside the checkout")
    parser.add_argument("--logs", type=Path, help="Default: job1-logs beside the checkout")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.output or root.parent/"exploratory-data-check").resolve()
    if output.is_relative_to(root):
        parser.error("Write the bundle outside the checkout")
    tasks = [(root, name, model, output) for name in args.sets for model in SETS[name][0]
             if args.models is None or model in args.models]
    if not tasks or (args.models and set(args.models) - {task[2] for task in tasks}):
        parser.error("Every requested model must belong to a requested set")
    output.mkdir(parents=True, exist_ok=True)
    for old in output.glob("exploratory-*.jsonl.gz"):
        old.unlink()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(check, tasks))
    log_dir = args.logs or root.parent/"job1-logs"
    logs = {p.name[:-4]: (Path(str(p)[:-4]+".exit").read_text().strip() if Path(str(p)[:-4]+".exit").exists()
                          else "no exit file") for p in sorted(log_dir.glob("*.pid"))}
    (output/"exploratory-summary.json").write_text(
        json.dumps({"analysis": "exploratory", "collections": results, "job_logs": logs}, indent=2)+"\n")
    text = table(results, logs)
    (output/"exploratory-summary.txt").write_text(text)
    bundle = output.with_name(output.name+".tar.gz")
    with tarfile.open(bundle, "w:gz") as archive:
        for path in sorted(output.glob("exploratory-*")):
            archive.add(path, arcname=f"{output.name}/{path.name}")
    print(text+f"\nBundle: {bundle}")
    return 0 if all(r["status"] == "COMPLETE_VERIFIED" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

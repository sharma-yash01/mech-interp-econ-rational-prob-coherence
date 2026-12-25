# Wiring: Aggregates verified Stage 0 exports for the 14-model roster. No test inputs.
"""Export one exploratory JSON table and a size-comparison figure from Stage 0 evidence."""
import argparse
import gzip
import json
from pathlib import Path

from exploratory_label_swap import summarize


SIZES = {
    "qwen2.5-1.5b-instruct": 1.5, "qwen2.5-3b-instruct": 3, "qwen2.5-7b-instruct": 7,
    "qwen2.5-14b-instruct": 14, "qwen2.5-32b-instruct": 32, "qwen2.5-72b-instruct": 72,
    "gemma-2-9b-it": 9, "gemma-2-27b-it": 27, "llama-3.1-8b-instruct": 8,
    "llama-3.1-70b-instruct": 70, "qwen3-8b": 8, "qwen3-14b": 14, "qwen3-32b": 32,
    "olmo-3-7b-instruct": 7,
}


def summary(bundles, reports):
    models = {model: {"model": model, "billions": size, "analysis": "exploratory"}
              for model, size in SIZES.items()}
    rows = {model: [] for model in models}
    collected = set()
    for directory in bundles:
        report = json.loads((directory/"exploratory-summary.json").read_text())
        for entry in report["collections"]:
            name = entry["model"].removeprefix("exploratory-")
            phase = entry["set"]
            if name not in models or entry["status"] != "COMPLETE_VERIFIED" or phase not in {"pilot", "scaling", "label-swap"}:
                continue
            if (name, phase) in collected:
                raise ValueError("Duplicate verified export for " + name + "/" + phase)
            collected.add((name, phase))
            with gzip.open(directory/f"exploratory-{phase}-{name}.jsonl.gz", "rt") as stream:
                batch = [json.loads(line) for line in stream]
            if any(row["split"] != "pilot" for row in batch):
                raise ValueError("Exploratory pilot summaries accept pilot rows only")
            rows[name].extend(batch)
            if phase != "label-swap":
                models[name]["pilot_label_mass"] = entry["label_mass"]
                values = [r["mean"] for r in entry["label_mass"].values()]
                models[name]["minimum_group_mean_mass"] = min(values) if values else None
                models[name]["binary"] = entry.get("binary")
    for name, result in models.items():
        if rows[name]:
            result["label_counterbalancing"] = summarize(rows[name])
        for gate, key in (("C2.family", "fit"), ("C2.coherence", "coherence")):
            hits = [reports/"gates"/f"{prefix}{name}.{gate}.json" for prefix in ("", "exploratory-")]
            existing = [path for path in hits if path.is_file()]
            if len(existing) > 1:
                raise ValueError("Multiple available gate reports for " + name + "/" + gate)
            if existing:
                report = json.loads(existing[0].read_text())
                if report["step"] != 2 or report["model"].removeprefix("exploratory-") != name:
                    raise ValueError("Unexpected Stage 0 report provenance")
                result[key] = {field: report[field] for field in ("statistic", "ci95", "decision", "branch_taken")}
    return list(models.values())


def plot(results, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    panels = [
        ("Minimum pilot group mean label mass", lambda r: r.get("minimum_group_mean_mass")),
        ("Listing order effect (logits)", lambda r: r.get("label_counterbalancing", {}).get("order_effect")),
        ("Letter effect (logits)", lambda r: r.get("label_counterbalancing", {}).get("letter_effect")),
        ("Independent arm N CCEI", lambda r: r.get("coherence", {}).get("statistic")),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    families = ("qwen2.5", "qwen3", "gemma", "llama", "olmo")
    for axis, (title, metric) in zip(axes.flat, panels):
        for family in families:
            points = [(r["billions"], metric(r)) for r in results if r["model"].startswith(family) and metric(r) is not None]
            if points:
                x, y = zip(*points)
                axis.scatter(x, y, label=family)
        axis.set(xscale="log", xlabel="Parameters (billions)", ylabel=title)
        if axis.has_data():
            axis.legend()
    figure.suptitle("Exploratory Y1 Stage 0 comparison")
    figure.savefig(output)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = summary(args.bundles, args.reports)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"exploratory-cross-model-summary.json").write_text(
        json.dumps({"analysis": "exploratory", "models": results}, indent=2)+"\n")
    plot(results, args.output/"exploratory-cross-model-summary.png")


if __name__ == "__main__":
    main()

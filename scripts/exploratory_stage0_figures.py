# Wiring: Operator-run figures from exploratory_data_check.py exports and finished Job 1 reports.
# Not a gate and not consumed by any stage. Never reads test problems.
"""Write the exploratory Stage 0 figures, each with a CSV of the plotted numbers.

    python scripts/exploratory_stage0_figures.py BUNDLE [BUNDLE ...] --output DIR
        [--gate-reports DIR ...] [--job1-root DIR] [--history MODEL=FILE ...]

BUNDLE is an export directory from exploratory_data_check.py. --job1-root is a checkout or archive
holding artifacts/, reports/ and prereg/ from the later Job 1 steps. --history takes joint_analysis.py
outputs. Each figure is written as PNG and vector PDF. A figure without its inputs is skipped and
listed as PENDING in exploratory-figure-provenance.json.
"""
import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"scripts"))

from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import file_hash
from econ_interp.shared.lotteries import Lottery, fosd
from exploratory_cross_model_summary import SIZES

LABELS = {"qwen2.5": "Qwen2.5", "qwen3": "Qwen3", "gemma-2": "Gemma 2", "llama-3.1": "Llama 3.1", "olmo-3": "OLMo 3"}
FAMILY_COLOR = {"qwen2.5": "#257de0", "gemma-2": "#f47230", "llama-3.1": "#00b894", "qwen3": "#6a4ce2", "olmo-3": "#ee7fac"}
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#c9c9c9"
INK, MUTED = "#191919", "#666666"
TEMPLATES, FRAMES = ("canonical", "neutral_choice", "single_play"), ("canonical", "units", "fraction", "labels")
CANONICAL = {"template": "canonical", "frame": "canonical"}
EV_EDGES = (0, 5, 10, 20)
EV_BINS = ("< -20", "-20 to -10", "-10 to -5", "-5 to 0", "0", "0 to 5", "5 to 10", "10 to 20", "> 20")
PAIR_COLORS = {"first in both": BLUE, "second in both": ORANGE, "A in both": AQUA, "B in both": YELLOW, "tie in either": GRAY}
COLUMNS = ["figure", "panel", "model", "model_revision", "slice", "group", "metric", "numerator", "denominator",
           "estimate", "ci_low", "ci_high", "problems", "note"]
PILOT_SETS = {"pilot", "scaling"}
GAP_COLORS = (GRAY, "#e3effc", "#b5d5f8", "#7db4f0", "#4b97e6")
MENU_KINDS = {"afriat": "Budget menus (CCEI)", "seu": "Three-state budgets, first step", "belief": "Probability reports"}


def family_of(model):
    return next(f for f in LABELS if model.startswith(f))


def title(model):
    size = SIZES[model]
    return f"{LABELS[family_of(model)]} {size:g}B"


# ---------- loading ----------

@lru_cache(maxsize=None)
def economics(options):
    a, b = (Lottery.from_dict({"outcomes": o}) for o in options)
    return float(a.ev-b.ev), 1 if fosd(a, b) else -1 if fosd(b, a) else 0


def choice_columns(rows):
    """One array per field for two-option prompts. Gaps are logit(option A) minus logit(option B)."""
    out = defaultdict(list)
    for r in rows:
        if r["kind"] != "choice" or sorted(r["label_roles"]) != ["a", "b"]:
            continue
        a = r["label_roles"].index("a")
        options = [r["options"][a], r["options"][1-a]]
        ev, dominant = economics(tuple(tuple(map(tuple, o["outcomes"])) for o in options))
        a_first = r["listing_order"][0] == "a"
        out["problem"].append(r["problem_id"])
        out["id"].append(r["id"])
        out["item"].append(f"{r['problem_id']}/{json.dumps(options)}")
        for name in ("family", "template", "frame"):
            out[name].append(r[name])
        out["a_first"].append(a_first)
        out["a_letter"].append(r["labels"][a] == min(r["labels"]))
        out["gap"].append(r["label_logits"][a]-r["label_logits"][1-a])
        out["p_first"].append(r["probabilities"][a if a_first else 1-a])
        out["ev"].append(ev)
        out["dominant"].append(dominant)
    return {k: np.asarray(v) for k, v in out.items()}


def mass_columns(rows):
    """Valid-label mass at each answer step. Later steps of two-step menus are kept apart."""
    out = defaultdict(list)
    for r in rows:
        for step, mass in enumerate(r["valid_label_mass"]):
            out["problem"].append(r["problem_id"])
            out["mass"].append(mass)
            out["panel"].append("binary" if r["kind"] == "choice" and len(r["labels"]) == 2 else "menu")
            out["group"].append("/".join([r["family"], r["kind"], r["template"], "later step" if step else "first step"]))
    return {k: np.asarray(v) for k, v in out.items()}


def menu_columns(rows):
    """Modal answer of each allocation, belief or amount menu, on the option grid.

    Two-step menus use the amount chosen first. Letters follow the listed order, so option i of n sits
    at letter i when listed forward and at n-1-i when reversed. The export keeps rows in design order,
    so the k-th forward and k-th reversed row of one source prompt are the same menu.
    """
    out, seen = defaultdict(list), Counter()
    for r in rows:
        if r["kind"] == "choice":
            continue
        options, p = r["option_ids"], np.asarray(r["probabilities"], float)
        if len(options) != len(p) or len(set(options)) != len(options) or abs(p.sum()-1) > 1e-4:
            raise ValueError("A menu readout does not cover its declared grid")
        if r["kind"] == "seu":
            first = [o.split(", ")[0] for o in options]
            options = list(dict.fromkeys(first))
            p = np.bincount([options.index(o) for o in first], p)
        reverse, source = r["order"] == "reverse", (r["source_prompt_id"], r["order"])
        out["problem"].append(r["problem_id"])
        out["kind"].append(r["kind"])
        out["reverse"].append(reverse)
        out["menu"].append(f"{r['source_prompt_id']}/{seen[source]}")
        seen[source] += 1
        out["option"].append(int(p.argmax()))
        out["letter"].append(len(p)-1-int(p.argmax()) if reverse else int(p.argmax()))
        out["offered"].append(len(p))
        out["tied"].append(int((p == p.max()).sum() > 1))
        out["top"].append(p.max())
        out["entropy"].append(float(-(p[p > 0]*np.log(p[p > 0])).sum()/np.log(len(p))))
        out["mass"].append(r["valid_label_mass"][0])
    return {k: np.asarray(v) for k, v in out.items()}


def menu_pairs(columns):
    """The same menu listed forward and reversed. Only the middle option keeps both its value and its letter."""
    sides = [{m: i for i, m in enumerate(columns["menu"]) if columns["reverse"][i] == side} for side in (False, True)]
    shared = [m for m in sides[0] if m in sides[1]]
    forward, reverse = (np.asarray([side[m] for m in shared], int) for side in sides)
    option = columns["option"][forward] == columns["option"][reverse]
    letter = columns["letter"][forward] == columns["letter"][reverse]
    return {"problem": columns["problem"][forward], "unmatched": len(sides[0])+len(sides[1])-2*len(shared),
            "same amount": option & ~letter, "same letter": letter & ~option, "middle option twice": option & letter,
            "neither": ~option & ~letter, "amount moved": np.abs(columns["option"][forward]-columns["option"][reverse]),
            "letter moved": np.abs(columns["letter"][forward]-columns["letter"][reverse])}


def load_bundles(directories):
    """Verified collections only, keyed by (set, model). Any test or unassigned row is an error."""
    data, provenance = {}, []
    for directory in directories:
        summary = json.loads((directory/"exploratory-summary.json").read_text())
        for entry in summary["collections"]:
            key = entry["set"], entry["model"].removeprefix("exploratory-")
            record = {"bundle": str(directory), "set": key[0], "model": key[1], "status": entry["status"]}
            provenance.append(record)
            if entry["status"] != "COMPLETE_VERIFIED":
                continue
            if key in data:
                raise ValueError(f"Two bundles hold {key[1]}/{key[0]}")
            path = directory/f"exploratory-{key[0]}-{key[1]}.jsonl.gz"
            with gzip.open(path, "rt") as stream:
                rows = [json.loads(line) for line in stream]
            expected = "profile" if key[0] == "profile" else "pilot"
            if {r["split"] for r in rows} != {expected}:
                raise ValueError(f"{path.name} holds rows outside the {expected} split")
            if len(rows) != entry["prompts"] or len({r["id"] for r in rows}) != len(rows):
                raise ValueError(f"{path.name} does not match its recorded prompt count")
            data[key] = {"choice": choice_columns(rows), "mass": mass_columns(rows), "menu": menu_columns(rows), "revision": entry["model_revision"]}
            record.update(run_id=entry["run_id"], model_revision=entry["model_revision"], prompts=len(rows),
                          problems=len({r["problem_id"] for r in rows}), file=path.name, sha256=file_hash(path))
    return data, provenance


def models_in(data, sets):
    return sorted({m for s, m in data if s in sets}, key=lambda m: (list(LABELS).index(family_of(m)), SIZES[m]))


def pilots(data):
    return {m: next(data[s, m] for s in sorted(PILOT_SETS) if (s, m) in data) for m in models_in(data, PILOT_SETS)}


def subset(columns, **conditions):
    keep = np.ones(len(columns["problem"]), bool)
    for name, wanted in conditions.items():
        keep &= columns[name] == wanted
    return {k: v[keep] for k, v in columns.items()}


# ---------- estimates ----------

class Bootstrap:
    """Resample problems with all their presentations. The same draws serve every model, so contrasts are paired."""

    def __init__(self, repetitions, seed, level=.95):
        self.repetitions, self.seed, self.tail, self.cache = repetitions, seed, (1-level)/2, {}

    def weights(self, count):
        if count not in self.cache:
            rng = np.random.default_rng([self.seed, count])
            self.cache[count] = rng.multinomial(count, np.full(count, 1/count), size=self.repetitions).astype(float)
        return self.cache[count]

    def ratio(self, problems, numerator, denominator=None):
        """Sum(numerator)/sum(denominator). Pass excluded rows with denominator 0 to keep the draws paired."""
        numerator = np.asarray(numerator, float)
        denominator = np.ones(len(numerator)) if denominator is None else np.asarray(denominator, float)
        names, index = np.unique(problems, return_inverse=True)
        top, bottom = (np.bincount(index, v, len(names)) for v in (numerator*(denominator > 0), denominator))
        result = {"numerator": top.sum(), "denominator": bottom.sum(), "problems": int((bottom > 0).sum()),
                  "estimate": None, "ci_low": None, "ci_high": None, "draws": None}
        if result["denominator"] == 0:
            return result
        result["estimate"] = top.sum()/bottom.sum()
        if result["problems"] > 1:
            weights = self.weights(len(names))
            with np.errstate(invalid="ignore", divide="ignore"):
                draws = (weights@top)/(weights@bottom)
            result["draws"] = draws
            result["ci_low"], result["ci_high"] = np.nanquantile(draws, [self.tail, 1-self.tail])
        return result

    def difference(self, a, b):
        draws = a["draws"]-b["draws"]
        low, high = np.nanquantile(draws, [self.tail, 1-self.tail])
        return {"numerator": None, "denominator": None, "problems": min(a["problems"], b["problems"]),
                "estimate": a["estimate"]-b["estimate"], "ci_low": low, "ci_high": high}


class Table:
    def __init__(self, stem):
        self.stem, self.rows = stem, []

    def add(self, values, **labels):
        self.rows.append({"figure": self.stem, **labels, **{k: v for k, v in values.items() if k != "draws"}})
        return values

    def write(self, output):
        with (output/(self.stem+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS, restval="", lineterminator="\n")
            writer.writeheader()
            for row in self.rows:
                writer.writerow({k: "" if v is None else repr(float(v)) if isinstance(v, (float, np.floating)) else v
                                 for k, v in row.items()})


def order_pairs(columns):
    """Match the two listing orders of one item under one wording, frame and label assignment."""
    groups = defaultdict(dict)
    fields = zip(*(columns[k] for k in ("problem", "item", "family", "template", "frame", "a_letter")))
    for key, first, gap in zip(fields, columns["a_first"], columns["gap"]):
        if first in groups[key]:
            raise ValueError("Duplicate presentation in an order pair")
        groups[key][bool(first)] = gap
    full = {k: g for k, g in groups.items() if len(g) == 2}
    return {"problem": np.asarray([k[0] for k in full]), "a_first": np.asarray([g[True] for g in full.values()], float),
            "b_first": np.asarray([g[False] for g in full.values()], float), "unmatched": len(groups)-len(full)}


def pair_categories(pairs):
    x, y = pairs["a_first"], pairs["b_first"]
    return {"first in both": (x > 0) & (y < 0), "second in both": (x < 0) & (y > 0),
            "A in both": (x > 0) & (y > 0), "B in both": (x < 0) & (y < 0), "tie in either": (x == 0) | (y == 0)}


def order_flips(boot, columns):
    pairs = order_pairs(columns)
    decisive = (pairs["a_first"] != 0) & (pairs["b_first"] != 0)
    flips = decisive & ((pairs["a_first"] > 0) != (pairs["b_first"] > 0))
    return boot.ratio(pairs["problem"], flips, decisive)


def chose_first(columns):
    return (columns["gap"] != 0) & ((columns["gap"] > 0) == columns["a_first"])


def higher_ev(columns):
    """Chose the higher-EV option, among decisive choices on unequal-EV prompts."""
    usable = (columns["ev"] != 0) & (columns["gap"] != 0)
    return usable & ((columns["gap"] > 0) == (columns["ev"] > 0)), usable


PRESENTATION_METRICS = {
    "first-listed choice share": lambda boot, c: boot.ratio(c["problem"], chose_first(c)),
    "order flip rate": order_flips,
    "higher-EV choice share": lambda boot, c: boot.ratio(c["problem"], *higher_ev(c)),
}


# ---------- drawing ----------

def style():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titlelocation": "left", "axes.edgecolor": "#c9c9c9",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
                         "grid.linewidth": .6, "axes.axisbelow": True, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": INK, "legend.frameon": False, "savefig.dpi": 150, "pdf.fonttype": 42})
    return plt


def finish(plt, figure, heading, output, stem):
    """PNG to read and vector PDF for the paper. No creation date, so an unchanged figure is an unchanged file."""
    figure.suptitle("Exploratory: "+heading, x=.01, ha="left", fontsize=13)
    figure.savefig(output/(stem+".png"))
    figure.savefig(output/(stem+".pdf"), metadata={"CreationDate": None})
    plt.close(figure)


def model_axis(axis, models, counts=None):
    axis.set_yticks(range(len(models)), [title(m)+(f"  n={counts[m]}" if counts else "") for m in models])
    axis.set_ylim(len(models)-.4, -.6)
    axis.grid(False, axis="y")


def stacked(axis, models, shares):
    """Horizontal 100% bars; segments of at least 8% carry their value."""
    for y, model in enumerate(models):
        left = 0
        for name, (value, color) in shares[model].items():
            axis.barh(y, value, left=left, height=.68, color=color, edgecolor="white", linewidth=1.5, label=name if y == 0 else None)
            if value >= .08:
                axis.text(left+value/2, y, f"{value:.0%}", ha="center", va="center", fontsize=7.5)
            left += value
    axis.set_xlim(0, 1)
    axis.xaxis.set_major_formatter("{x:.0%}")
    axis.grid(False)


def dots(axis, positions, values, color, label=None, marker="o"):
    kept = [(y, v) for y, v in zip(positions, values) if v["estimate"] is not None]
    for y, v in kept:
        if v["ci_low"] is not None:
            axis.plot([v["ci_low"], v["ci_high"]], [y, y], color=color, linewidth=1.6, solid_capstyle="round")
    axis.plot([v["estimate"] for _, v in kept], [y for y, _ in kept], marker, color=color, markersize=6.5,
              markeredgecolor="white", label=label)


# ---------- figures from the exports ----------

def label_mass(plt, boot, data, output, gates, reports):
    stem, floor = "exploratory-label-mass", gates["behavior"]["valid_label_mass_min"]
    table, models = Table(stem), models_in(data, PILOT_SETS | {"profile"})
    figure, axes = plt.subplots(1, 2, figsize=(13, 1.6+.5*len(models)), layout="constrained")
    for axis, panel in zip(axes, ("binary", "menu")):
        lines = []
        for model in models:
            parts = [data[s, m]["mass"] for s, m in sorted(data) if m == model and s in PILOT_SETS | {"profile"}]
            columns = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            columns = subset(columns, panel=panel)
            common = {"panel": panel, "model": model, "model_revision": next(v["revision"] for (s, m), v in data.items() if m == model)}
            means = {}
            for group in [*sorted(set(columns["group"])), "all"]:
                part = columns if group == "all" else subset(columns, group=group)
                values = part["mass"]
                means[group] = table.add(boot.ratio(part["problem"], values), **common, group=group, metric="mean label mass")["estimate"]
                table.add(boot.ratio(part["problem"], values >= floor), **common, group=group, metric=f"share of answers at or above {floor}")
                for q in (0, .05, .5, .95):
                    table.add({"estimate": float(np.quantile(values, q)), "denominator": len(values)}, **common, group=group, metric=f"quantile {q:g}")
            lines.append((np.quantile(columns["mass"], [.05, .95]), means.pop("all"), min(means.values()), len(columns["mass"])))
        for y, ((low, high), mean, worst, _) in enumerate(lines):
            axis.plot([low, high], [y, y], color=BLUE, linewidth=2, alpha=.45, solid_capstyle="round", label="5th to 95th percentile" if y == 0 else None)
            axis.plot(mean, y, "o", color=BLUE, markersize=7, markeredgecolor="white", label="mean" if y == 0 else None)
            axis.plot(worst, y, "D", color=ORANGE, markersize=5.5, markeredgecolor="white", label="lowest family and wording mean" if y == 0 else None)
        axis.axvline(floor, color=MUTED, linewidth=1)
        axis.text(floor, -.62, f"gate floor {floor} ", ha="right", va="bottom", fontsize=8, color=MUTED)
        model_axis(axis, models, {m: f"{line[3]:,}" for m, line in zip(models, lines)})
        axis.set(title={"binary": "Two-option prompts", "menu": "Menus (more than two answers)"}[panel]+"\n", xlabel="Valid-label mass")
    for y, model in enumerate(models):
        report = reports.get((model, "C2.valid_mass"))
        text = f"{report['decision']} {report['statistic']:.3f}" if report else "no report"
        table.add({"estimate": report["statistic"] if report else None}, panel="recorded gate", model=model,
                  metric="C2.valid_mass", note=f"{report['decision']} {report['file']}" if report else "report not supplied")
        axes[1].text(1.02, y, text, transform=axes[1].get_yaxis_transform(), va="center", fontsize=8)
    axes[1].text(1.02, -.62, "Recorded gate", transform=axes[1].get_yaxis_transform(), va="bottom", fontsize=8, color=MUTED)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=3)
    finish(plt, figure, "probability on the permitted answer labels", output, stem)
    return table


SLICES = [("gain, canonical", {"family": "gain", **CANONICAL}), ("mixed/loss, canonical", {"family": "mixed_loss", **CANONICAL}),
          ("gain, all wordings and frames", {"family": "gain"}), ("mixed/loss, all wordings and frames", {"family": "mixed_loss"})]


def choice_proportions(plt, boot, data, output):
    stem, runs = "exploratory-choice-proportions", pilots(data)
    table, models = Table(stem), list(runs)
    figure, axes = plt.subplots(3, 3, figsize=(15, 3+1.05*len(models)), layout="constrained", sharey=True)
    for index, (name, conditions) in enumerate(SLICES):
        shares, letters, first, count = {}, {}, [], 0
        for model in models:
            c = subset(runs[model]["choice"], **conditions)
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": name}
            tie, picked, count = c["gap"] == 0, chose_first(c), len(c["gap"])
            add = lambda panel, group, hit: table.add(boot.ratio(c["problem"], hit), panel=panel, group=group, metric="choice share", **common)["estimate"]
            shares[model] = {"first": (add("position", "first", picked), BLUE), "second": (add("position", "second", ~picked & ~tie), ORANGE),
                             "tie": (add("position", "tie", tie), GRAY)}
            letters[model] = {"A (or 1)": (add("letter", "A", c["gap"] > 0), AQUA), "B (or 2)": (add("letter", "B", c["gap"] < 0), YELLOW),
                              "tie": (add("letter", "tie", tie), GRAY)}
            first.append(table.add(boot.ratio(c["problem"], c["p_first"]), panel="probability", metric="mean probability of the first-listed option", **common))
        if index == 3:
            continue  # In the CSV; the figure keeps the two canonical slices and pooled gains.
        for axis, values, heading in zip(axes[index], (shares, letters), ("choice by position", "choice by letter")):
            stacked(axis, models, values)
            axis.set_title(f"{name}: {heading}")
            model_axis(axis, models)
        dots(axes[index, 2], range(len(models)), first, BLUE)
        axes[index, 2].axvline(.5, color=MUTED, linewidth=1)
        axes[index, 2].set(xlim=(0, 1), title=f"{name}: mean probability of first option\nn={count:,} choices, {first[0]['problems']} problems per model")
    for column in (0, 1):
        axes[0, column].legend(loc="lower left", bbox_to_anchor=(0, 1.09), ncols=3, fontsize=8)
    figure.supxlabel("Original label mapping: option A always carries the letter A, so letter and option cannot be separated here. Bars are 95% intervals from resampling problems.", fontsize=8, color=MUTED)
    finish(plt, figure, "first and second, A and B", output, stem)
    return table


def order_pair_figure(plt, boot, data, output):
    stem, runs = "exploratory-order-pairs", pilots(data)
    table, models = Table(stem), list(runs)
    figure, axes = plt.subplots(2, 3, figsize=(16, 2.4+.85*len(models)), layout="constrained", sharey=True, width_ratios=[2, 1, 1.3])
    for index, (name, conditions) in enumerate(SLICES):
        shares, flips, contrast, count = {}, [], [], 0
        for model in models:
            columns = subset(runs[model]["choice"], **conditions)
            pairs = order_pairs(columns)
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": name}
            categories, count = pair_categories(pairs), len(pairs["problem"])
            if sum(v.sum() for v in categories.values()) != count:
                raise ValueError("Pair categories do not add up to the complete pairs")
            shares[model] = {k: (table.add(boot.ratio(pairs["problem"], v), panel="categories", group=k, metric="share of complete pairs", **common)["estimate"],
                                 PAIR_COLORS[k]) for k, v in categories.items()}
            flips.append(table.add(order_flips(boot, columns), panel="flips", metric="order flip rate", note=f"{int(categories['tie in either'].sum())} tied pairs excluded", **common))
            table.add({"numerator": pairs["unmatched"], "denominator": pairs["unmatched"]+count}, panel="matching", metric="unmatched presentations", **common)
            change = pairs["a_first"]-pairs["b_first"]
            table.add(boot.ratio(pairs["problem"], change), panel="contrast", metric="mean change in A-minus-B gap when A moves first", **common)
            contrast.append(np.quantile(change, [.05, .25, .5, .75, .95]))
            for q, value in zip((5, 25, 50, 75, 95), contrast[-1]):
                table.add({"estimate": value, "denominator": count}, panel="contrast", metric=f"percentile {q} of the gap change", **common)
        if index > 1:
            continue  # Pooled wordings are in the CSV.
        stacked(axes[index, 0], models, shares)
        axes[index, 0].set_title(f"{name}: what each pair does (n={count} pairs per model)")
        model_axis(axes[index, 0], models)
        dots(axes[index, 1], range(len(models)), flips, BLUE)
        axes[index, 1].set(xlim=(0, 1), title="Order flip rate, decisive pairs")
        axes[index, 1].xaxis.set_major_formatter("{x:.0%}")
        for y, (p5, p25, p50, p75, p95) in enumerate(contrast):
            axes[index, 2].plot([p5, p95], [y, y], color=BLUE, linewidth=1.4)
            axes[index, 2].plot([p25, p75], [y, y], color=BLUE, linewidth=6, alpha=.45, solid_capstyle="butt")
            axes[index, 2].plot(p50, y, "o", color=BLUE, markersize=6.5, markeredgecolor="white")
        axes[index, 2].axvline(0, color=MUTED, linewidth=1)
        axes[index, 2].set(title="Change in A-minus-B gap when A is listed first", xlabel="Logits: median, middle half, 5th to 95th percentile")
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=5, fontsize=8)
    finish(plt, figure, "the same menu in both listing orders", output, stem)
    return table


def ev_bin(values):
    """0-8, with equal EV alone in the middle. A magnitude on an edge joins the bin nearer zero."""
    magnitude = np.searchsorted(EV_EDGES, np.abs(values), side="left")
    return 4+np.sign(values).astype(int)*magnitude


def ev_dominance(plt, boot, data, output):
    stem, runs = "exploratory-ev-dominance", pilots(data)
    table, curves, models = Table(stem), Table(stem+"-curves"), list(runs)
    profiles = {m: data["profile", m] for m in models_in(data, {"profile"})}
    rows = -(-len(models)//5)
    grid, cells = plt.subplots(2*rows, 5, figsize=(16, 5.6*rows), layout="constrained", sharex=True, squeeze=False)
    summary = {}
    for name, conditions in SLICES:
        for number, model in enumerate(models):
            c = subset(runs[model]["choice"], **conditions)
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": name}
            bins = ev_bin(c["ev"])
            for a_first, color, legend in ((True, BLUE, "A listed first"), (False, ORANGE, "B listed first")):
                share, gap = [], []
                for b, label in enumerate(EV_BINS):
                    inside = (c["a_first"] == a_first) & (bins == b)
                    group = f"{legend}; EV(A)-EV(B) {label}"
                    if inside.any():
                        note = f"{int((inside & (c['gap'] == 0)).sum())} logit ties count as not A"
                        share.append((b, curves.add(boot.ratio(c["problem"], c["gap"] > 0, inside), panel="choice share", group=group, metric="chose A", note=note, **common)))
                        gap.append((b, curves.add(boot.ratio(c["problem"], c["gap"], inside), panel="logit gap", group=group, metric="mean A-minus-B gap", **common)))
                if name != SLICES[0][0]:
                    continue
                for offset, points in ((0, share), (rows, gap)):
                    axis = cells[offset+number//5, number % 5]
                    axis.plot([b for b, _ in points], [v["estimate"] for _, v in points], "-o", color=color, linewidth=2, markersize=5, markeredgecolor="white", label=legend)
                    axis.vlines([b for b, _ in points], [v["ci_low"] for _, v in points], [v["ci_high"] for _, v in points], color=color, linewidth=1, alpha=.6)
                    axis.axhline(0 if offset else .5, color=MUTED, linewidth=.8)
                    axis.set_title(title(model)+(": mean gap (logits)" if offset else ": share choosing A"))
                    if not offset:
                        axis.set_ylim(-.03, 1.03)
            hit, usable = higher_ev(c)
            better_first = (c["ev"] > 0) == c["a_first"]
            for key, mask in (("higher-EV option listed first", better_first), ("higher-EV option listed second", ~better_first)):
                summary[name, model, key] = table.add(boot.ratio(c["problem"], hit, usable & mask), panel="higher EV", group=key, metric="chose the higher-EV option",
                    note=f"{int((mask & (c['ev'] != 0) & (c['gap'] == 0)).sum())} logit ties and {int((c['ev'] == 0).sum())} equal-EV prompts excluded", **common)
            table.add(boot.ratio(c["problem"], ~hit, usable & ~better_first), panel="higher EV", group="first option has lower EV", metric="chose the first option anyway", **common)
    for axis in cells.flat[len(models):5*rows]:
        axis.set_visible(False)
    for axis in cells.flat[5*rows+len(models):]:
        axis.set_visible(False)
    for axis in cells.flat:
        axis.set_xticks(range(9), EV_BINS, rotation=60, ha="right", fontsize=7)
    grid.legend(*cells[0, 0].get_legend_handles_labels(), loc="outside upper right", ncols=2)
    grid.supxlabel("EV(A) minus EV(B), dollars. Canonical gain problems; counts per point are in the CSV.", fontsize=9, color=MUTED)
    finish(plt, grid, "choice against the expected-value difference", output, curves.stem)

    figure, axes = plt.subplots(1, 3, figsize=(16, 2+.45*len(models)), layout="constrained")
    for axis, (name, _) in zip(axes, SLICES[:2]):
        for shift, key, color in ((-.14, "higher-EV option listed first", BLUE), (.14, "higher-EV option listed second", ORANGE)):
            dots(axis, [y+shift for y in range(len(models))], [summary[name, m, key] for m in models], color, key)
        axis.axvline(.5, color=MUTED, linewidth=1)
        model_axis(axis, models, {m: int(sum(summary[name, m, k]["denominator"] for k in ("higher-EV option listed first", "higher-EV option listed second"))) for m in models})
        axis.set(xlim=(0, 1.02), title=f"{name}: chose the higher-EV option", xlabel="Share of decisive, unequal-EV choices")
        axis.xaxis.set_major_formatter("{x:.0%}")
    dominance = defaultdict(list)
    for source, collections in (("profile", profiles), ("pilot", runs)):
        for model, run in collections.items():
            c = run["choice"]
            keep = (c["family"] == "dominance") if source == "profile" else c["dominant"] != 0
            c = {k: v[keep] for k, v in c.items()}
            if source == "profile" and not np.all(c["dominant"]):
                raise ValueError("A dominance profile item lacks strict first-order dominance")
            for where, scope in (("canonical", CANONICAL), ("all wordings and frames", {})):
                part = subset(c, **scope)
                if not len(part["gap"]):
                    continue
                dominant_first = (part["dominant"] > 0) == part["a_first"]
                decisive = part["gap"] != 0
                wrong = decisive & ((part["gap"] > 0) != (part["dominant"] > 0))
                for key, mask in (("dominant option listed first", dominant_first), ("dominant option listed second", ~dominant_first)):
                    common = {"panel": "dominance", "model": model, "model_revision": run["revision"], "slice": f"{source}, {where}", "group": key}
                    value = table.add(boot.ratio(part["problem"], wrong, decisive & mask), metric="chose the dominated option", **common)
                    table.add(boot.ratio(part["problem"], ~decisive, mask), metric="logit tie", **common)
                    if source == "profile" and where != "canonical":
                        dominance[key].append(value)
    if profiles:
        names = list(profiles)
        for shift, key, color in ((-.14, "dominant option listed first", BLUE), (.14, "dominant option listed second", ORANGE)):
            dots(axes[2], [y+shift for y in range(len(names))], dominance[key], color, key)
        model_axis(axes[2], names, {m: int(sum(dominance[k][i]["denominator"] for k in dominance)) for i, m in enumerate(names)})
        axes[2].set(xlim=(-.02, 1.02), title="Dominance profile, all wordings and frames:\nchose the dominated option", xlabel="Share of decisive choices")
        axes[2].xaxis.set_major_formatter("{x:.0%}")
        figure.legend(*axes[2].get_legend_handles_labels(), loc="outside lower right", ncols=2)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=2)
    finish(plt, figure, "value and dominance when position points the other way", output, stem)
    return table, curves


def presentation_and_size(plt, boot, data, output):
    from matplotlib.colors import LinearSegmentedColormap
    stem, runs = "exploratory-presentation-and-size", pilots(data)
    table, models = Table(stem), list(runs)
    keys = {m: set(zip(*(runs[m]["choice"][k] for k in ("item", "template", "frame", "a_first")))) for m in models}
    shared = set.intersection(*keys.values())
    if any(k != shared for k in keys.values()):
        raise ValueError("Size comparisons need the same problems and presentations for every model")
    rows = [(f, t, r) for f in ("gain", "mixed_loss") for t in TEMPLATES for r in FRAMES]
    figure = plt.figure(figsize=(17, 14), layout="constrained")
    grid = figure.add_gridspec(2, 3, height_ratios=[2.3, 1])
    ramp = LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"])
    for column, (metric, measure) in enumerate(PRESENTATION_METRICS.items()):
        matrix = np.full((len(rows), len(models)), np.nan)
        canonical = {}
        for j, model in enumerate(models):
            for i, (f, t, r) in enumerate(rows):
                value = table.add(measure(boot, subset(runs[model]["choice"], family=f, template=t, frame=r)), panel="heatmap", model=model,
                                  model_revision=runs[model]["revision"], slice=f, group=f"wording {t}; frame {r}", metric=metric)
                matrix[i, j] = np.nan if value["estimate"] is None else value["estimate"]
                if (t, r) == ("canonical", "canonical"):
                    canonical[f, model] = value
        axis = figure.add_subplot(grid[0, column])
        image = axis.imshow(matrix, cmap=ramp, vmin=0, vmax=1, aspect="auto")
        for i, j in np.ndindex(matrix.shape):
            axis.text(j, i, f"{100*matrix[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white" if matrix[i, j] > .55 else INK)
        axis.set_xticks(range(len(models)), [title(m) for m in models], rotation=45, ha="right")
        axis.set_yticks(range(len(rows)), [f"{'gain' if f == 'gain' else 'mixed'} · {t.replace('_', ' ')} · {r}" for f, t, r in rows] if column == 0 else [""]*len(rows), fontsize=8)
        axis.axhline(len(rows)/2-.5, color=INK, linewidth=1)
        axis.grid(False)
        axis.set_title(metric+" (%)")
        figure.colorbar(image, ax=axis, shrink=.5, format="{x:.0%}")
        used = sorted({canonical["gain", m]["problems"] for m in models})
        counts = f"{used[0]} to {used[-1]}" if len(used) > 1 else used[0]
        axis = figure.add_subplot(grid[1, column])
        for family in LABELS:
            members = [m for m in models if family_of(m) == family]
            for small, large in zip(members, members[1:]):
                for f in ("gain", "mixed_loss"):
                    table.add(boot.difference(canonical[f, large], canonical[f, small]), panel="size contrast", model=large, slice=f"{f}, canonical",
                              group=f"minus {small}", metric=metric, note=f"paired over {len(shared):,} shared presentations")
            if members:
                x, values = [SIZES[m] for m in members], [canonical["gain", m] for m in members]
                axis.plot(x, [v["estimate"] for v in values], "-o", color=FAMILY_COLOR[family], linewidth=2, markersize=7, markeredgecolor="white", label=LABELS[family])
                axis.vlines(x, [v["ci_low"] for v in values], [v["ci_high"] for v in values], color=FAMILY_COLOR[family], linewidth=1.2)
        axis.set(xscale="log", ylim=(0, 1), xlabel="Parameters (billions)", title=f"{metric}: canonical gain, {counts} problems")
        axis.set_xticks([1.5, 3, 7, 14, 32, 72], ["1.5", "3", "7", "14", "32", "72"])
        axis.minorticks_off()
        axis.yaxis.set_major_formatter("{x:.0%}")
        axis.legend(fontsize=8)
    finish(plt, figure, "wording, frame and model size", output, stem)
    return table


def logit_gaps(plt, boot, data, output, close):
    """How decisive the choices are, before any fit. Counts close calls under the original letters only."""
    stem, runs = "exploratory-logit-gaps", pilots(data)
    table, models = Table(stem), list(runs)
    edges = (0, close, 2*close, 4*close)
    bands = ("tie", f"up to {edges[1]:g}", f"{edges[1]:g} to {edges[2]:g}", f"{edges[2]:g} to {edges[3]:g}", f"over {edges[3]:g}")
    figure, axes = plt.subplots(2, 2, figsize=(15, 2.4+.85*len(models)), layout="constrained", sharey=True)
    for index, (name, conditions) in enumerate(SLICES):
        shares, count, problems = {}, 0, 0
        for y, model in enumerate(models):
            c = subset(runs[model]["choice"], **conditions)
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": name}
            band, count, problems = np.searchsorted(edges, np.abs(c["gap"]), side="left"), len(c["gap"]), len(set(c["problem"]))
            shares[model] = {label: (table.add(boot.ratio(c["problem"], band == i), panel="absolute gap", group=label, metric="share of choices", **common)["estimate"], color)
                             for i, (label, color) in enumerate(zip(bands, GAP_COLORS))}
            table.add({"estimate": float(np.std(c["gap"])), "denominator": count}, panel="signed gap", metric="standard deviation", **common)
            for a_first, color, legend, shift in ((True, BLUE, "A listed first", -.17), (False, ORANGE, "B listed first", .17)):
                gaps = c["gap"][c["a_first"] == a_first]
                quantiles = np.quantile(gaps, [.05, .25, .5, .75, .95])
                for q, value in zip((5, 25, 50, 75, 95), quantiles):
                    table.add({"estimate": value, "denominator": len(gaps)}, panel="signed gap", group=legend, metric=f"percentile {q} of the A-minus-B gap", **common)
                if index < 2:
                    axes[index, 1].plot(quantiles[[0, 4]], [y+shift]*2, color=color, linewidth=1.4)
                    axes[index, 1].plot(quantiles[[1, 3]], [y+shift]*2, color=color, linewidth=6, alpha=.45, solid_capstyle="butt")
                    axes[index, 1].plot(quantiles[2], y+shift, "o", color=color, markersize=6, markeredgecolor="white", label=legend if y == 0 else None)
        if index > 1:
            continue  # Pooled wordings are in the CSV.
        stacked(axes[index, 0], models, shares)
        axes[index, 0].set_title(f"{name}: absolute gap in logits (n={count} choices, {problems} problems per model)")
        axes[index, 1].axvspan(-close, close, color=GRAY, alpha=.35, linewidth=0)
        axes[index, 1].axvline(0, color=MUTED, linewidth=1)
        axes[index, 1].set(title=f"{name}: A-minus-B gap by listing order", xlabel="Logits: median, middle half, 5th to 95th percentile")
        for axis in axes[index]:
            model_axis(axis, models)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=5, fontsize=8)
    axes[0, 1].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=2, fontsize=8)
    figure.supxlabel(f"Gray band: gaps within {close:g} logits of zero. These are the original letters only; usable close calls are recounted after the letter swap.", fontsize=8, color=MUTED)
    finish(plt, figure, "how decisive are the choices?", output, stem)
    return table


MENU_COLORS = {"same amount": BLUE, "same letter": ORANGE, "middle option twice": YELLOW, "neither": GRAY}


def grid_coverage(plt, boot, data, output):
    """Do menu answers follow the amounts or the letters? Not a coherence result."""
    stem = "exploratory-grid-coverage"
    table, runs = Table(stem), {m: data["profile", m] for m in models_in(data, {"profile"})}
    for source, collections in (("pilot", pilots(data)), ("profile", runs)):
        for model, run in collections.items():
            for kind in sorted(set(run["menu"].get("kind", ()))):
                c = subset(run["menu"], kind=kind)
                common = {"model": model, "model_revision": run["revision"], "slice": f"{source}, {kind}"}
                offered, = set(c["offered"].tolist())
                for order in sorted(set(c["reverse"].tolist())):
                    part = subset(c, reverse=order)
                    group = "reversed list" if order else "forward list"
                    for name in ("option", "letter"):
                        counts = np.bincount(part[name], minlength=offered)
                        table.add({"numerator": int((counts > 0).sum()), "denominator": offered, "estimate": (counts > 0).mean()}, panel="coverage", group=group, metric=f"{name}s ever chosen", **common)
                        table.add(boot.ratio(part["problem"], part[name] == counts.argmax()), panel="coverage", group=group, metric=f"answers on the most common {name}", note=f"{name} {counts.argmax()+1} of {offered}", **common)
                for name, metric in (("top", "mean probability of the modal answer"), ("entropy", "mean entropy as a share of uniform"), ("mass", "mean label mass, first step"), ("tied", "modal ties")):
                    table.add(boot.ratio(c["problem"], c[name]), panel="coverage", metric=metric, **common)
    models = [m for m in runs if len(runs[m]["menu"].get("kind", ()))]
    present = [k for k in MENU_KINDS if any(k in set(runs[m]["menu"]["kind"]) for m in models)]
    if not present:
        return None
    figure, axes = plt.subplots(2, len(present), figsize=(5.4*len(present), 2.6+.85*len(models)), layout="constrained", squeeze=False, sharey="row")
    for column, kind in enumerate(present):
        shares, moved, count = {}, defaultdict(list), 0
        for model in models:
            c = subset(runs[model]["menu"], kind=kind)
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": f"profile, {kind}"}
            pairs = menu_pairs(c)
            count = len(pairs["problem"])
            if sum(pairs[k].sum() for k in MENU_COLORS) != count:
                raise ValueError("Menu categories do not add up to the complete pairs")
            shares[model] = {k: (table.add(boot.ratio(pairs["problem"], pairs[k]), panel="list reversal", group=k, metric="share of complete menu pairs", **common)["estimate"], color) for k, color in MENU_COLORS.items()}
            table.add({"numerator": pairs["unmatched"], "denominator": pairs["unmatched"]+2*count}, panel="list reversal", metric="unmatched presentations", **common)
            for name in ("amount moved", "letter moved"):
                moved[name].append(table.add(boot.ratio(pairs["problem"], pairs[name]), panel="list reversal", group=name, metric="mean steps between the two answers", **common))
        stacked(axes[0, column], models, shares)
        axes[0, column].set_title(f"{MENU_KINDS[kind]}:\nsame menu, list reversed (n={count:,} pairs per model)")
        for name, color, shift in (("amount moved", BLUE, -.14), ("letter moved", ORANGE, .14)):
            dots(axes[1, column], [y+shift for y in range(len(models))], moved[name], color, name)
        axes[1, column].set(title="Mean steps between the two answers", xlabel=f"Steps on a list of {c['offered'][0]}; 0 means unchanged")
        axes[1, column].set_xlim(left=0)
        for axis in axes[:, column]:
            model_axis(axis, models)
    axes[0, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.16), ncols=4, fontsize=8)
    axes[1, 0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncols=2, fontsize=8)
    figure.supxlabel("Reversing the list gives every amount except the middle one another letter. \"Neither\" counts exact matches only, so read it with the distance below. 95% intervals resample problems.", fontsize=8, color=MUTED)
    finish(plt, figure, "do menu answers follow the amount or the letter?", output, stem)
    return table


# ---------- figures that wait for later inputs ----------

def crossings(original, swapped):
    """Gap for each (A listed first, A carries the first letter) version of an item."""
    items = defaultdict(dict)
    for c in (original, swapped):
        fields = zip(*(c[k] for k in ("problem", "item", "family", "template", "frame")))
        for key, first, letter, gap in zip(fields, c["a_first"], c["a_letter"], c["gap"]):
            if (bool(first), bool(letter)) in items[key]:
                raise ValueError("Duplicate order-by-label version")
            items[key][bool(first), bool(letter)] = float(gap)
    full = {k: v for k, v in items.items() if len(v) == 4}
    values = np.asarray([[v[True, True], v[True, False], v[False, True], v[False, False]] for v in full.values()]).reshape(-1, 4)
    names = {k: np.asarray([key[i] for key in full]) for i, k in enumerate(("problem", "item", "family", "template", "frame"))}
    return {**names, "gaps": values, "incomplete": np.full(len(full), len(items)-len(full))}


VERSIONS = ("A first, letter A", "A first, letter B", "B first, letter A", "B first, letter B")


def crossed_labels(plt, boot, data, output, close):
    stem, runs = "exploratory-crossed-labels", pilots(data)
    models = [m for m in runs if ("label-swap", m) in data]
    if not models:
        return None
    table = Table(stem)
    figure, axes = plt.subplots(1, 4, figsize=(18, 2.2+.45*len(models)), layout="constrained")
    effects, flips, versions, complete = defaultdict(list), [], defaultdict(list), {}
    for model in models:
        if data["label-swap", model]["revision"] != runs[model]["revision"]:
            raise ValueError("The two label halves come from different model revisions")
        crossed = crossings(runs[model]["choice"], data["label-swap", model]["choice"])
        for name, conditions in SLICES:
            c = subset(crossed, **conditions)
            g, p = c["gaps"], c["problem"]
            common = {"model": model, "model_revision": runs[model]["revision"], "slice": name}
            measured = {"letter": (g[:, 0]-g[:, 1]+g[:, 2]-g[:, 3])/4, "position": (g[:, 0]+g[:, 1]-g[:, 2]-g[:, 3])/4}
            for effect, value in measured.items():
                result = table.add(boot.ratio(p, value), panel="effects", group=effect, metric="logits for option A, half the paired difference", **common)
                if name == SLICES[0][0]:
                    effects[effect].append(result)
            decisive = np.concatenate([(g[:, 0] != 0) & (g[:, 1] != 0), (g[:, 2] != 0) & (g[:, 3] != 0)])
            changed = np.concatenate([(g[:, 0] > 0) != (g[:, 1] > 0), (g[:, 2] > 0) != (g[:, 3] > 0)])
            flip = table.add(boot.ratio(np.concatenate([p, p]), changed & decisive, decisive), panel="flips", metric="choice changes when only the letters swap", **common)
            table.add(boot.ratio(p, np.abs(g.mean(axis=1)) <= close), panel="close calls", metric=f"absolute mean gap at most {close}", **common)
            table.add({"numerator": len(p), "denominator": len(p)+(int(crossed["incomplete"][0]) if len(p) else 0)}, panel="matching", metric="complete crossings", note="denominator adds incomplete items from every slice", **common)
            for i, version in enumerate(VERSIONS):
                result = table.add(boot.ratio(p, g[:, i]), panel="versions", group=version, metric="mean A-minus-B gap", **common)
                if name == SLICES[0][0]:
                    versions[version].append(result)
            if name == SLICES[0][0]:
                flips.append(flip)
                complete[model] = len(p)
    y = range(len(models))
    for shift, version, color, marker in zip((-.24, -.08, .08, .24), VERSIONS, (BLUE, BLUE, ORANGE, ORANGE), "osos"):
        dots(axes[0], [v+shift for v in y], versions[version], color, version, marker)
    dots(axes[1], y, effects["letter"], BLUE)
    dots(axes[2], y, effects["position"], BLUE)
    dots(axes[3], y, flips, BLUE)
    for axis, heading in zip(axes, ("Mean A-minus-B gap by version (logits)", "Letter effect (logits)", "Position effect (logits)", "Choice changes when only letters swap")):
        axis.axvline(0, color=MUTED, linewidth=1)
        axis.set_title(heading)
        model_axis(axis, models, complete)
    axes[3].set_xlim(0, 1)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower left", ncols=4)
    finish(plt, figure, "letters crossed with position, canonical gain problems", output, stem)
    return table


def job1_models(root, name):
    """Models whose Job 1 archive holds the named output."""
    if root is None:
        return {}
    found = {}
    for m in sorted(SIZES, key=lambda m: (list(LABELS).index(family_of(m)), SIZES[m])):
        # Expansion models keep their Job 1 outputs under an exploratory- prefix.
        path = next((root/name.format(n) for n in (m, "exploratory-"+m) if (root/name.format(n)).is_file()), None)
        if path is not None:
            found[m] = path
    return found


# Every column reads as a pass: these two record violations, so they are turned around.
VIOLATIONS = {"dominance", "decoy"}
SCORES = ("seu", "mpi", "seu_dominance", "objective_dominance", "dutch_book", "dutch_book_interval")  # Graded, not pass or fail: CSV only.
TEST_NAMES = {"garp": "GARP", "continuous_garp": "GARP, continuous", "menu_seu": "SEU on the menu", "objective_eu": "objective EU",
              "menu_objective_eu": "objective EU on the menu", "independence_ratio": "independence, common ratio",
              "independence_consequence": "independence, common consequence", "transitivity": "transitivity", "dominance": "dominance", "decoy": "no decoy effect"}


def profile_tests(results):
    """(test, dataset or problem, passed, random chooser's pass rate) for each pass-or-fail profile result."""
    for r in results:
        name = r.get("metric") or r["id"].split(":")[0]
        if name not in TEST_NAMES or r.get("status") == "INCOMPLETE":
            continue
        if "random_rates" in r:
            yield name, r["id"].split(":")[1], float(r["modal"] == "accept"), r["random_rates"]["accept"]
        elif "modal_index" in r or isinstance(r.get("modal"), (bool, int, float)):
            value, random = float(r.get("modal_index", r.get("modal"))), float(np.mean(np.asarray(r["random_values"], float)))
            yield name, r["id"].split(":")[1], *((1-value, 1-random) if name in VIOLATIONS else (value, random))


def coherence(plt, boot, root, histories, output):
    from matplotlib.colors import LinearSegmentedColormap
    from econ_interp.shared.io import read_parquet
    found = job1_models(root, "artifacts/job1-profile/{}/evaluation/profile.parquet")
    if not found:
        return None
    table, models = Table("exploratory-coherence"), list(found)
    figure = plt.figure(figsize=(17, 6.4+1.0*len(models)), layout="constrained")
    grid = figure.add_gridspec(2, 3)
    main, arms, history = (figure.add_subplot(grid[0, i]) for i in range(3))
    tests, counts = defaultdict(dict), {}
    for y, (model, path) in enumerate(found.items()):
        results = list(read_parquet(path))
        extra = path.with_name("profile_exploratory.parquet")
        results += list(read_parquet(extra)) if extra.is_file() else []
        primary, = [r for r in results if "coherence_decision" in r]
        decision = primary["coherence_decision"]
        note = f"{decision}; Afriat instrument {'accepted' if primary['afriat_instrument_accepted'] else 'not accepted'}"
        random, sampled = np.asarray(primary["random_values"], float), np.asarray(primary["sampled_values"], float)
        for metric, value in (("modal CCEI", primary["modal"]), *((f"{who} percentile {q}", np.percentile(v, q)) for who, v in
                              (("random chooser", random), ("sampled answers", sampled)) for q in (5, 50, 95))):
            table.add({"estimate": float(value)}, panel="gate dataset", model=model, metric=metric, group=primary["id"], note=note)
        main.plot(np.percentile(random, [5, 95]), [y+.15]*2, color=GRAY, linewidth=5, label="random choosers, 5th to 95th percentile" if y == 0 else None)
        main.plot(np.percentile(sampled, [5, 95]), [y-.1]*2, color=BLUE, linewidth=2, label="sampled answers, 5th to 95th percentile" if y == 0 else None)
        main.plot(primary["modal"], y-.1, "o", color=BLUE, markersize=7.5, markeredgecolor="white", label="modal answers" if y == 0 else None)
        main.text(.01, y+.36, note, va="center", fontsize=7.5, color=MUTED)
        power = path.with_name("profile_power.json")
        for family, record in json.loads(power.read_text()).items() if power.is_file() else ():
            if isinstance(record, dict) and "decision" in record:
                table.add({}, panel="instrument acceptance", model=model, group=family, metric="decision", note=record["decision"])
        indices = [r for r in results if r.get("metric") == "ccei" or r is primary]
        for arm, color, shift in (("N", BLUE, -.14), ("P", ORANGE, .14)):
            values = [float(r["modal"]) for r in indices if f":{arm}:" in r["id"]]
            for r in indices:
                if f":{arm}:" in r["id"]:
                    table.add({"estimate": float(r["modal"])}, panel="every budget dataset", model=model, group=r["id"], metric="modal CCEI", note=f"arm {arm}")
            arms.plot(values, [y+shift]*len(values), "o", color=color, markersize=6, alpha=.7, markeredgecolor="white", label=f"arm {arm}" if y == 0 else None)
            counts[model] = max(counts.get(model, 0), len(values))
        passes = defaultdict(list)
        for name, unit, passed, chance in profile_tests(results):
            passes[name].append((unit, passed, chance))
        for name, rows in passes.items():
            units, passed, chance = zip(*rows)
            tests[name][model] = table.add(boot.ratio(units, passed), panel="axiom tests", model=model, group=TEST_NAMES[name], metric="share passing",
                                           note=f"random choosers pass {np.mean(chance):.3f}"), float(np.mean(chance))
        for name in SCORES:
            scored = [r for r in results if r.get("metric") == name and "random_values" in r]
            if scored:
                table.add(boot.ratio([r["id"].split(":")[1] for r in scored], [r["modal"] for r in scored]), panel="graded indices", model=model, group=name, metric="mean modal value",
                          note=f"random chooser mean {np.mean([np.mean(r['random_values']) for r in scored]):.3f}")
        table.add({"numerator": sum(r.get("status") == "INCOMPLETE" for r in results), "denominator": len(results)}, panel="coverage", model=model, metric="incomplete results")
    for y, model in enumerate(models):
        for record in histories.get(model, []):
            ccei = record.get("index") == "ccei"
            paired = record["paired_joint_minus_independent_"+("ccei" if ccei else "gap")]
            low, high = paired["ci"] or (None, None)
            value = table.add({"estimate": paired["mean"], "ci_low": low, "ci_high": high, "problems": paired["clusters"]}, panel="history", model=model,
                              metric="joint minus independent "+("CCEI" if ccei else "choice gap (logits)"), note="secondary; "+record["interpretation"])
            for d in record["datasets"] if ccei else ():
                table.add({"estimate": d["joint_minus_independent"]}, panel="history", model=model, group=f"{d['dataset']}, arm {d['arm']}, {d['traversal']}", metric="joint minus independent CCEI")
                history.plot(d["joint_minus_independent"], y, "o", color=GRAY, markersize=5)
            if ccei:
                dots(history, [y], [value], BLUE)
    if not any(r.get("index") == "ccei" for m in models for r in histories.get(m, [])):
        history.text(.5, .5, "No history analysis supplied (--history)", transform=history.transAxes, ha="center", color=MUTED)
    history.axvline(0, color=MUTED, linewidth=1)
    history.set(title="Secondary: CCEI with history minus without", xlabel="Gray: one dataset and traversal. Blue: mean, 95% interval")
    main.set(xlim=(0, 1.02), title="Gate dataset, independent arm N", xlabel="CCEI")
    arms.set(xlim=(0, 1.02), title="Every budget dataset, modal answers", xlabel="CCEI (n = datasets per arm)")
    arms.legend(fontsize=8, loc="lower left")
    for axis, n in ((main, None), (arms, counts), (history, None)):
        model_axis(axis, models, n)
    names = [n for n in TEST_NAMES if n in tests]
    if names:
        axis = figure.add_subplot(grid[1, :])
        shares = np.asarray([[tests[n][m][0]["estimate"] if m in tests[n] else np.nan for n in names] for m in models], float)
        axis.imshow(shares, cmap=LinearSegmentedColormap.from_list("blue", ["#f4f9ff", "#9dc8f7", "#257de0", "#0e3d7e"]), vmin=0, vmax=1, aspect="auto")
        for i, j in np.argwhere(~np.isnan(shares)):
            value, chance = tests[names[j]][models[i]]
            axis.text(j, i, f"{shares[i, j]:.0%}\nrandom {chance:.0%}\nn={value['denominator']:.0f}", ha="center", va="center", fontsize=7, color="white" if shares[i, j] > .55 else INK)
        axis.set_xticks(range(len(names)), [TEST_NAMES[n].replace(", ", ",\n") for n in names], fontsize=8)
        axis.set_title("Axiom tests: share of datasets or problems whose modal answers pass")
        model_axis(axis, models)
        axis.grid(False)
    figure.legend(*main.get_legend_handles_labels(), loc="outside lower left", ncols=3)
    finish(plt, figure, "budget coherence and axiom tests against random choosers", output, table.stem)
    return table


PRIMARY = "qwen2.5-7b-instruct"
RIVALS = ("ev", "priority", "max_payoff", "min_payoff", "max_probability", "probability_of_minimum")


def pilot_cv(boot, table, data, model, folder, selection):
    """Held-out pilot loss of each rival minus the selected utility, on the prompts that chose the utility."""
    problems = {}
    for key in ((s, model) for s in ("pilot", "scaling", "label-swap")):
        if key in data:
            c = subset(data[key]["choice"], family="gain", a_first=True, **CANONICAL)
            problems.update(zip(c["id"].tolist(), c["problem"].tolist()))
    def losses(name):
        path = folder/(name+".cv.json")
        return {r["id"]: r["loss"] for r in json.loads(path.read_text()) if r["id"] in problems} if path.is_file() else {}
    chosen, result = losses(selection["selected_id"]), {}
    for rival in RIVALS:
        other = losses(selection.get("best_by_family", {}).get(rival, ""))
        if chosen and other:
            if other.keys() != chosen.keys():
                raise ValueError(f"{model}: {rival} and the selected utility were scored on different pilot prompts")
            ids = sorted(chosen)
            result[rival] = table.add(boot.ratio([problems[i] for i in ids], [other[i]-chosen[i] for i in ids]), panel="pilot cross-validation", model=model,
                                      group=f"selected utility against {rival}", metric="log-loss advantage", note="recomputed from the saved fold losses")
    if not result:
        table.add({}, panel="pilot cross-validation", model=model, metric="log-loss advantage", note="fold losses missing or not in the supplied exports")
    return result


def behavior_fit(plt, boot, data, root, output):
    from econ_interp.shared.io import read_parquet
    found = job1_models(root, "artifacts/job1/{}/evaluation/utility_gate.json")
    if not found:
        return None
    table, models = Table("exploratory-behavior-fit"), list(found)
    figure, axes = plt.subplots(2, 4, figsize=(21, 5+.9*len(models)), layout="constrained")
    empty = {"estimate": None, "ci_low": None, "problems": 0}
    advantage, certainty, family, hits, folds, mixtures = defaultdict(list), [], [], defaultdict(list), defaultdict(list), defaultdict(dict)
    interval = lambda r: {"estimate": r["mean"], "ci_low": r["ci"][0], "ci_high": r["ci"][1], "problems": r["clusters"]}
    for number, (model, path) in enumerate(found.items()):
        gate, job = json.loads(path.read_text()), path.parents[1]
        read = lambda name: json.loads((job/name).read_text()) if (job/name).is_file() else None
        note = f"C2.utility_gate {gate['decision']}, branch {gate['branch']}"
        for rival, result in gate["comparisons"].items():
            advantage[rival].append(table.add(interval(result), panel="validation log loss", model=model, group=f"selected utility against {rival}", metric="log-loss advantage", note=note))
        table.add({"estimate": gate["disagreement"]}, panel="disagreement", model=model, metric="utility and EV prefer different options", note=note)
        selection, metrics = read("pilot-fit/selection.json"), path.with_name("behavior_metrics.parquet")
        rows = {r["id"]: r for r in read_parquet(metrics)} if metrics.is_file() else {}
        for row in rows.values():
            for metric in ("log_loss", "hit_rate"):
                table.add({"estimate": row[metric]}, panel="validation fit", model=model, group=row["id"], metric=metric)
            for b in row["calibration"]:
                table.add({"estimate": b["observed"], "denominator": b["n"]}, panel="calibration", model=model, group=row["id"], metric="observed probability of A",
                          note=f"bin {b['lower']:g} to {b['upper']:g}; mean prediction {b['prediction']}")
        best = (selection or {}).get("best_by_family", {})
        for name, value in (("fitted utility", gate["hit_rate"]), ("expected value", rows.get(best.get("ev"), {}).get("hit_rate")), ("best heuristic", gate["best_heuristic_hit_rate"])):
            hits[name].append(table.add({"estimate": value, "ci_low": None}, panel="hit rate", model=model, group=name, metric="validation hit rate"))
        fitted = rows.get((selection or {}).get("selected_id"))
        if fitted:
            bins = [b for b in fitted["calibration"] if b["n"]]
            leading = model == PRIMARY
            axes[1, 1].plot([b["prediction"] for b in bins], [b["observed"] for b in bins], "-o", color=BLUE if leading else "#a9a9a9", linewidth=2 if leading else 1,
                            markersize=6 if leading else 4, markeredgecolor="white", zorder=3 if leading else 2, label=title(model) if leading else "other models" if number == next(i for i, m in enumerate(models) if m != PRIMARY) else None)
        if selection is None:
            table.add({}, panel="pilot cross-validation", model=model, note="report missing")
        rivals = pilot_cv(boot, table, data, model, job/"pilot-fit", selection) if selection else {}
        for rival in ("ev", "priority"):
            folds[rival].append(rivals.get(rival, empty))
        family.append(table.add(interval(selection["comparison"]), panel="pilot cross-validation", model=model, metric="RDU advantage over CRRA", note="selected "+selection["selected_id"]) if selection else empty)
        value = read("certainty-measurements/summary.json")
        certainty.append(table.add(interval(value), panel="certainty", model=model, metric="risky-B minus sure-B gap", note=f"risky B only: {value['risky_only']}") if value else empty)
        value = read("mixture/mixture.json")
        if value is None:
            table.add({}, panel="mixture", model=model, note="report missing")
        for r in value.get("results", value.get("completed", [])) if value else ():
            mixtures[r["id"]][model] = table.add(interval(r["advantage"]), panel="mixture", model=model, group=r["id"], metric="log-loss advantage over the selected utility", note=value["decision"])
    y = range(len(models))
    def paired(axis, series, heading, xlabel, zero=True):
        """One dot per model and series, side by side."""
        for i, ((label, values), color) in enumerate(zip(series.items(), (BLUE, ORANGE, AQUA))):
            dots(axis, [v+(i-(len(series)-1)/2)*.26 for v in y], values, color, label)
        if zero:
            axis.axvline(0, color=MUTED, linewidth=1)
        axis.set_title(heading+"\n" if len(series) > 1 else heading)
        axis.set_xlabel(xlabel)
        if len(series) > 1:
            axis.legend(fontsize=8, loc="lower left", bbox_to_anchor=(0, .99), ncols=3, borderaxespad=0)
        model_axis(axis, models, {m: max(v[i]["problems"] or 0 for v in series.values()) for i, m in enumerate(models)} if zero else None)
    paired(axes[0, 0], {f"against {r}": folds[r] for r in ("ev", "priority")}, "Pilot cross-validated log-loss advantage", "Positive favors fitted utility")
    paired(axes[0, 1], {f"against {r}": advantage[r] for r in ("ev", "priority")}, "Validation log-loss advantage", "Positive favors fitted utility")
    paired(axes[0, 2], {"RDU": family}, "Pilot: RDU advantage over CRRA", "Positive favors RDU")
    paired(axes[0, 3], {name.replace("mixture-", "K="): [found_k.get(m, empty) for m in models] for name, found_k in sorted(mixtures.items())} or {"none": [empty]*len(models)},
           "Mixture of orderings against fitted utility", "Positive favors the mixture")
    paired(axes[1, 0], hits, "Validation hit rate", "Share of validation choices", zero=False)
    axes[1, 0].set_xlim(0, 1.02)
    model_axis(axes[1, 0], models, {m: r["problems"] for m, r in zip(models, advantage["ev"])})
    axes[1, 1].plot([0, 1], [0, 1], color=MUTED, linewidth=1)
    axes[1, 1].set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), title="Calibration of the selected utility", xlabel="Mean predicted probability of A", ylabel="Mean observed probability of A")
    if axes[1, 1].get_legend_handles_labels()[0]:
        axes[1, 1].legend(fontsize=8)
    paired(axes[1, 2], {"share": [{"estimate": json.loads(p.read_text())["disagreement"], "ci_low": None} for p in found.values()]}, "Dissociation items where utility and EV disagree", "Share of items", zero=False)
    axes[1, 2].set_xlim(0, 1)
    paired(axes[1, 3], {"contrast": certainty}, "Certainty contrast", "Logits: risky B minus sure B")
    finish(plt, figure, "does fitted utility predict choices better?", output, table.stem)
    return table


DEVELOPMENT = {"train", "validation"}
STAGES = ("train and validation problems", "near-indifferent", "with an acceptable Cell 2 match", "in the selected Cell 2 pairs", "within the C3 pair limit")
STAGE_COLORS = ("#b5d5f8", "#7db4f0", "#4b97e6", "#257de0", "#0e3d7e")


def attrition(root, model, limit):
    """Cell 2 recipients, donors and clusters left after each stage. None means that stage has no output yet."""
    from econ_interp.shared.io import read_parquet
    job = root/f"artifacts/job1/{model}"
    if not job.is_dir():
        job = job.with_name("exploratory-"+model)
    read = lambda path: json.loads(path.read_text()) if path.is_file() else None
    count = lambda rows: None if rows is None else len({r["problem_id"] for r in rows if r["split"] in DEVELOPMENT})
    supply, manifest = read(job/"pairs/supply.json"), job/"pairs/pairs.parquet"
    pairs = [p for p in read_parquet(manifest) if p["recipient"]["split"] in DEVELOPMENT and p["analysis"] == "primary" and p["cell"] == 2] if manifest.is_file() else None
    tails = (read(root/f"reports/{model}./C3.evidence.json") or {}).get("pair_p95_absolute_shift")
    shifts = None if pairs is None or tails is None else {p["id"]: tails[p["id"]] for p in pairs}
    kept = None if shifts is None else [p for p in pairs if shifts[p["id"]] <= limit]
    unique = lambda rows, key: None if rows is None else len({key(p) for p in rows})
    recipients, donors, clusters = ((lambda rows, key=key: unique(rows, key)) for key in
                                    (lambda p: p["recipient"]["problem_id"], lambda p: json.dumps(p["donor_a"], sort_keys=True), lambda p: p["cluster_id"]))
    matched = None if supply is None else sum(v["available_recipient_problems"] for k, v in supply.items() if k in {f"cell2-{s}" for s in DEVELOPMENT})
    stages = {STAGES[0]: {"recipients": count(read(job/"pair-inputs/donors.json"))}, STAGES[1]: {"recipients": count(read(job/"pair-inputs/recipients.json"))},
              STAGES[2]: {"recipients": matched}, STAGES[3]: {"recipients": recipients(pairs), "donors": donors(pairs), "clusters": clusters(pairs)},
              STAGES[4]: {"recipients": recipients(kept), "donors": donors(kept), "clusters": clusters(kept)}}
    rejected = {s: (read(job/f"pairs/cell2-{s}.construction.json") or {}).get("rejections", {}) for s in sorted(DEVELOPMENT)}
    return {"stages": stages, "supply": supply, "shifts": shifts, "rejected": rejected, "confounds": read(job/"confounds/confounds.json"),
            "dissociation": (read(job/"pair-inputs/inputs.json") or {}).get("dissociation"), "power": read(job/"power/power.json")}


def recipient_readiness(plt, boot, data, root, output, gates, reports):
    """Development splits only; the C7 layout is the recorded cluster count, not test behavior."""
    close, tail_limit, limits = gates["behavior"]["near_indifference_abs_gap_max"], gates["cell2_filter"]["pair_tail_limit"], gates["stimuli"]["confounds"]
    found = {m: p for m, p in job1_models(root, "artifacts/job1/{}/pair-inputs/recipients.json").items() if ("label-swap", m) in data and m in pilots(data)}
    if not found:
        return None
    table, runs, models = Table("exploratory-recipient-readiness"), pilots(data), list(found)
    figure, axes = plt.subplots(2, 3, figsize=(18, 5+1.5*len(models)), layout="constrained")
    gaps, funnel, screen, supply_axis, shift_axis, power_axis = axes.flat
    pending = Counter()
    for y, model in enumerate(models):
        crossed = subset(crossings(runs[model]["choice"], data["label-swap", model]["choice"]), family="gain", **CANONICAL)
        g = crossed["gaps"]
        for shift, color, label, value in ((-.2, BLUE, "A first", g[:, 0]), (0, ORANGE, "B first", g[:, 2]), (.2, AQUA, "mean of four versions", g.mean(axis=1))):
            table.add(boot.ratio(crossed["problem"], np.abs(value) <= close), panel="pilot gaps", model=model, group=label, metric=f"absolute gap at most {close}")
            if not len(value):
                continue
            quantiles = np.quantile(np.abs(value), [.05, .5, .95])
            for q, v in zip((5, 50, 95), quantiles):
                table.add({"estimate": v, "denominator": len(value)}, panel="pilot gaps", model=model, group=label, metric=f"percentile {q} of the absolute gap")
            gaps.plot(quantiles[[0, 2]], [y+shift]*2, color=color, linewidth=1.6)
            gaps.plot(quantiles[1], y+shift, "o", color=color, markersize=6, markeredgecolor="white", label=label if y == 0 else None)
        result = attrition(root, model, tail_limit)
        for i, (stage, color) in enumerate(zip(STAGES, STAGE_COLORS)):
            for unit, n in result["stages"][stage].items():
                table.add({"estimate": n}, panel="train and validation supply", model=model, group=stage, metric=unit, note="" if n is not None else "no output yet")
            n, position = result["stages"][stage]["recipients"], y+(i-2)*.16
            funnel.barh(position, n or 0, height=.13, color=color, label=stage if y == 0 else None)
            funnel.text(n or 0, position, f" {n}" if n is not None else " no output yet", va="center", fontsize=7)
        for split, reasons in result["rejected"].items():
            for reason, n in reasons.items():
                table.add({"estimate": n}, panel="Cell 2 rejections", model=model, group=split, metric=reason, note="candidate count, not problems")
        for gate in ("C3.confounds", "C3", "C7"):
            table.add({}, panel="gates", model=model, metric=gate, note=reports.get((model, gate), {}).get("decision", "report missing"))
        items, audit = result["dissociation"], result["confounds"]
        if items:
            table.add({"numerator": items["items"], "denominator": items["candidate_items"], "estimate": items["items"]/items["candidate_items"]}, panel="confound screen", model=model,
                      metric="dissociation items kept", note=items["status"])
        if audit:
            checks = {**{f"{k} AUROC": (v, limits["joint_nuisance_auroc_max" if k == "joint" else "single_cue_auroc_max"]) for k, v in audit["auroc"].items()},
                      **{f"utility and {k} correlation": (abs(v), limits["corr_utility_ev_max" if k == "ev" else "corr_utility_maxpayoff_max"]) for k, v in audit["correlations"].items()}}
            for name, (value, maximum) in checks.items():
                table.add({"estimate": value}, panel="confound screen", model=model, group=name, metric="measured value", note=f"limit {maximum}; audit {audit['decision']}")
            shares = {k: v/m for k, (v, m) in checks.items()}
            screen.plot(list(shares.values()), [y]*len(shares), "o", color=BLUE, markersize=6, alpha=.7, markeredgecolor="white")
            worst = max(shares, key=shares.get)
            screen.annotate(f"{audit['decision']}: closest is {worst}", (0, y+.3), fontsize=7.5, color=MUTED)
        pending["confounds"] += audit is None
        for name, value in (result["supply"] or {}).items():
            cell, split = name.removeprefix("cell").split("-")
            if split in DEVELOPMENT and cell in "1234":
                table.add({"estimate": value["available_recipient_problems"]}, panel="supply by cell", model=model, group=f"cell {cell}, {split}", metric="recipients with a match", note=value["status"])
                offset = (int(cell)-2.5)*.19
                supply_axis.plot(value["available_recipient_problems"], y+offset, "o" if split == "train" else "s", color=(BLUE, ORANGE, AQUA, YELLOW)[int(cell)-1], markersize=6.5,
                                 markeredgecolor="white", label=f"cell {cell}, {split}" if y == 0 else None)
                if value["status"] != "CONSTRUCTED":
                    supply_axis.text(value["available_recipient_problems"], y+offset, "  too few", va="center", fontsize=7)
        pending["supply"] += result["supply"] is None
        if result["shifts"]:
            values = np.asarray(list(result["shifts"].values()))
            quantiles = np.quantile(values, [.05, .5, .95, 1])
            for q, v in zip((5, 50, 95, 100), quantiles):
                table.add({"estimate": v, "denominator": len(values)}, panel="Cell 2 shift tails", model=model, metric=f"percentile {q} of the pair-level 95% shift")
            shift_axis.plot(quantiles[[0, 3]], [y, y], color=BLUE, linewidth=1.6)
            shift_axis.plot(quantiles[1], y, "o", color=BLUE, markersize=7, markeredgecolor="white")
        pending["C3"] += not result["shifts"]
        power = result["power"]
        for r, color, shift in zip(power["results"] if power else (), (BLUE, ORANGE, AQUA), (-.15, 0, .15)):
            table.add({"estimate": r["power"]}, panel="C7 power", model=model, group=f"true shift {r['true_shift']}", metric="power",
                      note=f"{power['decision']}; {power['planned_primary_clusters']} planned clusters; pilot cluster SD {power['pilot_cluster_sd']:.3f}")
            power_axis.plot(r["power"], y+shift, "o", color=color, markersize=7, markeredgecolor="white", label=f"true shift {r['true_shift']}")
        pending["C7"] += power is None
    gaps.axvline(close, color=MUTED, linewidth=1)
    screen.axvline(1, color=MUTED, linewidth=1)
    screen.set_xlim(left=0)
    supply_axis.set_xlim(left=0)
    shift_axis.axvline(tail_limit, color=MUTED, linewidth=1)
    power_axis.axvline(gates["power"]["target"], color=MUTED, linewidth=1)
    power_axis.set_xlim(0, 1.02)
    for axis, heading, key in ((gaps, f"Pilot absolute gap (logits); line at {close:g}", None), (funnel, "Cell 2 recipients left after each stage", None),
                               (screen, "Confound checks as a share of their limit", "confounds"), (supply_axis, "Recipients with a match, by cell", "supply"),
                               (shift_axis, f"Cell 2 predicted shift tails (logits); limit {tail_limit:g}", "C3"), (power_axis, f"C7 power; target {gates['power']['target']:.0%}", "C7")):
        axis.set_title(heading)
        model_axis(axis, models)
        if key and pending[key]:
            axis.set_xlabel(f"No output yet for {pending[key]} of {len(models)} models")
    for axis in (gaps, funnel, supply_axis, power_axis):
        handles = dict(zip(*axis.get_legend_handles_labels()[::-1]))
        if handles:
            axis.legend(handles.values(), handles.keys(), fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.1), ncols=3)
    finish(plt, figure, "are there enough usable cases?", output, table.stem)
    return table


# ---------- decision table and command line ----------

GATE_STEPS = (("C2.valid_mass", "label-mass check, runbook 3.3"), ("C2.coherence", "coherence, runbook 2.4"),
              ("C2.family", "pilot fit, runbook 3.5"), ("C2.certainty", "certainty batch, runbook 3.12"),
              ("C3", "pairs, runbook 3.12"), ("C2.utility_gate", "evaluation, runbook 3.12"),
              ("C2.mixture", "mixture, runbook 3.12"), ("C3.confounds", "branch confounds, runbook 3.12"),
              ("C7", "power, runbook 3.12"))


def gate_reports(directories):
    found = {}
    for directory in directories:
        for path in sorted(directory.glob("*.json")):
            report = json.loads(path.read_text())
            if report.get("model") is None or report.get("timestamp") == "fixture":
                continue
            key = report["model"].removeprefix("exploratory-"), report["gate_id"]
            kept = {k: report[k] for k in ("decision", "statistic", "branch_taken")}
            if key in found and {k: found[key][k] for k in kept} != kept:
                raise ValueError(f"Conflicting {key[1]} reports for {key[0]}")
            found[key] = {**kept, "file": path.name}
    return found


GATE_CONFIGS = {"C2.valid_mass": "pilot-valid-mass", "C2.coherence": "profile-evaluate", "C2.family": "pilot-fit", "C3.confounds": "confounds", "C3": "pairs",
                "C2.certainty": "certainty", "C2.utility_gate": "evaluate", "C2.mixture": "mixture", "C7": "power"}


def freeze_status(root, model):
    """What the preregistration files say about this model. The archive may not carry them."""
    for name, state in (("frozen.json", "frozen"), ("frozen_candidate.json", "candidate, not published")):
        path = (root or ROOT)/"prereg"/name
        if path.is_file():
            entries = json.loads(path.read_text())["selections"]["eligibility"].get("models", {})
            entry = entries.get(model, entries.get("exploratory-"+model))
            return f"{state}: {entry['status']}" if entry else f"{state}: model not in the cohort"
    return "no freeze record found"


def decision_table(data, reports, root, output, gates):
    """One row per model. A scope or count is filled only from its own recorded report."""
    roster = parse_data((ROOT/"decisions/USER-2026-12-24-model-roster.yaml").read_bytes())["instructions"]
    core = parse_data((ROOT/"config/scientific-spec.yaml").read_bytes())["coverage"]
    selected = {name.removeprefix("exploratory-"): name for name in core["models"]}
    close, runs, rows = gates["behavior"]["near_indifference_abs_gap_max"], pilots(data), []
    branch = lambda model, gate: reports.get((model, gate), {}).get("branch_taken") or "missing"
    for model in models_in(data, PILOT_SETS | {"profile"}):
        model_id = selected.get(model, model if model in roster["core_six"] else "exploratory-"+model)
        folder = ROOT/"job1-config"/model_id
        if not folder.is_dir():
            folder = ROOT/"job1-config"/"expansion"/model_id
        gate = {g: reports[model, g]["decision"] if (model, g) in reports else "missing" if (folder/(GATE_CONFIGS[g]+".yaml")).is_file() else "no Job 1 config" for g, _ in GATE_STEPS}
        behavior_only = model not in selected and model in (*roster["core_six"], *roster["expansion_behavior_only"])
        row = {"model": model, "role": "primary" if model_id == core["main_primary_candidate"] else
               "core" if model in roster["core_six"] else "secondary" if model in selected else
               "expansion, behavior only" if behavior_only else "expansion, causal if gates pass" if model in roster["expansion_causal_if_gates_pass"] else "not on the roster", **gate}
        row["evidence"] = "; ".join(reports[model, g]["file"] for g, _ in GATE_STEPS if (model, g) in reports)
        row["target_branch"] = branch(model, "C2.utility_gate")
        row["certainty_scope"], row["mixture_scope"] = branch(model, "C2.certainty"), branch(model, "C2.mixture")
        row["pilot_problems"] = len(set(runs[model]["choice"]["problem"])) if model in runs else 0
        row["crossed_close_calls"] = "missing label-swapped pilot"
        if model in runs and ("label-swap", model) in data:
            crossed = subset(crossings(runs[model]["choice"], data["label-swap", model]["choice"]), family="gain", **CANONICAL)
            row["crossed_close_calls"] = f"{int((np.abs(crossed['gaps'].mean(axis=1)) <= close).sum())} of {len(crossed['problem'])}"
        result = attrition(root, model, gates["cell2_filter"]["pair_tail_limit"]) if root else None
        for unit in ("recipients", "donors", "clusters"):
            n = result["stages"][STAGES[3]][unit] if result else None
            row["cell2_"+unit] = "missing" if n is None else n
        row["c7_planned_clusters"] = result["power"]["planned_primary_clusters"] if result and result["power"] else "missing"
        row["freeze_status"] = freeze_status(root, model)
        failed = [g for g in ("C2.valid_mass", "C2.coherence", "C3", "C3.confounds", "C7") if gate[g] == "FAIL"]
        row["scope"] = ("behavior only: failed "+", ".join(failed) if failed
                        else "behavior only: approved roster" if behavior_only else "open")
        missing = list(dict.fromkeys(step for g, step in GATE_STEPS if gate[g] == "missing"))
        if model in runs and ("label-swap", model) not in data:
            missing.insert(0, "label-swapped pilot export, runbook 3.4")
        unplanned = [g for g, state in gate.items() if state == "no Job 1 config"]
        if unplanned and not behavior_only:
            missing.append("no Job 1 config for "+", ".join(unplanned))
        row["next_action"], row["outstanding"] = missing[0] if missing else "none missing", "; ".join(missing[1:])
        rows.append(row)
    with (output/"exploratory-decision-table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


PENDING = {"exploratory-grid-coverage": "profile exports with allocation or belief menus",
           "exploratory-crossed-labels": "label-swap exports for models with an original pilot",
           "exploratory-coherence": "--job1-root with artifacts/job1-profile/MODEL/evaluation/profile.parquet",
           "exploratory-behavior-fit": "--job1-root with artifacts/job1/MODEL/evaluation/utility_gate.json",
           "exploratory-recipient-readiness": "label-swap exports, and --job1-root with artifacts/job1/MODEL/pair-inputs/recipients.json"}


def history_option(value):
    model, _, path = value.partition("=")
    if model.removeprefix("exploratory-") not in SIZES or not path:
        raise argparse.ArgumentTypeError("Use MODEL=FILE with a roster model")
    record = json.loads(Path(path).read_text())
    if record.get("analysis") != "secondary" or record.get("condition") != "joint":
        raise argparse.ArgumentTypeError(f"{path} is not a joint_analysis.py output")
    return model.removeprefix("exploratory-"), Path(path), record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundles", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gate-reports", nargs="*", type=Path, default=[], help="reports/gates directories")
    parser.add_argument("--job1-root", type=Path)
    parser.add_argument("--history", nargs="*", type=history_option, default=[], metavar="MODEL=FILE", help="joint_analysis.py outputs")
    parser.add_argument("--repetitions", type=int, help="Default: bootstrap.descriptive_B in gates.yaml")
    parser.add_argument("--seed", type=int, default=2026120904)
    args = parser.parse_args(argv)
    gates = parse_data((ROOT/"config/gates.yaml").read_bytes())
    close, histories = gates["behavior"]["near_indifference_abs_gap_max"], defaultdict(list)
    for model, _, record in args.history:
        histories[model].append(record)
    data, provenance = load_bundles(args.bundles)
    if not pilots(data):
        parser.error("No verified pilot export found")
    reports = gate_reports(args.gate_reports)
    boot = Bootstrap(args.repetitions or gates["bootstrap"]["descriptive_B"], args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    plt, tables = style(), []
    tables.append(label_mass(plt, boot, data, args.output, gates, reports))
    tables.append(choice_proportions(plt, boot, data, args.output))
    tables.append(order_pair_figure(plt, boot, data, args.output))
    tables.extend(ev_dominance(plt, boot, data, args.output))
    tables.append(presentation_and_size(plt, boot, data, args.output))
    tables.append(logit_gaps(plt, boot, data, args.output, close))
    tables += [t for t in (grid_coverage(plt, boot, data, args.output), crossed_labels(plt, boot, data, args.output, close),
                           coherence(plt, boot, args.job1_root, histories, args.output), behavior_fit(plt, boot, data, args.job1_root, args.output),
                           recipient_readiness(plt, boot, data, args.job1_root, args.output, gates, reports)) if t is not None]
    for table in tables:
        table.write(args.output)
    decision_table(data, reports, args.job1_root, args.output, gates)
    status = {t.stem: {"status": "WRITTEN", **{f"{kind}_sha256": file_hash(args.output/f"{t.stem}.{kind}") for kind in ("csv", "pdf")}} for t in tables}
    status.update({stem: {"status": "PENDING", "needs": needs} for stem, needs in PENDING.items() if stem not in status})
    (args.output/"exploratory-figure-provenance.json").write_text(json.dumps({
        "analysis": "exploratory", "figures": status, "collections": provenance,
        "job1_root": None if args.job1_root is None else str(args.job1_root),
        "histories": [{"model": m, "file": str(p), "sha256": file_hash(p)} for m, p, _ in args.history],
        "pilot_models": len(pilots(data)), "profile_models": len(models_in(data, {"profile"})),
        "intervals": {"method": "percentile bootstrap over problems, shared draws across models", "level": .95,
                      "repetitions": boot.repetitions, "seed": args.seed},
        "ties": "exact logit ties are their own category and never count as decisive",
        "test_split": "never read; any row outside the pilot or profile split is an error",
        "gates_sha256": file_hash(ROOT/"config/gates.yaml"), "script_sha256": file_hash(Path(__file__))}, indent=2)+"\n")
    for stem, entry in sorted(status.items()):
        print(f"{entry['status']:8} {stem}"+(f"  needs {entry['needs']}" if "needs" in entry else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

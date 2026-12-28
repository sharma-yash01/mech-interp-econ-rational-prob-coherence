# Wiring: Operator-run tokenizer check of the D15 joint-history schedule through econ_interp.shared.joint;
# writes a validation record under reports/validation. Loads no model weights and is not a gate.
"""Measure the longest D15 history prefix for every core tokenizer.

    python scripts/check_joint_context.py --profile-export DIR --output reports/validation/NAME.json

Only the last turn of each block is rendered: it contains every earlier turn of that block, so it is
the longest. Histories use the letters each model gave in the independent profile. The longest
blocks are rendered again with every constant letter and the full label check.
"""
import argparse
import gzip
import importlib.metadata
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from econ_interp.shared.config import ModelConfig, load
from econ_interp.shared.config_data import parse_data
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.joint import schedule_from_records
from econ_interp.shared.models.adapters import load_tokenizer, tokenize
from econ_interp.shared.readout.grid import append_answer, maximum_length, prepare
from econ_interp.shared.response_protocol import GRID_PROTOCOL, empty_prefill, prompt_variants

STIMULI, POLICY = "artifacts/stimuli", "config/joint/profile-inference.yaml"


def budget_prompts(root):
    directory = root/STIMULI
    manifest = read_json(directory/"design_manifest.json")
    rows = []
    for name in manifest["prompt_files"]:
        if file_hash(directory/name) != manifest["files"][name]:
            raise ValueError("Stimulus integrity failure: "+name)
        rows += [r for r in read_json(directory/name) if r["split"] == "profile" and r["formal"]["kind"] == "afriat"]
    return [variant for row in rows for variant in prompt_variants(row, GRID_PROTOCOL)]


def build_schedule(prompts, policy):
    settings = {k: v for k, v in policy.items() if k != "schema_version"}
    return schedule_from_records(prompts, "tokenizer-check-only", **settings)


def measured_letters(path, prompts):
    """Modal letter per prompt; ties go to the first allocation in the grid, as in collection."""
    wanted = {p["id"]: p for p in prompts}
    letters = {}
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in wanted:
                prompt = wanted[row["id"]]
                option = row["option_ids"][max(range(len(row["probabilities"])), key=row["probabilities"].__getitem__)]
                letters[row["id"]] = prompt["labels"][prompt["label_options"].index(option)]
    if letters.keys() != wanted.keys():
        raise ValueError(f"Profile export covers {len(letters)} of {len(wanted)} budget prompts")
    return letters


def longest_prefix(tokenizer, config, rows, answers, *, check_labels=False):
    """Token count of a block's last turn. The label check is slow and does not change the count."""
    history = []
    for row, answer in zip(rows[:-1], answers):
        history = append_answer(history, row, answer)
    if check_labels:
        return maximum_length(*prepare(tokenizer, rows[-1], config, history=history))
    row = {**rows[-1], "labels": []}
    return len(tokenize(tokenizer, row, config, assistant_prefill=empty_prefill(row), history=history)["input_ids"])


def measure(tokenizer, config, prompts, schedule, letters, constant_blocks=8):
    by_id = {p["id"]: p for p in prompts}
    blocks = [[by_id[i] for i in s["prompt_ids"]] for s in schedule["sequences"]]
    lengths = [longest_prefix(tokenizer, config, rows, [letters[r["id"]] for r in rows]) for rows in blocks]
    longest = sorted(range(len(blocks)), key=lambda i: -lengths[i])[:constant_blocks]
    constant = max(longest_prefix(tokenizer, config, blocks[i], [letter]*len(blocks[i]), check_labels=True)
                   for i in longest for letter in blocks[i][0]["labels"])
    arms = {arm: max(n for n, rows in zip(lengths, blocks) if rows[0]["payout_arm"] == arm)
            for arm in sorted({rows[0]["payout_arm"] for rows in blocks})}
    return {"blocks": len(blocks), "turns": sum(map(len, blocks)), "maximum_tokens_measured_letters": max(lengths),
            "maximum_tokens_constant_letters": constant, "maximum_tokens": max(*lengths, constant),
            "maximum_tokens_by_arm": arms}


def check_model(task):
    root, name, export = task
    path = root/f"config/models/{name}.yaml"
    config = load(path, ModelConfig)
    prompts = budget_prompts(root)
    schedule = build_schedule(prompts, parse_data((root/POLICY).read_bytes()))
    source = export/f"exploratory-profile-{name}.jsonl.gz"
    result = measure(load_tokenizer(config), config, prompts, schedule, measured_letters(source, prompts))
    limit = schedule["maximum_context_tokens"]
    return name, {**result, "tokenizer_revision": config.tokenizer_revision, "model_config_sha256": file_hash(path),
                  "profile_export_sha256": file_hash(source), "schedule_sha256": digest(schedule),
                  "headroom_tokens": limit-result["maximum_tokens"], "within_cap": result["maximum_tokens"] <= limit}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile-export", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    policy = parse_data((ROOT/POLICY).read_bytes())
    coverage = parse_data((ROOT/"config/scientific-spec.yaml").read_bytes())["coverage"]
    roster = parse_data((ROOT/coverage["original_behavior_roster_source"]).read_bytes())
    models = [model["id"] for model in roster["models"]]
    with ProcessPoolExecutor(args.workers) as pool:
        results = dict(pool.map(check_model, [(ROOT, name, args.profile_export.resolve()) for name in models]))
    passed = all(r["within_cap"] for r in results.values())
    write_json(args.output, {
        "schema_version": 1, "kind": "d15_joint_context_validation", "status": "PASS" if passed else "FAIL",
        "scientific_gate_evidence": False, "model_weights_loaded": False,
        "authority": "decisions/USER-2026-12-24-v2.6-implementation.yaml",
        "maximum_context_tokens": policy["maximum_context_tokens"], "block_turns": policy["profile_afriat_block_turns"],
        "maximum_tokens": max(r["maximum_tokens"] for r in results.values()),
        "method": "last_turn_of_every_block_with_measured_letters_then_every_constant_letter_on_the_longest_blocks",
        "stimuli_manifest_sha256": file_hash(ROOT/STIMULI/"design_manifest.json"), "policy_sha256": file_hash(ROOT/POLICY),
        "packages": {n: importlib.metadata.version(n) for n in ("transformers", "tokenizers")}, "models": results})
    for name, r in results.items():
        print(f"{name:28} max {r['maximum_tokens']:5d} of {policy['maximum_context_tokens']}  blocks {r['blocks']}  {'ok' if r['within_cap'] else 'TOO LONG'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

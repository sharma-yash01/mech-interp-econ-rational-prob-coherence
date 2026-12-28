# Wiring: Validates saved score/CE/choice joins before CPU behavior fitting; refuses protected
# test outcomes. Called by econ_interp.stage0.joint_analysis, econ_interp.stage0.runner.
"""Validated joins from completed collection artifacts; test outcomes refused."""
from pathlib import Path
import numpy as np
from econ_interp.shared.io import read_json, read_parquet, file_hash, digest
from econ_interp.shared.guards import Blocked


def join(stimuli_dir, score_dir, split_manifest=None, *, allowed_splits=None):
    stimuli_dir, score_dir = Path(stimuli_dir), Path(score_dir)
    manifest = read_json(stimuli_dir/"design_manifest.json")
    for name, expected in manifest["files"].items():
        if file_hash(stimuli_dir/name) != expected:
            raise Blocked("Stimulus input checksum mismatch")
    prompts = {p["id"]: p for name in manifest["prompt_files"] for p in read_json(stimuli_dir/name)}
    completion = read_json(score_dir/"complete.json")
    if completion.get("condition", "independent") != "independent":
        raise Blocked("Primary behavior join refuses joint histories; use explicit secondary analysis")
    if completion["status"] != "PASS":
        raise Blocked("Behavior collection is incomplete")
    identity = read_json(score_dir/"records/identity.json")
    if digest(identity["inputs"]) != identity["hash"] or completion["identity"] != identity["hash"]:
        raise Blocked("Collection identity checksum mismatch")
    bound_manifest = identity["inputs"].get("stimuli_manifest")
    if bound_manifest is not None and bound_manifest != digest(manifest):
        raise Blocked("Collection identity binds a different stimulus manifest")
    protocol=identity["inputs"]["run"].get("response_protocol","legacy")
    if protocol!="legacy":
        from econ_interp.shared.response_protocol import ASSISTANT_PROTOCOLS, prompt_variants
        if protocol not in ASSISTANT_PROTOCOLS or identity["inputs"].get("response_protocol",{}).get("name")!=protocol:
            raise Blocked("Missing/unknown response protocol provenance")
        derived={}
        for p in prompts.values():
            split=p["split"]
            if split=="unassigned" and split_manifest is not None:
                split=split_manifest["assignments"].get(p["problem_id"],split)
            variants=prompt_variants({**p,"split":split},protocol) if split in {"pilot","profile","train","validation"} else [p]
            for revised in variants:
                derived[revised["id"]]=revised
        prompts=derived
    rows = []
    identities = set()
    if allowed_splits is not None:
        from pyarrow.parquet import ParquetFile

        assignments = (split_manifest or {}).get("assignments", {})
        permitted = {p["id"] for p in prompts.values()
                     if assignments.get(p["problem_id"], p["split"]) in allowed_splits}
        for name in completion["results_sha256"]:
            for batch in ParquetFile(score_dir/name).iter_batches(columns=["id"]):
                if not set(batch.column(0).to_pylist()) <= permitted:
                    raise Blocked("Score IDs include a protected or unexpected split")
    for name, expected in completion["results_sha256"].items():
        if file_hash(score_dir/name) != expected:
            raise Blocked("Score checksum mismatch")
        for score in read_parquet(score_dir/name):
            if allowed_splits is not None and score["split"] not in allowed_splits:
                raise Blocked("Score row uses a protected or unexpected split")
            if score["id"] in identities:
                raise Blocked("Duplicate scored prompt")
            identities.add(score["id"])
            if score["id"] not in prompts:
                raise Blocked("Scored prompt does not match the source/response protocol")
            p = prompts[score["id"]]
            if protocol!="legacy" and score.get("prompt")!=p:
                raise Blocked("Stored response protocol prompt differs from reconstructed source")
            if p["problem_id"] != score["problem_id"] or p["ledger_id"] != score["ledger_id"]:
                raise Blocked("Score/parameter ledger join mismatch")
            split = score["split"]
            if split not in {"pilot", "train", "validation", "profile"}:
                raise Blocked("Stage 0 analysis refuses test/unassigned/fixture outcomes")
            if split in {"train", "validation"}:
                if split_manifest is None or split_manifest["assignments"].get(p["problem_id"]) != split:
                    raise Blocked("Train/validation analysis requires the authoritative split manifest")
            elif p["split"] != split:
                raise Blocked("Prompt split disagrees with score split")
            rows.append({**p, "split": split, "readout": score["readout"],
                         "model_revision": score["model_revision"]})
    if len({r["model_revision"] for r in rows}) != 1:
        raise Blocked("A behavioral analysis must contain exactly one model revision")
    if len(rows) != completion["prompt_count"]:
        raise Blocked("Completion count does not match score tables")
    phase = identity["inputs"]["run"]["phase"]
    phases = {"pilot-inference": {"pilot"}, "profile-inference": {"profile"}, "train-validation-inference": {"train", "validation"}}
    def assigned(p):
        if p["split"] == "unassigned" and split_manifest is not None:
            return split_manifest["assignments"].get(p["problem_id"])
        return p["split"]
    expected_ids = {p["id"] for p in prompts.values() if assigned(p) in phases[phase]}
    if identities != expected_ids:
        raise Blocked("Collection is missing or contains unexpected eligible prompts")
    return rows


def binary(rows, cluster_map, exclusions):
    result = []
    for row in rows:
        if row["id"] in exclusions or row["formal"]["kind"] != "choice" or len(row["formal"]["options"]) != 2:
            continue
        if row["split"] not in {"pilot", "train", "validation"}:
            continue
        roles = row["label_roles"]
        ia, ib = roles.index("a"), roles.index("b")
        probabilities = row["readout"]["conditional_probabilities"]
        if len(probabilities) != 2 or not np.isclose(sum(probabilities), 1):
            raise ValueError("Binary probability vector is invalid")
        if row["problem_id"] not in cluster_map:
            raise ValueError("Every fitted problem needs a declared connected-component cluster")
        result.append({"id": row["id"], "problem_id": row["problem_id"],
                       "cluster_id": cluster_map[row["problem_id"]], "split": row["split"],
                       "family": row["family"], "item_index": row["item_index"], "template": row["template"], "frame": row["frame"],
                       "a": row["formal"]["options"][ia], "b": row["formal"]["options"][ib],
                       "a_first_sign": 1 if row["listing_order"][0] == "a" else -1,
                       "a_label_sign": 1 if row["labels"][ia] == min(row["labels"]) else -1,
                       "b_type": "sure" if len(row["formal"]["options"][ib]["outcomes"]) == 1 else "risky",
                       "observed_probability": float(probabilities[ia]),
                       "observed_gap": float(row["readout"]["label_logits"][ia]-row["readout"]["label_logits"][ib]),
                       "valid_label_mass": row["readout"]["valid_label_mass"]})
    if not result:
        raise ValueError("No eligible binary observations")
    return result


def require_crossed(rows):
    """Every binary item appears once in all four order-by-label versions."""
    versions = {}
    for r in rows:
        key = (r["problem_id"], r["item_index"], r["template"], r["frame"])
        versions.setdefault(key, []).append((r["a_first_sign"], r["a_label_sign"]))
    expected = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    if any(sorted(v) != expected for v in versions.values()):
        raise Blocked("Fits require both label assignments in both listing orders for every item")
    return rows

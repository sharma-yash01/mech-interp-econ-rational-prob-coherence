# Wiring: Creates and validates problem-level split manifests for Step 1b and later collection
# eligibility checks. Called by y1.collection, y1.stage0.
"""Split construction belongs to Step 1b; consumers validate its manifest now."""
from collections import Counter
from y1.io import digest


def validate_manifest(manifest, problem_ids, expected_counts):
    assignments=manifest["assignments"]
    if set(assignments)!=set(problem_ids) or dict(Counter(assignments.values()))!=expected_counts:
        raise ValueError("Split identities/counts do not match the study")
    if manifest["sha256"]!=digest(assignments):
        raise ValueError("Corrupt split manifest")


def components(problem_ids, pairs):
    parent={p:p for p in problem_ids}
    def find(p):
        while parent[p]!=p:
            parent[p]=parent[parent[p]]; p=parent[p]
        return p
    for a,b in pairs:
        ra,rb=find(a),find(b)
        parent[max(ra,rb)]=min(ra,rb)
    return {p:find(p) for p in parent}


def make_manifest(problems, gates, seed):
    """Stage 1b bookkeeping only; never consumes outcomes or activations."""
    import numpy as np
    counts = gates["stimuli"]["splits"]
    if len(problems) != sum(counts.values()) or len({p["id"] for p in problems}) != len(problems):
        raise ValueError("Split construction requires every unique confirmatory base problem")
    if any(p["family"] != "gain" or p["split"] != "unassigned" for p in problems):
        raise ValueError("Only unassigned confirmatory gain problems may be split")
    by_type = {}
    for p in problems:
        by_type.setdefault(p["relations"]["b_type"], []).append(p["id"])
    if set(by_type) != {"sure", "risky"} or len(by_type["sure"]) != len(by_type["risky"]):
        raise ValueError("Confirmatory base design must be balanced by B type")
    rng = np.random.default_rng(seed)
    assignments = {}
    for b_type, ids in sorted(by_type.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        cursor = 0
        for split, count in counts.items():
            if count % 2:
                raise ValueError("Split counts do not permit exact B-type balance")
            for problem_id in ids[cursor:cursor+count//2]:
                assignments[problem_id] = split
            cursor += count//2
    manifest = {"assignments": assignments, "sha256": digest(assignments), "seed": seed,
                "input_sha256": digest(problems), "method": "seeded_B_type_stratified"}
    validate_manifest(manifest, [p["id"] for p in problems], counts)
    return manifest

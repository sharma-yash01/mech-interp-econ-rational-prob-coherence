"""Validation only; split construction remains in Stage 0."""
from collections import Counter
from econ_interp.shared.io import digest

def validate_manifest(manifest, problem_ids, expected_counts):
    assignments=manifest["assignments"]
    if set(assignments)!=set(problem_ids) or dict(Counter(assignments.values()))!=expected_counts:
        raise ValueError("Split identities/counts do not match the study")
    if manifest["sha256"]!=digest(assignments):
        raise ValueError("Corrupt split manifest")


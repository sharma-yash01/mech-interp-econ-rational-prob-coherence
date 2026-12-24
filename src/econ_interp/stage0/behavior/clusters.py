"""Produce the cluster map used by Step 02 fits from formal dependencies."""
from pathlib import Path

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_interp.shared.reports.review import current_run
from econ_interp.stage0.profile.acceptance import contained, load_design
from econ_interp.stage0.stimuli.splits import components


def build(root, config, gates):
    from econ_interp.stage0.runner import exact

    root = Path(root).resolve()
    exact(config, "stimuli split_manifest dependency_links output")
    context = current_run()
    fixture = bool(context and context["fixture"])
    output = contained(root, config["output"])
    if fixture and not output.is_relative_to(root/"reports/fixtures"):
        raise Blocked("Cluster fixture output must be isolated")
    manifest_path, design, verified = load_design(root, Path(config["stimuli"])/"design_manifest.json", fixture=fixture)
    split_path = contained(root, config["split_manifest"]) if config["split_manifest"] is not None else None
    assignments = {}
    if split_path:
        splits = read_json(split_path)
        assignments = splits["assignments"]
        if splits["sha256"] != digest(assignments):
            raise Blocked("Split assignment checksum mismatch")

    eligible = {}
    declared_units = {}
    edges = []
    for name in design["prompt_files"]:
        for row in read_json(verified[name]):
            problem, source_split = row["problem_id"], row["split"]
            if fixture and source_split != "fixture":
                raise Blocked("Cluster fixture requires fixture-only source rows")
            if source_split == "unassigned" and problem not in assignments:
                raise Blocked("Missing split assignment for eligible stimulus")
            split = assignments.get(problem, source_split)
            if source_split not in {"fixture", "unassigned", split}:
                raise Blocked("Declared split conflicts with the recorded assignment")
            if split not in ({"fixture", "pilot", "train", "validation"} if fixture else {"pilot", "train", "validation"}):
                continue
            if eligible.setdefault(problem, split) != split:
                raise Blocked("Problem variants cross splits")
            for field in ("matched_set_id", "dependency_cluster_id"):
                if row.get(field) is not None:
                    pair = (declared_units.setdefault((field, row[field]), problem), problem)
                    if pair[0] != pair[1]:
                        edges.append(pair)
    if not eligible:
        raise Blocked("No eligible problem identities for clustering")

    link_path = contained(root, config["dependency_links"])
    links = read_json(link_path)
    if not isinstance(links, list) or any(not isinstance(edge, list) or len(edge) != 2 for edge in links):
        raise ValueError("Dependency links must list pairs of problem IDs")
    for a, b in [*edges, *links]:
        if a not in eligible or b not in eligible:
            raise Blocked("Dependency link has a missing or ineligible endpoint")
        if eligible[a] != eligible[b]:
            raise Blocked("Dependency link crosses splits")
    clusters = components(sorted(eligible), [*edges, *links])
    inputs = {"stimuli": file_hash(manifest_path), "dependency_links": file_hash(link_path),
              "split_manifest": file_hash(split_path) if split_path else None}
    write_json(output, clusters)
    write_json(output.with_suffix(".inputs.json"), {"fixture": fixture, "inputs_sha256": inputs,
                                                     "cluster_map_sha256": digest(clusters)})
    return {"status": "FIXTURE_COMPLETE" if fixture else "CLUSTERS_WRITTEN",
            "cluster_count": len(set(clusters.values())), "problem_count": len(clusters), "inputs_sha256": inputs}

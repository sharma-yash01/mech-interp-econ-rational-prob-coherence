# Wiring: Builds the label-swapped supplement from accepted stimuli for collection and
# econ_interp.stage0.runner.observations. Called by scripts/step01c_label_swap.py.
"""Second label assignment for every two-option choice prompt.

The original stimuli always give option `a` the label A (or 1). This supplement
gives `a` the other label and changes nothing else: same option text, listing
order, instruction and spans. It has its own manifest, so the original prompt
IDs and finished collections keep their identities.
"""
from pathlib import Path
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json


def swap_labels(row):
    if (row["formal"]["kind"] != "choice" or len(row["labels"]) != 2 or len(set(row["labels"])) != 2
            or row.get("label_assignment") or row.get("source_prompt_id")):
        raise ValueError("Label swap needs an original two-option choice prompt")
    body, labels = row["body"], row["labels"][::-1]
    for role, old, new in zip(row["label_roles"], row["labels"], labels):
        start = row["spans"][role]["line"][0]
        if not body.startswith(f"Option {old}:", start):
            raise ValueError("Recorded option span does not start with its label")
        at = start+len("Option ")
        body = body[:at]+new+body[at+len(old):]
    if len(body) != len(row["body"]):
        raise ValueError("Label swap must preserve every character position")
    swapped = {**row, "body": body, "labels": labels, "label_assignment": "swapped",
               "unswapped_prompt_id": row["id"]}
    swapped.pop("id")
    prefix = "exploratory-" if row["analysis"] == "exploratory" else ""
    return {"id": prefix+digest(swapped), **swapped}


def expected_rows(source, manifest):
    if manifest.get("label_assignment"):
        raise Blocked("Build the supplement from the original stimuli")
    for name, expected in manifest["files"].items():
        if file_hash(source/name) != expected:
            raise Blocked("Stimulus input checksum mismatch")
    # Exploratory decoy menus have three labels and need a rotation, not a swap.
    rows = [swap_labels(r) for name in manifest["prompt_files"] for r in read_json(source/name)
            if r["formal"]["kind"] == "choice" and (r["analysis"] == "primary"
                or (manifest.get("supplement_kind") == "close_call_repair" and r.get("d68_original_sure")
                    and r["analysis"] == "secondary" and r["split"] == "test"))]
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise Blocked("Label-swapped prompts must be nonempty and unique")
    return rows


def build(source, output):
    source, output = Path(source), Path(output)
    manifest = read_json(source/"design_manifest.json")
    rows = expected_rows(source, manifest)
    if (output/"design_manifest.json").exists():
        raise Blocked(f"Refusing to replace an existing supplement: {output}")
    write_json(output/"prompts.json", rows)
    result = {"purpose": manifest["purpose"], "label_assignment": "swapped",
              "source_design_sha256": file_hash(source/"design_manifest.json"),
              "files": {"prompts.json": file_hash(output/"prompts.json")}, "prompt_files": ["prompts.json"],
              "problems": len({r["problem_id"] for r in rows}), "prompts": len(rows)}
    write_json(output/"design_manifest.json", result)
    return result


def verify_supplement(original, supplement):
    """The swapped half must be derived from exactly the original half."""
    manifest = read_json(Path(supplement)/"design_manifest.json")
    if (manifest.get("label_assignment") != "swapped"
            or manifest.get("source_design_sha256") != file_hash(Path(original)/"design_manifest.json")):
        raise Blocked("Swapped stimuli do not belong to the configured original stimuli")

    original, supplement = Path(original), Path(supplement)
    if manifest.get("prompt_files") != ["prompts.json"] or set(manifest.get("files", {})) != {"prompts.json"}:
        raise Blocked("Invalid label-swapped stimulus inventory")
    prompts = supplement/"prompts.json"
    if file_hash(prompts) != manifest["files"]["prompts.json"]:
        raise Blocked("Label-swapped stimulus checksum mismatch")
    expected = expected_rows(original, read_json(original/"design_manifest.json"))
    if read_json(prompts) != expected:
        raise Blocked("Label-swapped stimuli differ from the complete deterministic crossing")

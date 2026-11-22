"""Access boundary for the externally supplied scorer; never a replacement."""
from pathlib import Path
import importlib.util
import re
from y1.guards import Blocked
from y1.io import file_hash, read_json


def verify(root):
    root=Path(root)
    path=root/"src/y1/profile/andrews_scorers.py"
    provenance=root/"config/scorer_provenance.json"
    if not path.is_file() or not provenance.is_file():
        raise Blocked("Stage 0 requires the original andrews_scorers.py and source provenance")
    meta=read_json(provenance)
    if not re.fullmatch(r"[a-f0-9]{40}",meta.get("source_commit","")) or meta.get("sha256")!=file_hash(path):
        raise Blocked("Scorer source commit/checksum is missing or invalid")
    if path.stat().st_mode & 0o222:
        raise Blocked("Vendored scorer must be read-only")
    tests=meta.get("synthetic_test_report")
    if not tests or not (root/tests).is_file():
        raise Blocked("Scorer-supplied synthetic-agent test report is required")
    report=read_json(root/tests)
    if report.get("status")!="PASS" or report.get("scorer_sha256")!=meta["sha256"]:
        raise Blocked("Scorer synthetic checks have not passed for this file")
    return meta


def load(root):
    verify(root)
    spec=importlib.util.spec_from_file_location("y1_vendor_scorer",Path(root)/"src/y1/profile/andrews_scorers.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def install(root, config):
    """Copy a user-supplied original verbatim, without running its code/tests."""
    from y1.io import atomic_bytes, write_json
    import subprocess
    expected = {"source_path", "source_commit", "expected_sha256", "synthetic_test_report"}
    if set(config) != expected:
        raise ValueError("Scorer import requires source, commit, checksum and supplied test report")
    source = Path(config["source_path"]).resolve()
    if not source.is_file() or file_hash(source) != config["expected_sha256"]:
        raise Blocked("Original scorer file is missing or its checksum differs")
    if not re.fullmatch(r"[a-f0-9]{40}", config["source_commit"]):
        raise ValueError("A real source commit is required")
    repository = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=source.parent, text=True).strip())
    relative = str(source.relative_to(repository))
    committed = subprocess.check_output(["git", "show", f"{config['source_commit']}:{relative}"], cwd=repository)
    if committed != source.read_bytes():
        raise Blocked("Scorer differs from the claimed source commit")
    destination = Path(root)/"src/y1/profile/andrews_scorers.py"
    if destination.exists() and file_hash(destination) != config["expected_sha256"]:
        raise Blocked("Refusing to replace a different vendored scorer")
    if not destination.exists():
        atomic_bytes(destination, committed)
    destination.chmod(0o444)
    write_json(Path(root)/"config/scorer_provenance.json", {
        "source_commit": config["source_commit"], "sha256": config["expected_sha256"],
        "source_path": str(source), "synthetic_test_report": config["synthetic_test_report"]})
    return {"status": "VENDORED_NOT_TESTED", "sha256": config["expected_sha256"]}

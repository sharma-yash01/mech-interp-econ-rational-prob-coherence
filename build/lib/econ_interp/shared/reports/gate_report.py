# Wiring: Validates and writes gate/checkpoint reports consumed by Stage 0 guards, human review
# and freeze. Called by econ_interp.cli, econ_interp.stage0.freeze, among other consumers.
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from econ_interp.shared.config import Strict
from econ_interp.shared.io import git_revision, write_json


class GateReport(Strict):
    gate_id: str
    step: int
    model: str | None
    analysis: Literal["primary", "secondary", "exploratory"]
    inputs_sha256: str
    statistic: float | None
    ci95: tuple[float, float] | None
    threshold: dict
    permuted_p95: float | None
    decision: Literal["PASS", "FAIL", "BETWEEN", "UNRESOLVED"]
    branch_taken: str
    timestamp: str
    git_commit: str | None


def unresolved(root, gate_id, reason, inputs_sha256):
    report = GateReport(gate_id=gate_id, step=0, model=None, analysis="primary",
        inputs_sha256=inputs_sha256, statistic=None, ci95=None, threshold={}, permuted_p95=None,
        decision="UNRESOLVED", branch_taken=reason, timestamp=datetime.now(timezone.utc).isoformat(), git_commit=git_revision(root))
    write_json(Path(root)/"reports/gates"/(gate_id+".json"), report.model_dump())
    return report

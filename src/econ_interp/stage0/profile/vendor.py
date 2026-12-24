# Wiring: Exposes study-owned scorer capability/provenance to config and Stage 0; the historical
# plans template is not a runtime dependency. Called by econ_interp.shared.config, econ_interp.stage0.profile.adapter, among
# other consumers.
"""Compatibility entrypoint for study-owned scorer capability/provenance discovery.

The November 19 amendment retires the unavailable-original requirement. No
module in plans/ is imported, copied or executed by the experimentation package.
"""
from pathlib import Path
import importlib.metadata
from econ_interp.shared.io import digest, file_hash
from econ_interp.shared.guards import Blocked


def verify(root=None):
    from econ_interp.stage0.profile import scorers
    from econ_interp.shared.paths import package_root
    from econ_interp.shared.config_data import parse_data
    source = Path(scorers.__file__).parent
    members = {name: file_hash(source/name) for name in
               ("scorers.py", "menu_feasibility.py", "menu_statistics.py", "option_a.py", "adapter.py", "datasets.py")}
    base = Path(root) if root is not None else package_root()
    spec = base/"config/scientific-spec.yaml"
    if not spec.is_file():
        spec = package_root()/"config/scientific-spec.yaml"
    settings = parse_data(spec.read_bytes())["profile"].get("option_a_numerics")
    return {"implementation":"study_owned", "version":scorers.VERSION,
            "sha256":digest({"members": members, "option_a_numerics": settings}),
            "members": members,
            "scipy_version":importlib.metadata.version("scipy"),
            "capabilities":{name:"available" for name in
                ("garp","ccei","seu","sarseu","objective_eu","dutch_book","mpi","ordering_mixture",
                 "menu_seu","menu_objective_eu","objective_dominance","seu_dominance","dutch_book_interval")},
            "validation":"software tests and design-specific power evidence are separate",
            "template_runtime_dependency":False,
            "template_reference_sha256":"e2234d403b430f290564422164f61e8763262e33c894ef9fdba3c5e8798ce5e5",
            "source_references":["https://arxiv.org/html/2608.05015v1",
                "https://eml.berkeley.edu/~fechenique/published/seu.pdf",
                "https://www.journals.uchicago.edu/doi/10.1086/665011"]}


def load(root=None):
    from econ_interp.stage0.profile import scorers
    return scorers


def install(root, config):
    raise Blocked("Vendor import is retired; use the versioned study-owned scorer and explicit bindings")

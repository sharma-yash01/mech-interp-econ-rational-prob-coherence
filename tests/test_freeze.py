# Wiring: Exercises econ_interp.shared.guards, econ_interp.shared.io, econ_interp.shared.config via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
from pathlib import Path
import tempfile
import unittest
from econ_interp.shared.guards import Blocked,decision,eligible,frozen,archive_permission
from econ_interp.shared.io import write_json,file_hash,digest,RecordStore
from econ_interp.shared.config import load,StimuliConfig,validate_gates
from econ_interp.stage0.stimuli.splits import components,validate_manifest


class Protections(unittest.TestCase):
    def test_test_split_blocked_before_execution(self):
        for phase in ["pilot-inference","profile-inference","train-validation-inference"]:
            with self.assertRaises(Blocked):list(eligible([dict(id="x",problem_id="p",split="test")],phase))

    def test_unsigned_approval_and_changed_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); (root/"decisions").mkdir()
            (root/"decisions/HUMAN-2.yaml").write_text("gate_id: HUMAN-2\ndecision: APPROVE\n")
            with self.assertRaises(Blocked):decision(root,"HUMAN-2")
            (root/"config").mkdir(); gates=root/"config/gates.yaml"; gates.write_text("version: test\n")
            write_json(root/"prereg/frozen.json",{"files":{"config/gates.yaml":file_hash(gates)}})
            self.assertTrue(frozen(root)); gates.write_text("changed")
            with self.assertRaises(Blocked):frozen(root)

    def test_fixture_cannot_authorize_study_archive(self):
        with self.assertRaises(Blocked):archive_permission(".",[{"split":"test"}],fixture=True)
        with tempfile.TemporaryDirectory() as d:
            archive_permission(d, [{"split": "train", "family": "gain"}])
            with self.assertRaises(Blocked):
                archive_permission(d, [{"split": "test", "family": "gain"}])

    def test_internal_proposal_remains_bound_without_authoring_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            workspace=Path(directory)
            root=workspace/"package"
            proposal=root/"config/contracts/proposal.md"
            proposal.parent.mkdir(parents=True)
            proposal.write_text("Reviewed proposal\n")
            gates=root/"config/gates.yaml"
            gates.parent.mkdir(parents=True,exist_ok=True)
            gates.write_text("version: fixture\n")
            sources=root/"config/source_manifest.json"
            write_json(sources,{"config/contracts/proposal.md":{
                "sha256":file_hash(proposal),"origin":"../context/proposal.md",
                "origin_sha256":file_hash(proposal)}})
            write_json(root/"prereg/frozen.json",{"files":{
                "config/gates.yaml":file_hash(gates),
                "config/source_manifest.json":file_hash(sources)}})
            self.assertTrue(frozen(root))
            self.assertFalse((root/"context").exists())
            origin=workspace/'context/proposal.md'
            origin.parent.mkdir()
            origin.write_text('Unrelated external authoring checkout')
            self.assertTrue(frozen(root))
            proposal.write_text("Changed proposal\n")
            with self.assertRaisesRegex(Blocked,"Source snapshot changed"):
                frozen(root)
            proposal.unlink()
            with self.assertRaisesRegex(Blocked,"Required study source is unavailable"):
                frozen(root)

    def test_external_source_paths_are_rejected(self):
        from econ_interp.shared.guards import verify_sources
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'package'
            external=Path(d)/'external.md'; external.write_text('fixture')
            write_json(root/'config/source_manifest.json',{'../external.md':{'sha256':file_hash(external)}})
            with self.assertRaisesRegex(Blocked,'inside the standalone package'):
                verify_sources(root)

    def test_resume_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            store=RecordStore(d,{"model":"a","inputs":"b"})
            store.put("p",{"value":1}); store.put("p",{"value":1})
            self.assertEqual(store.get("p"),{"value":1})
            with self.assertRaises(ValueError):store.put("p",{"value":2})
            with self.assertRaises(ValueError):RecordStore(d,{"model":"other"})
            store.path("p").write_text('{"id":"p","sha256":"wrong","record":{}}')
            with self.assertRaises(ValueError):store.get("p")

    def test_real_config_is_resolved_and_missing_design_still_fails(self):
        root=Path(__file__).parents[1]
        resolved=load(root/"config/stimuli.yaml",StimuliConfig)
        self.assertEqual(resolved.purpose,'study')
        missing=resolved.model_dump();missing['families']=[]
        with self.assertRaises(ValueError):StimuliConfig.model_validate(missing)
        import yaml
        gates=yaml.safe_load((root/"config/gates.yaml").read_text())
        validate_gates(gates,root/"config/gates.schema.json")
        gates["invented"]=3
        with self.assertRaises(ValueError):validate_gates(gates,root/"config/gates.schema.json")

    def test_cluster_links_and_manifest(self):
        c=components(["a","b","c","d"],[("a","b"),("b","c")])
        self.assertEqual(c["a"],c["c"]);self.assertNotEqual(c["a"],c["d"])
        a={"a":"train","b":"test"}
        validate_manifest({"assignments":a,"sha256":digest(a)},a,{"train":1,"test":1})
        with self.assertRaises(ValueError):validate_manifest({"assignments":a,"sha256":"wrong"},a,{"train":1,"test":1})

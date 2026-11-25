import unittest
from pathlib import Path
import tempfile
import tarfile
from y1.release import bundle,verify_bundle
from y1.guards import verify_sources


class Release(unittest.TestCase):
    def test_portable_allowlist_and_external_contracts(self):
        root=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            archive=Path(d)/'release.tar.gz'; bundle(root,archive)
            with tarfile.open(archive) as tar:
                names=tar.getnames()
                self.assertTrue(any('y1-mechanistic-analysis/src/' in n for n in names))
                self.assertFalse(any('andrews_scorers.py' in n or '/.git/' in n or '/artifacts/' in n or '/.aws/' in n for n in names))
                tar.extractall(Path(d)/'unpacked',filter='data')
            self.assertEqual(verify_bundle(Path(d)/'unpacked')['status'],'INTEGRITY_VERIFIED')
            verify_sources(Path(d)/'unpacked'/root.name)
            (Path(d)/'unpacked'/'context/proposal.md').write_text('corrupt')
            with self.assertRaises(ValueError): verify_bundle(Path(d)/'unpacked')

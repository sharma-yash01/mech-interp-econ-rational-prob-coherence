# Wiring: Exercises econ_interp.shared.release, econ_interp.shared.guards, econ_interp.shared.io via scripts/validate_local.py and unittest
# discovery; checks this part of the experiment before target acceptance.
import shutil
import platform
import subprocess
import sys
import unittest
from pathlib import Path
import tempfile
import tarfile
from econ_interp.shared.release import bundle,verify_bundle
from econ_interp.shared.guards import Blocked,verify_sources
from econ_interp.shared.io import digest,file_hash,write_json
from econ_interp.shared.config import load,StimuliConfig

ROOT=Path(__file__).resolve().parents[1]


class Release(unittest.TestCase):
    def test_standalone_source_bundle_imports_without_siblings(self):
        with tempfile.TemporaryDirectory() as d:
            archive=Path(d)/'release.tar.gz'; bundle(ROOT,archive,include_stimuli=False)
            unpacked=Path(d)/'unpacked'
            with tarfile.open(archive) as tar:
                names=tar.getnames()
                self.assertEqual({n.split('/')[0] for n in names},{ROOT.name})
                self.assertIn(ROOT.name+'/src/econ_mechanistic/shared/path_patching.py',names)
                self.assertFalse(any('/.git/' in n or '/artifacts/' in n or '/.aws/' in n for n in names))
                tar.extractall(unpacked,filter='data')
            root=unpacked/ROOT.name
            self.assertEqual(verify_bundle(root)['status'],'INTEGRITY_VERIFIED')
            verify_sources(root)
            # -I ignores inherited PYTHONPATH and the working directory.
            code='''import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()/'src'))
import econ_mechanistic.shared.path_patching as module
from econ_interp.shared.guards import Blocked,verify_sources
from econ_interp.shared.io import source_hash
assert Path(module.__file__).is_relative_to(Path.cwd())
verify_sources(Path.cwd())
print(source_hash())
'''
            def run():
                command=[sys.executable,'-I','-c',code]
                if platform.system()=='Darwin':
                    command=['arch','-'+platform.machine(),*command]
                result=subprocess.run(command,cwd=root,capture_output=True,text=True)
                self.assertEqual(result.returncode,0,result.stderr)
                return result.stdout.strip()
            before=run()
            module=root/'src/econ_mechanistic/shared/path_patching.py'
            module.write_text(module.read_text()+'\n# altered source\n')
            self.assertNotEqual(before,run())
            with self.assertRaises(ValueError):verify_bundle(root)
            (root/'config/contracts/proposal.md').write_text('corrupt')
            with self.assertRaisesRegex(Blocked,'Source snapshot changed'):verify_sources(root)

    def test_production_bundle_includes_only_verified_stimuli(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'package'; root.mkdir()
            shutil.copytree(ROOT/'config',root/'config')
            for name in ('PLAN.md','STAGE0_IMPLEMENTATION.md','AGENTS.md'):
                shutil.copyfile(ROOT/name,root/name)
            stimuli=root/'artifacts/stimuli'; stimuli.mkdir(parents=True)
            write_json(stimuli/'construction_acceptance.json',{'status':'PASS'})
            write_json(stimuli/'prompts.json',{'fixture':'packaging only'})
            write_json(stimuli/'design_manifest.json',{'purpose':'study',
                'config_sha256':digest(load(root/'config/stimuli.yaml',StimuliConfig).model_dump()),
                'prompt_files':['prompts.json'],
                'files':{p.name:file_hash(p) for p in stimuli.iterdir()}})
            (stimuli/'unlisted-secret.txt').write_text('must not ship')
            archive=Path(d)/'release.tar.gz'
            bundle(root,archive)
            with tarfile.open(archive) as tar:
                names=tar.getnames()
                self.assertIn('package/artifacts/stimuli/prompts.json',names)
                self.assertNotIn('package/artifacts/stimuli/unlisted-secret.txt',names)
                tar.extractall(Path(d)/'unpacked',filter='data')
            self.assertEqual(verify_bundle(Path(d)/'unpacked/package')['status'],'INTEGRITY_VERIFIED')
            (stimuli/'prompts.json').write_text('corrupt')
            with self.assertRaisesRegex(ValueError,'checksum/path mismatch'):bundle(root,archive)

"""Offline mounted-store fixtures; never accept Lambda or perform study inference."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from test_storage import policy, MemoryS3
from econ_interp.shared.io import file_hash, read_json, write_json
from econ_interp.shared.storage import StoragePolicy, materialized_object, storage_budget
from econ_interp.shared.storage_async import AsyncObjectWriter, UploadLedger, UploadService
from econ_interp.shared.storage_filesystem import Filesystem


class FilesystemTransfers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.mount = self.root/'mounted'; self.mount.mkdir()
        mounted = patch('econ_interp.shared.storage_filesystem.os.path.ismount',
                        side_effect=lambda p: Path(p) == self.mount)
        mounted.start(); self.addCleanup(mounted.stop)
        self.policy = policy('filesystem', filesystem_root=str(self.mount),
                             prefix='fixture/run', transfer_interval_seconds=60.0)
        self.local = self.root/'local'; self.local.mkdir()

    def writer(self):
        return AsyncObjectWriter(self.local/'archive', self.policy, 'namespace', study_root=self.local)

    def test_timer_and_verified_receipt_before_eviction_and_readback(self):
        writer = self.writer(); ref = writer.tensor(torch.arange(16))
        service = UploadService(writer.ledger)
        self.assertFalse(service.step('upload'))
        self.assertTrue((writer.root/ref['file']).exists())
        writer.ledger.expedite()
        self.assertTrue(service.step('upload'))
        self.assertTrue((writer.root/ref['file']).exists())
        self.assertFalse((self.mount/ref['object']['receipt_key']).exists())
        self.assertTrue(service.step('verify'))
        self.assertFalse((writer.root/ref['file']).exists())
        self.assertTrue((self.mount/ref['object']['receipt_key']).exists())
        writer.ledger.path.unlink()  # Readback also works without the local receipt cache.
        with materialized_object(writer.root, ref) as path:
            self.assertEqual(file_hash(path), ref['sha256'])

    def test_interval_expiry_starts_transfer_without_drain(self):
        writer = self.writer()
        with patch('econ_interp.shared.storage_async.time.time', return_value=100.0):
            writer.tensor(torch.ones(2))
        service = UploadService(writer.ledger)
        with patch('econ_interp.shared.storage_async.time.time', return_value=159.0):
            self.assertFalse(service.step('upload'))
        with patch('econ_interp.shared.storage_async.time.time', return_value=160.0):
            self.assertTrue(service.step('upload'))

    def test_single_model_cli_resolves_explicit_storage_environment(self):
        import argparse
        from test_local_collection import run_settings
        from econ_interp.shared.config import add_collection_arguments, run_from_arguments
        config = self.local/'run.json'; write_json(config, run_settings())
        parser = argparse.ArgumentParser(); add_collection_arguments(parser)
        args = parser.parse_args(['--config', str(config), '--storage-env', '--capture', 'residual'])
        with patch('econ_interp.shared.storage.policy_from_env', return_value=self.policy):
            run, _ = run_from_arguments(args)
        self.assertEqual(run.storage, self.policy)
        self.assertEqual(run.capture, 'residual')

    def test_periodic_s3_uses_same_timer_and_final_drain(self):
        p = policy('s3', transfer_interval_seconds=60.0)
        MemoryS3.objects = {}; MemoryS3.calls = []
        writer = AsyncObjectWriter(self.local/'archive', p, 'scope', study_root=self.local)
        ref = writer.tensor(torch.ones(2)); service = UploadService(writer.ledger, MemoryS3)
        self.assertFalse(service.step('upload'))
        writer.ledger.expedite(); service.step('upload'); service.step('verify')
        self.assertEqual(writer.ledger.wait(0)['status'], 'REMOTE_VERIFIED')
        self.assertFalse((writer.root/ref['file']).exists())

    def test_unmounted_destination_retains_local_payload(self):
        writer = self.writer(); ref = writer.tensor(torch.ones(2)); writer.ledger.expedite()
        with patch('econ_interp.shared.storage_filesystem.os.path.ismount', return_value=False):
            UploadService(writer.ledger).step('upload')
        self.assertTrue((writer.root/ref['file']).exists())
        self.assertNotEqual(writer.ledger.status()['status'], 'REMOTE_VERIFIED')

    def test_corrupt_sealed_source_is_never_published_or_evicted(self):
        writer = self.writer(); ref = writer.tensor(torch.ones(2)); writer.ledger.expedite()
        (writer.root/ref['file']).write_bytes(b'changed')
        UploadService(writer.ledger).step('upload')
        self.assertEqual(writer.ledger.status()['status'], 'FAILED')
        self.assertTrue((writer.root/ref['file']).exists())
        self.assertFalse((self.mount/ref['object']['key']).exists())

    def test_corruption_at_destination_blocks_receipt_and_eviction(self):
        writer = self.writer(); ref = writer.tensor(torch.ones(2)); writer.ledger.expedite()
        service = UploadService(writer.ledger); service.step('upload')
        (self.mount/ref['object']['key']).write_bytes(b'corrupt')
        service.step('verify')
        self.assertEqual(writer.ledger.status()['status'], 'FAILED')
        self.assertTrue((writer.root/ref['file']).exists())

    def test_resume_after_receipt_publication_loses_no_payload(self):
        writer = self.writer(); ref = writer.tensor(torch.ones(2)); writer.ledger.expedite()
        service = UploadService(writer.ledger); service.step('upload')
        original = writer.ledger.update
        def crash(ident, state, *args, **kwargs):
            if state == 'MANIFEST_COMMITTED': raise OSError('lost receipt response')
            return original(ident, state, *args, **kwargs)
        with patch.object(writer.ledger, 'update', side_effect=crash), patch('econ_interp.shared.storage_async.random.SystemRandom.uniform', return_value=0):
            service.step('verify')
        self.assertTrue((writer.root/ref['file']).exists())
        resumed = UploadLedger(writer.ledger.path)
        UploadService(resumed).step('verify')
        self.assertEqual(resumed.status()['status'], 'REMOTE_VERIFIED')
        self.assertFalse((writer.root/ref['file']).exists())

    def test_publication_uses_destination_side_temp_and_no_overwrite(self):
        source = self.local/'source'; source.write_bytes(b'payload')
        remote = Filesystem(self.policy)
        import os
        link = os.link
        def checked_link(a, b):
            self.assertEqual(Path(a).parent, Path(b).parent)
            self.assertTrue(Path(a).is_relative_to(self.mount))
            return link(a, b)
        with patch('econ_interp.shared.storage_filesystem.os.link', side_effect=checked_link):
            ref = remote.put(source, 'fixture/run/object')
        self.assertEqual(remote.put(source, ref['key']), ref)
        source.write_bytes(b'different')
        with self.assertRaises(ValueError): remote.put(source, ref['key'])
        self.assertEqual((self.mount/ref['key']).read_bytes(), b'payload')

    def test_escape_and_active_state_on_mount_are_rejected(self):
        with self.assertRaises(ValueError): Filesystem(self.policy).path('fixture/run/../../escape')
        with self.assertRaises(ValueError):
            AsyncObjectWriter(self.mount/'active', self.policy, 'scope', study_root=self.local)

    def test_package_on_destination_is_rejected_before_creating_sqlite(self):
        from econ_interp.shared.storage_runtime import transfers
        from econ_interp.shared.storage_async import options
        run = SimpleNamespace(storage=self.policy, output_path='archive')
        with self.assertRaises(ValueError), transfers(self.mount, run):
            self.fail('A remote package must never start a local ledger')
        self.assertFalse((self.mount/options()['ledger_path']).exists())

    def test_capacity_accounts_for_local_spool_and_remote_raw_bound(self):
        report = {'required_bytes': 1_000_000, 'available_bytes': 500_000}
        result = storage_budget(report, self.policy, metadata_bytes=1024, temporary_bytes=2048)
        self.assertEqual(result['raw_required_bytes'], 1_000_000)
        self.assertEqual(result['required_bytes'], 1024+2048+self.policy.spool_bytes+self.policy.reader_cache_bytes)
        small = StoragePolicy.model_validate({**self.policy.model_dump(), 'remote_budget_bytes': 999_999})
        with self.assertRaises(OSError): storage_budget(report, small, metadata_bytes=1024, temporary_bytes=2048)

    def test_legacy_policy_identity_and_explicit_interval(self):
        self.assertNotIn('filesystem_root', policy('s3').model_dump())
        self.assertNotIn('transfer_interval_seconds', policy('s3').model_dump())
        value = self.policy.model_dump(); value.pop('transfer_interval_seconds')
        with self.assertRaises(ValueError): StoragePolicy.model_validate(value)

    def test_single_collector_owns_service_and_drains_on_completion(self):
        from econ_interp.shared.storage_runtime import transfers, periodic_active
        run = SimpleNamespace(storage=self.policy, output_path='archive')
        self.assertFalse(periodic_active())
        with transfers(self.local, run):
            self.assertTrue(periodic_active())
            writer = self.writer(); ref = writer.tensor(torch.ones(2))
        self.assertFalse(periodic_active())
        self.assertEqual(writer.ledger.status()['status'], 'REMOTE_VERIFIED')
        self.assertFalse((writer.root/ref['file']).exists())

    def test_mount_names_do_not_collide_in_ledger(self):
        other = StoragePolicy.model_validate({**self.policy.model_dump(), 'filesystem_root': str(self.root/'other')})
        ref = {'key': 'fixture/run/object'}
        self.assertNotEqual(UploadLedger.object_id(self.policy, ref), UploadLedger.object_id(other, ref))

    def test_single_model_collection_handoff_sync_only_resume_and_restore(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from test_joint import fixtures, ChatTokenizer
        from test_local_collection import run_settings
        from econ_interp.shared.config import RunConfig
        from econ_interp.shared.collection import execute
        from econ_interp.shared.io import digest
        from econ_interp.shared.response_protocol import PROTOCOL
        from econ_interp.shared.storage_handoff import materialize_handoff
        records, _ = fixtures(); tokenizer = ChatTokenizer()
        settings = Qwen2Config(vocab_size=256, hidden_size=16, intermediate_size=24,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512)
        settings._attn_implementation = 'eager'
        model = Qwen2ForCausalLM(settings).eval().requires_grad_(False)
        config = SimpleNamespace(chat_template='instruct', leading_space=False, revision='a'*40,
            tokenizer_revision='b'*40, architecture='qwen2', n_layers=2, d_model=16,
            n_heads=2, head_dim=8, layer_module_path='model.layers', attn_module_path='self_attn',
            o_proj_path='self_attn.o_proj', label_sets={}, verified_label_ids={},
            model_dump=lambda: {'revision':'a'*40, 'name':'fixture'})
        run = RunConfig.model_validate({**run_settings(), 'response_protocol': PROTOCOL,
            'storage': {**self.policy.model_dump(), 'chunk_tokens':32}})
        design = {'files': {}}
        write_json(self.local/'inputs/design_manifest.json', design)
        for name in ('requirements.lock','requirements.in','pyproject.toml','PLAN.md','AGENTS.md'):
            (self.local/name).write_text('fixture')
        identity = {'run':run.model_dump(exclude={'resume'}), 'stimuli_manifest':digest(design),
            'selection': {'selected_prompt_ids':['p0','p1'], 'units':{'p0':{'split':'pilot'},'p1':{'split':'pilot'}}}}
        with patch('econ_interp.shared.collection.inputs', return_value=(config,records,identity)), \
                patch('econ_interp.shared.collection.load_tokenizer', return_value=tokenizer), \
                patch('econ_interp.shared.collection.load_model', return_value=(model,tokenizer)) as loader, \
                patch('econ_interp.shared.collection.inspect_runtime', return_value={'fixture':'cpu'}), redirect_stdout(StringIO()):
            self.assertEqual(execute(self.local,run,preflight=True)['status'],'PASS')
            result = execute(self.local,run)
            self.assertEqual(result['remote_handoff']['status'],'JOB_HANDOFF_COMMITTED')
            self.assertEqual(result['storage_status'],'REMOTE_VERIFIED')
            calls = loader.call_count
            self.assertEqual(execute(self.local,run)['remote_handoff'],result['remote_handoff'])
            self.assertEqual(loader.call_count,calls)
        marker = self.local/'reports/transfers'/result['identity']/'single-job-remote-marker.json'
        recovered = self.root/'recovered'
        materialize_handoff(marker,recovered)
        self.assertEqual((recovered/run.output_path/'complete.json').read_bytes(),
                         (self.local/run.output_path/'complete.json').read_bytes())
        self.assertTrue(list((recovered/run.output_path/'residuals/shards').glob('*.safetensors')))


if __name__ == '__main__': unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from safetensors import safe_open
import torch

from econ_interp.shared.cache.cache import Capture
from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import read_json
from econ_interp.shared.models.registry import ARCHITECTURES, boundaries
from econ_mechanistic.shared.interventions import LiveInterventions
from econ_mechanistic.stage1.capture_stats import CaptureShape, InvalidCapture, POSITION_TYPES, saved_positions
from econ_mechanistic.stage1.packed_archive import (capture_pack, estimate, make_tarpack, merge_stats, plan_packs,
                                                    read_features, verify_payload)
from test_job2_architectures import tiny


def encoded(revision, split, i):
    return {'id': f'{split}-{i}', 'split': split, 'cluster_id': f'{split}-{i}', 'problem_id': f'problem-{i}',
            'model_revision': revision, 'label_ids': [32, 33], 'input_ids': [2, i+3, 96, 31, 8, 9],
            'answer_position': 5, 'sites': {'a': {'span': [1, 2], 'numbers': [1], 'final': 2},
                                            'b': {'span': [3, 4], 'numbers': [4], 'final': 4}},
            'exploratory_sites': {'before_a': 0, 'answer_instruction_end': 4}, 'job1_gap': 1.}


class PackedArchiveTests(unittest.TestCase):
    def test_all_five_architectures_replay_and_irreplaceable_statistics(self):
        for architecture in sorted(ARCHITECTURES):
            with self.subTest(architecture=architecture), TemporaryDirectory() as tmp:
                output = Path(tmp)
                model = tiny(architecture, torch.bfloat16)
                kernel = LiveInterventions(model, architecture, authorize=lambda row: None)
                shape = CaptureShape.from_model(model, boundaries(architecture, 2))
                row = encoded(architecture, 'train', 0)
                pack, = plan_packs([row], shape, scope='d76', target_bytes=65536, attention=True)
                index = capture_pack(output, pack, shape, kernel, scope='d76', attention=True, run_sha256='fixture')
                path = output/index['payload']['file']
                verify_payload(path, index)
                values = {}

                class Recorder:
                    def write(self, boundary, tensor):
                        values[boundary.name] = tensor.detach().clone()[0]

                with torch.inference_mode(), Capture(model, shape.boundaries, Recorder()):
                    reference = model(**kernel.inputs(row), output_attentions=True, return_dict=True)
                positions, _ = saved_positions(row, 'd76')
                expected = torch.stack([values[layer][positions] for layer in shape.outputs])
                logits = reference.logits[0, row['answer_position']].float()
                top = logits.topk(20)
                with safe_open(path, framework='pt') as reader:
                    self.assertTrue(torch.equal(reader.get_tensor('0/residual'), expected))
                    self.assertTrue(torch.equal(reader.get_tensor('0/token_norm'), torch.stack([
                        values[b.name].float().norm(dim=-1) for b in shape.boundaries])))
                    self.assertTrue(torch.equal(reader.get_tensor('0/saved_absmax'), expected.abs().float().amax(-1)))
                    self.assertTrue(torch.equal(reader.get_tensor('0/top_token_ids'), top.indices))
                    self.assertTrue(torch.equal(reader.get_tensor('0/top_logits'), top.values))
                    self.assertTrue(torch.equal(reader.get_tensor('0/top_probabilities'), logits.softmax(-1)[top.indices]))
                    attention = torch.stack([a[0, :, 5].float() for a in reference.attentions])
                    groups = [[1], [2], [4], [3], [0, 5]]
                    self.assertTrue(torch.equal(reader.get_tensor('0/answer_attention'),
                                                torch.stack([attention[..., g].sum(-1) for g in groups], dim=-1)))
                reported = index['prompts'][0]['choice']
                selected = logits[row['label_ids']]
                self.assertEqual(reported['label_logits'], selected.tolist())
                self.assertEqual(reported['gap'], float(selected[0]-selected[1]))
                self.assertEqual(reported['gap_difference'], reported['gap']-1.)
                self.assertEqual(reported['label_mass'], float(logits.softmax(-1)[row['label_ids']].sum()))
                request = (shape.outputs[0], row['id'], (1, 2))
                self.assertTrue(torch.equal(torch.from_numpy(read_features(path, index, [request])[request]),
                                            values[shape.outputs[0]][[1, 2]].float().mean(dim=0)))

    def test_two_models_estimates_and_split_moments_match_saved_values(self):
        for revision, architecture in [('fixture1', 'qwen2'), ('fixture2', 'gemma2')]:
            with self.subTest(model=revision), TemporaryDirectory() as tmp:
                output = Path(tmp)
                model = tiny(architecture, torch.bfloat16)
                kernel = LiveInterventions(model, revision, authorize=lambda row: None)
                shape = CaptureShape.from_model(model, boundaries(architecture, 2))
                rows = [encoded(revision, split, i) for i in range(3) for split in ('train', 'validation')]
                packs = plan_packs(rows, shape, scope='d76', target_bytes=6400, attention=False)
                sizes = estimate(packs)
                self.assertGreaterEqual(sizes['packs'], 4)
                sources, split_values = [], {'train': [], 'validation': []}
                for pack in packs:
                    value = capture_pack(output, pack, shape, kernel, scope='d76', attention=False,
                                         run_sha256='fixture')
                    path = output/value['payload']['file']
                    sources.append((path, value))
                    self.assertEqual({r['split'] for r in value['prompts']}, {pack.split})
                    with safe_open(path, framework='pt') as reader:
                        for record in value['prompts']:
                            split_values[record['split']].append((record, reader.get_tensor(
                                record['tensor_prefix']+'/residual')))
                self.assertEqual(sizes['packs'], sum(not p.name.endswith('.moments.safetensors') for p in output.glob('*.safetensors')))
                self.assertEqual(sizes['packed_tensor_bytes'], sum(path.stat().st_size for path, _ in sources))
                sums = merge_stats(output, sources, shape)
                for split, ref in sums.items():
                    with safe_open(output/ref['file'], framework='pt') as reader:
                        for i, kind in enumerate(POSITION_TYPES):
                            data = torch.cat([residual[:, [r['positions'].index(p) for p in
                                                           r['position_types'][kind]], :]
                                              for r, residual in split_values[split]], 1).double()
                            expected_var, expected_mean = torch.var_mean(data, dim=1, correction=0)
                            self.assertTrue(torch.equal(reader.get_tensor('count')[:, i],
                                                        torch.full((2,), data.shape[1])))
                            torch.testing.assert_close(reader.get_tensor('mean')[:, i], expected_mean)
                            torch.testing.assert_close(reader.get_tensor('variance')[:, i], expected_var)

    def test_nonfinite_discarded_token_stops_capture_and_sealed_split_never_enters_plan(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            model = tiny('qwen2', torch.bfloat16)
            kernel = LiveInterventions(model, 'fixture', authorize=lambda row: None)
            shape = CaptureShape.from_model(model, boundaries('qwen2', 2))
            row = encoded('fixture', 'train', 0)
            row['exploratory_sites']['before_a'] = 1
            pack, = plan_packs([row], shape, scope='d76', target_bytes=65536, attention=False)

            def poison(module, args, value):
                value[0, 0, 0] = float('nan')

            handle = model.model.layers[0].register_forward_hook(poison)
            self.addCleanup(handle.remove)
            with self.assertRaises(InvalidCapture):
                capture_pack(output, pack, shape, kernel, scope='d76', attention=False, run_sha256='fixture')
            self.assertFalse(list(output.glob('*.safetensors')))
            self.assertEqual(read_json(output/'exploratory-nonfinite.json')['quality']['nan_vectors'], 1)
            with self.assertRaisesRegex(Blocked, 'development'):
                plan_packs([{**row, 'split': 'test'}], shape, scope='d76', target_bytes=65536, attention=False)

    def test_context_pack_refuses_planted_private_values(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'exploratory-context.tar'
            with self.assertRaises(Blocked):
                make_tarpack(path, {'run.json': b'{"value":"AKIAABCDEFGHIJKLMNOP"}'})
            self.assertFalse(path.exists())
            with self.assertRaises(Blocked):
                make_tarpack(path, {'input.json': b'"test-bucket"'}, forbidden=('test-bucket',))
            ref = make_tarpack(path, {'run.json': b'{"model":"fixture"}'})
            self.assertEqual(path.with_suffix('.tar.sha256').read_text(), f"{ref['sha256']}  {path.name}\n")
            self.assertEqual(ref, make_tarpack(path, {'run.json': b'{"model":"fixture"}'}))


if __name__ == '__main__':
    unittest.main()

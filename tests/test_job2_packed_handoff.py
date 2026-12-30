from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_mechanistic.shared import pre_freeze
from econ_mechanistic.shared.packed_handoff import bind_steps


MODEL = 'fixture'
EARLIER, CURRENT = 'a'*40, 'b'*40
ROOT = Path(__file__).resolve().parents[1]


def upstream_fixture(root):
    out = root/f'artifacts/job2/{MODEL}/{pre_freeze.NAME}'
    snapshot = root/pre_freeze.snapshot_path(MODEL)
    write_json(snapshot, {'analysis': 'exploratory', 'model': MODEL})
    config = {'pre_freeze_sha256': file_hash(snapshot)}
    write_json(out/'run-config.json', config)
    sites = [{'layer': 0, 'role': 'a_final'}]
    for number, gate in ((4, 'C2.localization'), (5, 'C2.routing')):
        value = {'step': number, 'model': MODEL, 'analysis': 'exploratory', 'before_freeze': True,
                 'identity_sha256': digest(config), 'result': {'decision': 'PASS', 'sites': sites}}
        if number == 5:
            value['localization_sha256'] = file_hash(out/'step04.json')
        write_json(out/f'step{number:02}.json', value)
        write_json(root/f'reports/{pre_freeze.NAME}/gates/{MODEL}.{gate}.json', {
            'gate_id': gate, 'step': number, 'model': MODEL, 'analysis': 'exploratory', 'inputs_sha256': digest(value),
            'statistic': None, 'ci95': None, 'threshold': {}, 'permuted_p95': None, 'decision': 'PASS',
            'branch_taken': 'routing', 'timestamp': '2026-12-29T00:00:00+00:00', 'git_commit': EARLIER})
    write_json(out/'exploratory-sites.json', {'model': MODEL, 'analysis': 'exploratory', 'sites': sites,
                                             'routing_sha256': file_hash(out/'step05.json'),
                                             'localization_sha256': file_hash(out/'step04.json'),
                                             'evaluation': {'branch': 'sites_frozen'}})
    return out


def o29_fixture(root, *, sites=None):
    out = upstream_fixture(root)
    if sites is None:
        sites = [{'layer': 0, 'role': 'a_span'}, {'layer': 1, 'role': 'answer_position'}]
    authority = root/pre_freeze.CONTINUATION_AUTHORITY
    authority.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ROOT/pre_freeze.CONTINUATION_AUTHORITY, authority)
    steps, reports = [], []
    for number, gate in ((4, 'C2.localization'), (5, 'C2.routing')):
        step = out/f'step{number:02d}.json'
        path = root/f'reports/{pre_freeze.NAME}/gates/{MODEL}.{gate}.json'
        value = read_json(step)
        value['continuation_authority'] = pre_freeze.continuation_authority(root)
        value['result'] = {'decision': 'UNRESOLVED', 'branch_taken': 'registered_prerequisite_unresolved', 'sites': []}
        if number == 4:
            value['result']['scientific_checks'] = {'D40': {}, 'pre_option_zero_control': {'decision': 'UNRESOLVED'}}
        else:
            value['localization_sha256'] = file_hash(out/'step04.json')
            value['result']['exploratory_routing'] = {'sites': sites}
        write_json(step, value)
        steps.append(value)
        report = {**read_json(path), 'inputs_sha256': digest(value), 'decision': value['result']['decision'],
                  'branch_taken': value['result']['branch_taken']}
        write_json(path, report)
        reports.append(report)
    (out/'exploratory-sites.json').unlink()
    write_json(out/pre_freeze.CONTINUATION, pre_freeze.continuation_record(root, out, MODEL, steps, reports))
    return out


class PackedHandoffTests(unittest.TestCase):
    def test_accepts_earlier_commit_and_binds_both_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            upstream = upstream_fixture(root)
            output = root/'step6'
            binding, sites = bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=CURRENT, output=output)
            self.assertEqual((binding['steps45_commit'], binding['step6_commit']), (EARLIER, CURRENT))
            self.assertEqual(binding['files'][str((upstream/'step05.json').relative_to(root))],
                             file_hash(upstream/'step05.json'))
            self.assertEqual(sites, [{'layer': 0, 'role': 'a_final'}])
            self.assertEqual(read_json(output/'exploratory-step06-binding.json'), binding)
            changed = read_json(upstream/'step05.json')
            changed['unexpected'] = True
            write_json(upstream/'step05.json', changed)
            with self.assertRaises(Blocked):
                bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=CURRENT, output=output)

    def test_o29_can_bind_capture_with_localization_only_after_a_routing_stop(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            upstream = o29_fixture(root)
            (upstream/'step05.json').unlink()
            binding, sites = bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=EARLIER,
                                        output=root/'step6', localization_only=True)
            self.assertEqual(sites, [])
            self.assertEqual(binding['probe'], 'blocked_missing_routing')
            self.assertEqual(binding['verdicts']['C2.localization']['decision'], 'UNRESOLVED')
            self.assertNotIn('C2.routing', binding['verdicts'])
            with self.assertRaises(Blocked):
                bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=EARLIER, output=root/'step6')

    def test_missing_step5_refuses_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            upstream = upstream_fixture(root)
            (upstream/'step05.json').unlink()
            with self.assertRaises(Blocked):
                bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=CURRENT, output=root/'step6')


if __name__ == '__main__':
    unittest.main()

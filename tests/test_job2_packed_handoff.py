from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, file_hash, read_json, write_json
from econ_mechanistic.shared import pre_freeze
from econ_mechanistic.shared.packed_handoff import bind_steps


MODEL = 'fixture'
EARLIER, CURRENT = 'a'*40, 'b'*40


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

    def test_missing_step5_refuses_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            upstream = upstream_fixture(root)
            (upstream/'step05.json').unlink()
            with self.assertRaises(Blocked):
                bind_steps(root, MODEL, producer_commit=EARLIER, step6_commit=CURRENT, output=root/'step6')


if __name__ == '__main__':
    unittest.main()

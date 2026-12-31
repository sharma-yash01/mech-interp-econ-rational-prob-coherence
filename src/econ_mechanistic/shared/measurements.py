"""Execute frozen held-out measurement units once, independently of task retries."""
from contextvars import ContextVar
from pathlib import Path

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest, write_json, read_json
from econ_mechanistic.shared.confirmation import ConfirmationLedger


_ACTIVE = ContextVar('protected_measurement', default=None)


def require_unit(row, revision):
    active = _ACTIVE.get()
    if active is None:
        raise Blocked('Held-out forward requires an acquired frozen measurement unit')
    unit, identity = active
    if identity['model_revision'] != revision or row.get('problem_id') not in unit['problem_ids']:
        raise Blocked('Held-out row lies outside the acquired measurement unit')
    if 'pair_ids' in unit and row.get('pair_id') not in unit['pair_ids']:
        raise Blocked('Held-out pair lies outside the acquired measurement unit')
    if row.get('split') != unit['split']:
        raise Blocked('Held-out split differs from frozen measurement unit')


class MeasurementRunner:
    split = 'test'

    def __init__(self, objects, identity, inventory, expected_inventory_sha256, *, maximum_bytes, directory, authorize):
        if digest(inventory) != expected_inventory_sha256 or inventory.get('identity') != identity:
            raise Blocked('Frozen measurement inventory identity mismatch')
        units = inventory.get('units')
        if not isinstance(units, list) or not units or len({digest(u) for u in units}) != len(units):
            raise Blocked('Nonempty unique frozen measurement units required')
        for unit in units:
            required = {'measurement', 'condition', 'control', 'instrument_sha256', 'split', 'problem_ids'}
            if not required <= unit.keys() or unit['split'] != self.split or not unit['problem_ids']:
                raise Blocked('Measurement units must bind procedure, condition, control, instrument and split-specific problems')
        self.units = {digest(u): u for u in units}
        self.identity, self.objects, self.authorize = identity, objects, authorize
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ledger = ConfirmationLedger(objects, identity, maximum_bytes)

    def execute(self, unit, function):
        if self.units.get(digest(unit)) != unit:
            raise Blocked('Unfrozen measurement unit')
        # Authorization is required even when retrieving prior measurements.
        self.authorize(unit)
        claim = self.ledger.acquire(unit)
        target = self.directory/(digest(unit)+'.json')
        if claim['reused']:
            return self._restore(unit, claim['receipts'])
        token = _ACTIVE.set((unit, self.identity))
        try:
            result = function()
        finally:
            _ACTIVE.reset(token)
        # A failure anywhere after intent leaves ambiguity. The ledger must not
        # release, expire or retry that measurement based on task ownership.
        record = {'schema_version': 1, 'unit': unit, 'identity_sha256': digest(self.identity), 'result': result}
        write_json(target, record)
        ref = self.objects.put(target, self.ledger.prefix+'/results/'+digest(unit)+'.json')
        self.objects.verify(ref)
        self.ledger.commit(claim, [ref])
        return result

    def _restore(self, unit, receipts):
        if len(receipts) != 1:
            raise Blocked('Unexpected measurement receipt inventory')
        target = self.directory/(digest(unit)+'.json')
        self.objects.get(receipts[0], target)
        record = read_json(target)
        if record.get('unit') != unit or record.get('identity_sha256') != digest(self.identity):
            raise Blocked('Reused measurement content identity mismatch')
        return record['result']

    def committed(self, unit):
        """Read verified results for reporting without acquiring an unexecuted unit."""
        if self.units.get(digest(unit)) != unit:
            raise Blocked('Unfrozen measurement unit')
        self.authorize(unit)
        record, _ = self.objects.read(self.ledger._name(unit), self.ledger.maximum)
        if (record is None or record.get('state') != 'COMMITTED' or record.get('unit') != unit
                or record.get('identity_sha256') != digest(self.identity)):
            raise Blocked('Final reporting needs a verified committed measurement')
        return self._restore(unit, record['receipts'])

    def completeness(self):
        complete, missing, ambiguous = [], [], []
        for key, unit in self.units.items():
            value, _ = self.objects.read(self.ledger._name(unit), self.ledger.maximum)
            if value is None:
                missing.append(key)
            elif value.get('state') == 'COMMITTED':
                if value.get('unit') != unit or value.get('identity_sha256') != digest(self.identity):
                    raise Blocked('Measurement receipt inventory changed')
                for ref in value['receipts']:
                    self.objects.verify(ref)
                complete.append(key)
            else:
                ambiguous.append(key)
        return {'status': 'COMPLETE' if not missing and not ambiguous else 'BLOCKED' if ambiguous else 'INCOMPLETE',
                'complete': complete, 'unexecuted': missing, 'ambiguous': ambiguous,
                'inventory_sha256': digest({'identity': self.identity, 'units': list(self.units.values())})}


class ValidationRehearsal(MeasurementRunner):
    """Use the same receipt protocol on validation under a separate namespace."""

    split = 'validation'

    def __init__(self, objects, identity, inventory, expected_inventory_sha256, **options):
        if not identity['model'].startswith('exploratory-rehearsal-'):
            raise Blocked('Rehearsal needs its own exploratory ledger namespace')
        super().__init__(objects, identity, inventory, expected_inventory_sha256, **options)

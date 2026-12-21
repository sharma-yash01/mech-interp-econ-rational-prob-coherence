"""Non-expiring execution intents on the existing durable CAS object transport.

An intent is deliberately not a lease. Losing its owner never proves that a
measurement did not execute. Only a verified committed receipt is reusable.
"""
import uuid

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest


class ConfirmationLedger:
    def __init__(self, objects, identity, maximum_bytes):
        required = {'run_id', 'model', 'model_revision', 'freeze_sha256',
                    'winner_sha256', 'split_sha256', 'procedure_sha256', 'human4_sha256'}
        if set(identity) != required or any(not isinstance(v, str) or not v for v in identity.values()):
            raise ValueError('Complete immutable confirmation identity required')
        if maximum_bytes <= 0:
            raise ValueError('Positive ledger metadata bound required')
        self.objects, self.identity, self.maximum = objects, identity, maximum_bytes
        # Stable across procedure changes: changed winner must not open a new ledger.
        self.prefix = 'confirmation/' + digest([identity['freeze_sha256'], identity['model']])
        name = self.prefix + '/identity.json'
        value, etag = objects.read(name, maximum_bytes)
        if value is None:
            try:
                objects.cas(name, identity, None)
            except FileExistsError:
                value, _ = objects.read(name, maximum_bytes)
                if value != identity:
                    raise Blocked('Confirmation identity collision')
        elif value != identity:
            raise Blocked('Confirmation procedure changed; cannot open a second experiment')

    def _name(self, unit):
        return self.prefix + '/units/' + digest(unit) + '.json'

    def acquire(self, unit):
        """Return a claim or verified receipt; refuse every ambiguous prior intent."""
        if not isinstance(unit, dict) or not unit:
            raise ValueError('Explicit frozen unit identity required')
        name = self._name(unit)
        value, _ = self.objects.read(name, self.maximum)
        if value is not None:
            if value.get('unit') != unit or value.get('identity_sha256') != digest(self.identity):
                raise Blocked('Confirmation unit identity mismatch')
            if value['state'] != 'COMMITTED':
                raise Blocked('Ambiguous executed-or-uncommitted confirmation; no automatic rerun')
            for ref in value['receipts']:
                self.objects.verify(ref)
            return {'reused': True, 'receipts': value['receipts']}
        value = {'unit': unit, 'identity_sha256': digest(self.identity),
                 'state': 'INTENT', 'token': uuid.uuid4().hex}
        try:
            etag = self.objects.cas(name, value, None)
        except FileExistsError as exc:
            raise Blocked('Confirmation unit already claimed') from exc
        return {'reused': False, 'name': name, 'etag': etag, 'record': value}

    def commit(self, claim, receipts):
        if claim.get('reused') or not receipts:
            raise ValueError('New claim and durable receipts required')
        for ref in receipts:
            self.objects.verify(ref)
        record = {**claim['record'], 'state': 'COMMITTED', 'receipts': receipts}
        self.objects.cas(claim['name'], record, claim['etag'])
        return record

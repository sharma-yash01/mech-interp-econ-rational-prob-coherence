"""Split one sealed step across GPUs. Every measurement unit keeps exactly one ledger claim."""

import multiprocessing

from econ_interp.shared.guards import Blocked


def _worker(target, arguments, device, shard):
    target(*arguments, devices=[device], shard=shard)


class Shards:
    def __init__(self, target, arguments, devices, shard=None):
        if not devices or len(set(devices)) != len(devices):
            raise Blocked('Select distinct GPU devices for the sealed step')
        self.target, self.arguments, self.devices, self.shard = target, arguments, devices, shard

    def split(self, open_shared, prepare):
        """Return True inside a worker that has finished its share.

        The coordinator first measures the units that all workers read, such as floors. Workers
        then take fixed, disjoint shares. A stopped worker never causes another to be killed,
        because a killed worker would leave its open unit ambiguous.
        """
        if self.shard is not None:
            index, count = self.shard
            prepare(index=index, count=count)
            return True
        if len(self.devices) == 1:
            return False
        open_shared()
        context, count = multiprocessing.get_context('spawn'), len(self.devices)
        workers = [context.Process(target=_worker, args=(self.target, self.arguments, device, (index, count)))
                   for index, device in enumerate(self.devices) if index]
        for worker in workers:
            worker.start()
        try:
            prepare(index=0, count=count)
        finally:
            for worker in workers:
                worker.join()
        failed = [device for device, worker in zip(self.devices[1:], workers, strict=True) if worker.exitcode]
        if failed:
            raise Blocked(f'Confirmation workers stopped on {failed}. Finished units are saved.')
        return False

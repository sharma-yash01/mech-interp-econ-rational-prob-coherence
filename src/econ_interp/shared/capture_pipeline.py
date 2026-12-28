"""Bounded CUDA-to-host staging and serial archive mutation off the forward thread."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading


class CopyPipeline:
    def __init__(self,device,maximum_bytes,workers,verify=False,*,workspace_copies=1,borrow_admission=False):
        import torch
        if maximum_bytes<=0: raise ValueError('Positive copy buffer budget required')
        self.maximum=maximum_bytes; self.used=0; self.futures=deque();self.condition=threading.Condition()
        # Archive mutation is serial; upload/verification have independent pools.
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.write_lock=threading.Lock()
        self.stream=torch.cuda.Stream(device=device)
        self.verify=verify
        self.workspace_copies=workspace_copies
        self.borrow_admission=borrow_admission
        self.peak_bytes=0; self.wait_seconds=0.0; self.write_seconds=0.0
        self.closed=False
        self.error=None
        self.computed_batches=0; self.durable_batches=0; self.peak_pending_batches=0

    def submit(self,tensors,consume):
        import torch
        self.check()
        size=sum(t.numel()*t.element_size() for t in tensors)
        size *= self.workspace_copies + int(self.verify)
        if size>self.maximum: raise MemoryError('One captured hook exceeds the configured host-copy budget')
        import time
        started=time.monotonic()
        with self.condition:
            while self.used+size>self.maximum:
                self.condition.wait()
                self.check()
            self.used+=size
            self.peak_bytes=max(self.peak_bytes,self.used)
            self.wait_seconds+=time.monotonic()-started
        copies=[];submitted=False
        try:
            current=torch.cuda.current_stream(self.stream.device)
            self.stream.wait_stream(current)
            with torch.cuda.stream(self.stream):
                for tensor in tensors:
                    target=torch.empty(tensor.shape,dtype=tensor.dtype,device='cpu',pin_memory=True)
                    target.copy_(tensor,non_blocking=True)
                    tensor.record_stream(self.stream)
                    copies.append(target)
                event=torch.cuda.Event();event.record(self.stream)
            # Apparatus preflight compares queued copies to blocking copies of
            # the very same hook tensors; no tensor tolerance is invented.
            reference=[t.detach().cpu().clone() for t in tensors] if self.verify else None
            def finish():
                try:
                    event.synchronize()
                    if reference is not None:
                        if any(not torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8)) for a,b in zip(copies,reference)):
                            raise ValueError('Asynchronous capture copy differs from blocking reference bytes')
                    with torch.inference_mode(),self.write_lock:
                        self._consume(lambda: consume(copies))
                finally:
                    with self.condition:
                        self.used-=size;self.condition.notify_all()
            self.futures.append(self.pool.submit(finish))
            submitted=True
            self.check()
        except BaseException:
            # A submitted task owns its credit; pre-submission failures own it here.
            if not submitted:
                self.stream.synchronize()
                with self.condition:self.used-=size;self.condition.notify_all()
            raise

    def check(self):
        while self.futures and self.futures[0].done():self.futures.popleft().result()

    def _consume(self, callback):
        import time
        from contextlib import nullcontext
        from econ_interp.shared.checkpoint import borrowed_admission
        started=time.monotonic()
        if self.error is not None: raise RuntimeError('Earlier background EBS write failed') from self.error
        try:
            with borrowed_admission() if self.borrow_admission else nullcontext():
                result=callback()
            return result
        except BaseException as exc:
            self.error=exc
            raise
        finally:
            self.write_seconds+=time.monotonic()-started

    def submit_task(self, callback):
        if self.closed: raise ValueError('Capture writer is closed')
        self.check()
        future=self.pool.submit(self._consume,callback)
        self.futures.append(future)
        return future

    def metrics(self):
        return {'computed_batches':self.computed_batches,'durable_batches':self.durable_batches,
                'peak_pending_batches':self.peak_pending_batches,
                'pending_write_batches':self.computed_batches-self.durable_batches,
                'buffer_bytes':self.used,'peak_buffer_bytes':self.peak_bytes,
                'buffer_wait_seconds':self.wait_seconds,'write_seconds':self.write_seconds}

    def drain(self):
        while self.futures:
            self.futures.popleft().result()

    def close(self):
        try:
            self.drain()
        finally:
            self.closed=True
            self.pool.shutdown(wait=True)

"""Deterministic, memory-bounded forwards and row-addressed archive hooks."""
from contextlib import contextmanager, nullcontext
import math


class ModelSession:
    """One resident checkpoint per worker, shared by preflight and collection."""
    def __init__(self): self.key = None; self.value = None; self.cancelled = None

    def check(self):
        if self.cancelled is not None and self.cancelled.is_set():
            raise RuntimeError('Worker lease lost; refusing another forward')

    def load(self, config, run, loader, tokenizer):
        self.check()
        from y1.io import digest
        key = digest([config.model_dump(), run.device, run.precision])
        if key != self.key:
            self.close()
            self.value = loader(config, run.device, run.precision, tokenizer=tokenizer)
            self.key = key
        return self.value

    def close(self):
        import gc
        self.value = None; self.key = None
        gc.collect()
        import torch
        if torch.cuda.is_available(): torch.cuda.empty_cache()


def batches(items, lengths, limit, *, token_limit=None, byte_limit=None, cost=None):
    """Stable length order; membership depends on inputs, never worker timing."""
    if limit <= 0: raise ValueError('Positive batch limit required')
    ordered = sorted(items, key=lambda i: (-lengths(i), str(i)))
    batch = []
    for item in ordered:
        trial = batch + [item]
        width = max(lengths(i) for i in trial)
        fits = len(trial) <= limit and (token_limit is None or len(trial)*width <= token_limit)
        if byte_limit is not None and cost is not None:
            fits = fits and cost(len(trial), width) <= byte_limit
        if not fits:
            if not batch: raise MemoryError('One trajectory exceeds the explicit batch resource budget')
            yield batch
            batch = [item]
            if token_limit is not None and lengths(item) > token_limit:
                raise MemoryError('One trajectory exceeds token budget')
            if byte_limit is not None and cost is not None and cost(1, lengths(item)) > byte_limit:
                raise MemoryError('One trajectory exceeds capture budget')
        else: batch = trial
    if batch: yield batch


def resource_batches(model, config, run, items, length, limit):
    """Budget padded intermediates, including eager attention and all capture sites."""
    import torch
    import psutil
    from y1.config import FLEET_DEFAULTS
    import os
    settings = run.parallel
    if not settings:
        yield from batches(items, length, limit)
        return
    workers=int(os.environ.get(FLEET_DEFAULTS['host_workers_environment'],FLEET_DEFAULTS['default_host_workers']))
    if workers<=0:raise ValueError('Invalid host worker count')
    available = psutil.virtual_memory().available//workers
    if torch.device(run.device).type == 'cuda':
        available = min(available, torch.cuda.mem_get_info(run.device)[0])
    maximum = settings['maximum_capture_bytes']
    if maximum is None:
        maximum = int(max(0, available-run.minimum_free_memory_bytes)*settings['memory_fraction'])
    if run.capture!='off' and run.storage and run.storage.backend=='s3' and settings['asynchronous_storage']:
        from y1.storage_async import options
        maximum=min(maximum,int(run.storage.spool_bytes*options()['spool_high_fraction']))
    def cost(count, width):
        from y1.components import sites, shape
        from y1.models.registry import boundaries
        size = next(model.parameters()).element_size()
        if run.capture == 'components':
            capture = sum(math.prod(shape(s, width, model, config)) for s in sites(config, run.recording.components, run.storage is not None))*size
        elif run.capture == 'residual':
            capture = width*config.d_model*len(boundaries(config.architecture, config.n_layers, config.layer_module_path))*size
        else: capture = 0
        # Include logits and eager attention even if these are not persisted.
        return count*(capture + width*model.config.vocab_size*size + config.n_heads*width*width*size)
    yield from batches(items, length, limit, token_limit=settings['maximum_padded_tokens'], byte_limit=maximum, cost=cost)


class _Rows:
    def __init__(self, rows):
        self.rows = rows
        self.objects = rows[0]['session'].archive.objects
        self.pipeline=None
        run=rows[0]['session'].run
        if run.parallel and str(run.device).startswith('cuda'):
            import psutil
            from y1.capture_pipeline import CopyPipeline
            from y1.config import FLEET_DEFAULTS
            import os
            workers=int(os.environ.get(FLEET_DEFAULTS['host_workers_environment'],FLEET_DEFAULTS['default_host_workers']))
            if workers<=0:raise ValueError('Invalid host worker count')
            available=int(psutil.virtual_memory().available*run.parallel['memory_fraction'])//workers
            budget=run.parallel['copy_buffer_bytes'] or available
            if budget>available:raise MemoryError('Copy buffer exceeds this worker\'s host RAM share')
            self.pipeline=CopyPipeline(run.device,budget,run.parallel['serializer_workers'],verify=getattr(rows[0]['session'],'verify_copies',False))

    def _emit(self, boundary, tensor, **extra):
        for index, state in enumerate(self.rows):
            if state['old']: continue
            archive = state['session'].archive
            n = len(state['record']['input_ids'])
            def crop(value, selector):
                value = value[index:index+1]
                if selector == 'attention': return value[:, :, :n, :n]
                if selector.startswith('interface_'): return value[:, :, :n]
                return value[:, :n]
            value = crop(tensor, getattr(boundary, 'selector', 'tensor'))
            tensors=[value]+([crop(extra['native'],'tensor'),extra['weight']] if extra else [])
            def consume(values,state=state,archive=archive,boundary=boundary,extra=bool(extra)):
                archive.record,archive.entries,archive.seen=state['record'],state['entries'],state['seen']
                if archive.objects:
                    from y1.io import digest
                    archive.objects.namespace=digest([archive.storage_namespace,state['record'].get('split'),state['record'].get('condition')])
                if extra:archive.write_exact(boundary,values[0],native=values[1],weight=values[2])
                else:archive.write(boundary,values[0])
            if self.pipeline:self.pipeline.submit(tensors,consume)
            else:consume(tensors)

    def write(self, boundary, tensor): self._emit(boundary, tensor)
    def write_exact(self, boundary, tensor, **kwargs): self._emit(boundary, tensor, **kwargs)


@contextmanager
def capture_batch(model, assignments):
    """assignments: (session-or-None, prompt_id, candidate_id), one per row."""
    from y1.cache.cache import Capture, verify_record
    from y1.components import ComponentCapture, ComponentSession, attention_inputs
    if not any(s for s, _, _ in assignments):
        yield
        return
    if any(s is None for s, _, _ in assignments): raise ValueError('Mixed capture modes in a batch')
    first = assignments[0][0]
    if any(type(s) is not type(first) or s.model is not model for s, _, _ in assignments):
        raise ValueError('Batch crosses model/capture semantics')
    rows = []
    for session, prompt, candidate in assignments:
        archive = session.archive
        record = session.metadata[session.per_prompt[prompt][candidate]]
        old = archive.store.get(record['id'])
        if old is not None:
            verify_record(archive.root, old)
            if old['metadata'] != record: raise ValueError('Batch resume metadata mismatch')
        else: archive.begin(record)
        rows.append({'session': session, 'record': record, 'entries': [], 'seen': set(), 'old': old})
    proxy = None
    reservation=None
    writer=first.archive.objects
    if writer is not None and getattr(writer,'asynchronous',False):
        from y1.storage_async import options
        import time
        size=0
        for state in rows:
            if state['old']:continue
            archive=state['session'].archive; record=state['record']
            width=4 if archive.estimate['dtype']=='float32' else 2
            size+=sum(math.prod(s)*width for s in archive.identity['shapes'][record['id']].values()) if 'shapes' in archive.identity else len(record['input_ids'])*archive.estimate['width']*len(archive.estimate['boundaries'])*width
            from y1.storage import chunk_count
            from y1.io import canonical
            shapes=archive.identity.get('shapes',{}).get(record['id'],{b.name:[1,len(record['input_ids']),archive.estimate['width']] for b in state['session'].boundaries})
            selectors={b.name:getattr(b,'selector','tensor') for b in state['session'].boundaries}
            chunks=sum(chunk_count(s,2 if selectors[name].startswith('interface_') or selectors[name]=='attention' else 1,archive.estimate['shard_bytes'],width,archive.objects.policy) for name,s in shapes.items())
            size+=chunks*options()['object_overhead_bytes']+len(canonical(record))
            if 'heads' in archive.identity.get('requested_components',[]):
                cfg=state['session'].config
                size+=cfg.n_layers*cfg.d_model*cfg.n_heads*cfg.head_dim*(4 if archive.identity['compute_dtype']=='float32' else 2)
        reservation=__import__('uuid').uuid4().hex
        if size>writer.policy.spool_bytes:raise MemoryError('One capture batch exceeds the configured durable spool')
        deadline=time.monotonic()+options()['wait_timeout_seconds']
        while not writer.ledger.reserve(reservation,size,writer.policy):
            if time.monotonic()>=deadline:raise TimeoutError('Cannot reserve local capture spool')
            if writer.ledger.pending()[1]:raise OSError('Upload failure blocks new capture')
            time.sleep(options()['poll_seconds'])
        for state in rows:
            if state['session'].archive.objects:state['session'].archive.objects.reservation_id=reservation
    original = getattr(model.config, 'output_attentions', None)
    components = isinstance(first, ComponentSession)
    try:
        proxy=_Rows(rows)
        if components and 'attention' in first.archive.identity['requested_components']:
            model.config.output_attentions = True
        hooks = ComponentCapture(model, first.boundaries, proxy, first.config) if components else Capture(model, first.boundaries, proxy)
        interface = attention_inputs(model, first.boundaries, proxy) if components else nullcontext()
        with interface, hooks: yield
        if proxy.pipeline:proxy.pipeline.close();proxy.pipeline=None
        for state in rows:
            if state['old']: continue
            archive = state['session'].archive
            archive.record, archive.entries, archive.seen = state['record'], state['entries'], state['seen']
            archive.finish({'prompt_id': state['record']['prompt_id'], 'candidate_id': state['record']['candidate_id'], 'score_join': 'scores record with this prompt_id'})
    finally:
        try:
            if proxy is not None and proxy.pipeline:proxy.pipeline.close()
        finally:
            if reservation is not None:writer.ledger.release(reservation)
            for state in rows:
                if state['session'].archive.objects:state['session'].archive.objects.reservation_id=None
            if original is not None: model.config.output_attentions = original


def forward(model, trajectories, pad, device, assignments=None):
    import torch
    width = max(len(t['input_ids']) for t in trajectories)
    ids = torch.full((len(trajectories), width), pad, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for row, trajectory in enumerate(trajectories):
        n = len(trajectory['input_ids'])
        ids[row, :n] = torch.tensor(trajectory['input_ids'], device=device)
        mask[row, :n] = 1
    with torch.inference_mode(), capture_batch(model, assignments) if assignments else nullcontext():
        return model(input_ids=ids, attention_mask=mask, use_cache=False).logits


def evaluate_batch(model, config, run, encodings, records, menus, sessions, keys, pad):
    """Score a declared prompt batch and every candidate, retaining all trajectories."""
    import torch
    from y1.readout.choice import summarize
    from y1.collection import annotate_ce_readout
    results = [None]*len(records)
    # Choice and numeric prompts can share the same prompt forward.
    logits = forward(model, encodings, pad, run.device, [(s, k, None) for s, k in zip(sessions, keys)])
    for i, (record, encoding) in enumerate(zip(records, encodings)):
        if record['labels']:
            results[i] = summarize(logits[i, encoding['answer_position']], encoding['label_ids'])
    del logits
    pending = []
    for row, (record, menu) in enumerate(zip(records, menus)):
        if record['candidates'] or (sessions[row] and run.recording.trajectories == 'all_candidates'):
            pending.extend((row, index) for index in range(len(menu)))
    scores = {i: {} for i, r in enumerate(records) if r['candidates']}
    for batch in resource_batches(model, config, run, pending, lambda item: len(menus[item[0]][item[1]]['input_ids']), run.candidate_batch_size):
        trajectories = [menus[r][c] for r, c in batch]
        assignments = [(sessions[r], keys[r], menus[r][c]['id']) for r, c in batch]
        captured = any(sessions[r] for r, _ in batch) and run.recording.trajectories == 'all_candidates'
        values = forward(model, trajectories, pad, run.device, assignments if captured else None)
        for index, (row, candidate) in enumerate(batch):
            if not records[row]['candidates']: continue
            t = menus[row][candidate]; k = t['prefix_length']; n = len(t['input_ids'])
            if not 0 < k < n: raise ValueError('Invalid continuation mask')
            target = torch.tensor(t['input_ids'][k:n], device=run.device)
            lp = values[index, k-1:n-1].float().log_softmax(-1).gather(-1, target[:, None]).squeeze(-1)
            if not torch.isfinite(lp).all(): raise ValueError('Nonfinite candidate score')
            scores[row][candidate] = (float(lp.sum()), lp.tolist())
        del values
    for row, values in scores.items():
        if set(values) != set(range(len(menus[row]))): raise ValueError('Incomplete candidate menu')
        sums = [values[i][0] for i in range(len(values))]
        results[row] = annotate_ce_readout({'candidates': [t['candidate'] for t in menus[row]],
            'trajectory_ids': [t['id'] for t in menus[row]], 'summed_log_probabilities': sums,
            'token_log_probabilities': [values[i][1] for i in range(len(values))],
            'probabilities': torch.tensor(sums, dtype=torch.float64).softmax(0).tolist()}, records[row])
    return results

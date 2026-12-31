"""Matched-budget DAS instrument fitting; target selection is a separate task."""
from copy import deepcopy
import math

import torch

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest


def patched(kernel, site, pairs, *, instrument=None, gradients=False, donor_sources=None,
            microbatch_size=1, pad_token_id=None, label_logits=False):
    recipients, donors = ([p[side] for p in pairs] for side in ('recipient', 'donor'))
    sources = None
    if donor_sources is not None:
        sources = [donor_sources(row) if callable(donor_sources) else donor_sources[row['id']] for row in donors]
    if microbatch_size > 1:
        return kernel.rotate_batch(recipients, donors, site, pad_token_id=pad_token_id, instrument=instrument,
                                   sources=sources, gradients=gradients, label_logits=label_logits)
    return [kernel.patch(recipient, donor, site, instrument=instrument, gradients=gradients,
                         source=None if sources is None else sources[i], label_logits=label_logits)
            for i, (recipient, donor) in enumerate(zip(recipients, donors, strict=True))]


def train(kernel, site, pairs, *, width, rank, seed, batch_seed, settings, fixture_factory=None,
          resume=None, checkpoint=None, safe_point=None, donor_sources=None, microbatch_size=1,
          pad_token_id=None, accepted=False):
    boundless = settings.get('boundless')
    if not kernel.fixture and (boundless is not None or donor_sources is not None or microbatch_size != 1) and not accepted:
        raise Blocked('Optimized study DAS requires admitted execution')
    if (type(microbatch_size) is not int or not 1 <= microbatch_size <= settings['batch_size']
            or (microbatch_size > 1 and (type(pad_token_id) is not int or pad_token_id < 0))):
        raise ValueError('Invalid DAS microbatch or padding configuration')
    if not pairs or rank <= 0 or rank > width:
        raise ValueError('Nonempty training pairs and valid rank required')
    allowed = {'fixture'} if kernel.fixture else {'train'}
    if any(p[k]['split'] not in allowed for p in pairs for k in ('recipient', 'donor')):
        raise Blocked('DAS optimization cannot consume validation/test outcomes')
    if any(not 0 <= p['target_p_a'] <= 1 for p in pairs):
        raise ValueError('Frozen conditional target probabilities required')
    if fixture_factory is not None and not kernel.fixture:
        raise Blocked('Study DAS requires the pinned pyvene instrument')
    if boundless is not None:
        from econ_mechanistic.stage2a.boundless import Boundless

        parameters = {'temperature_start', 'temperature_end', 'boundary_penalty'}
        rates = {'rotation_lr', 'boundary_lr'}
        if (set(boundless) not in (parameters, parameters | rates)
                or (not kernel.fixture and not rates <= set(boundless))
                or fixture_factory is not None
                or not all(type(v) in (int, float) and math.isfinite(v) for v in boundless.values())
                or not boundless['temperature_start'] >= boundless['temperature_end'] > 0
                or boundless['boundary_penalty'] < 0 or any(boundless.get(key, 1) <= 0 for key in rates)):
            raise ValueError('Declare valid Boundless temperature, penalty and optimizer settings')
        fixture_factory = lambda: Boundless(width)
    if fixture_factory is None:
        from pyvene import LowRankRotatedSpaceIntervention
        fixture_factory = lambda: LowRankRotatedSpaceIntervention(embed_dim=width, low_rank_dimension=rank)
    device = next(kernel.model.parameters()).device
    cuda_devices = [device.index or 0] if device.type == 'cuda' else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(seed)
        instrument = fixture_factory().to(device)
    options = settings['optimizer']
    if options['name'] != 'Adam':
        raise ValueError('Unsupported recorded DAS optimizer')
    groups = [p for p in instrument.parameters() if p.requires_grad]
    if boundless is not None and 'boundary_lr' in boundless:
        boundary = instrument.rotation.get_boundary_parameters()
        groups = [{'params': [p for p in groups if p is not boundary], 'lr': boundless['rotation_lr']},
                  {'params': [boundary], 'lr': boundless['boundary_lr']}]
    optimizer = torch.optim.Adam(groups, lr=options['lr'], betas=tuple(options['betas']),
                                 eps=options['eps'], weight_decay=options['weight_decay'])
    generator = torch.Generator().manual_seed(batch_seed)
    identity_inputs = {'revision': kernel.revision, 'site': vars(site), 'pairs': pairs, 'width': width,
                       'rank': rank, 'seed': seed, 'batch_seed': batch_seed, 'settings': settings}
    if donor_sources is not None:
        identity_inputs['cached_donors'] = getattr(donor_sources, 'identity', True)
    if microbatch_size != 1:
        identity_inputs['microbatch'] = [microbatch_size, pad_token_id]
    identity = digest(identity_inputs)
    losses, orders = [], [torch.randperm(len(pairs), generator=generator).tolist() for _ in range(settings['epochs'])]
    next_batch = 0
    if resume is not None:
        if resume.get('identity_sha256') != identity or resume.get('orders') != orders:
            raise Blocked('DAS resume inputs or procedure changed')
        instrument.load_state_dict(resume['instrument'])
        optimizer.load_state_dict(resume['optimizer'])
        losses = deepcopy(resume['losses']); next_batch = resume['next_batch']
        if type(next_batch) is not int or next_batch != len(losses):
            raise Blocked('Invalid DAS safe-point frontier')
    total_batches = settings['epochs']*((len(pairs)+settings['batch_size']-1)//settings['batch_size'])
    batch_index = 0
    for epoch in range(settings['epochs']):
        order = orders[epoch]
        for start in range(0, len(order), settings['batch_size']):
            if batch_index < next_batch:
                batch_index += 1
                continue
            if safe_point:
                safe_point()
            batch = order[start:start+settings['batch_size']]
            optimizer.zero_grad(set_to_none=True)
            if boundless is not None:
                instrument.prepare_batch(batch_index, total_batches, boundless)
            total = 0.
            for offset in range(0, len(batch), microbatch_size):
                items = [pairs[i] for i in batch[offset:offset+microbatch_size]]
                readouts = patched(kernel, site, items, instrument=instrument, gradients=True,
                                   donor_sources=donor_sources, microbatch_size=microbatch_size,
                                   pad_token_id=pad_token_id)
                gaps = torch.stack([r['gap'] for r in readouts])
                targets = gaps.new_tensor([p['target_p_a'] for p in items])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(gaps, targets, reduction='sum')
                if not torch.isfinite(loss):
                    raise Blocked('Nonfinite DAS loss')
                (loss/len(batch)).backward()
                total += loss.detach().item()/len(batch)
            if boundless is not None:
                penalty = instrument.penalty(boundless)
                penalty.backward()
                total += penalty.detach().item()
            if any(p.grad is not None for p in kernel.model.parameters()):
                raise RuntimeError('DAS produced language-model gradients')
            norm = torch.nn.utils.clip_grad_norm_(instrument.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            losses.append({'epoch': epoch, 'loss': total, 'gradient_norm': float(norm)})
            batch_index += 1
            if checkpoint:
                checkpoint({'identity_sha256': identity, 'orders': orders, 'next_batch': batch_index,
                            'instrument': deepcopy(instrument.state_dict()),
                            'optimizer': deepcopy(optimizer.state_dict()), 'losses': deepcopy(losses)})
    if next_batch > batch_index:
        raise Blocked('DAS resume frontier exceeds declared training')
    return instrument, {'seed': seed, 'batch_seed': batch_seed, 'rank': rank, 'losses': losses, 'batch_orders': orders,
                        'optimizer_state': optimizer.state_dict(), 'fixture': kernel.fixture}

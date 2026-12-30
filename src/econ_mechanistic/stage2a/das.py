"""Matched-budget DAS instrument fitting; target selection is a separate task."""
import torch
from copy import deepcopy

from econ_interp.shared.guards import Blocked
from econ_interp.shared.io import digest


def train(kernel, site, pairs, *, width, rank, seed, batch_seed, settings, fixture_factory=None,
          resume=None, checkpoint=None, safe_point=None, donor_sources=None):
    boundless = settings.get('boundless')
    if donor_sources is not None and not kernel.fixture:
        raise Blocked('Cached DAS donor states currently require a fixture kernel')
    if boundless is not None and (not kernel.fixture or fixture_factory is not None):
        raise Blocked('Boundless training is enabled on fixtures pending study acceptance')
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

        if set(boundless) != {'temperature_start', 'temperature_end', 'boundary_penalty'}:
            raise ValueError('Declare the Boundless fixture temperature schedule and boundary penalty')
        if not (boundless['temperature_start'] >= boundless['temperature_end'] > 0 and boundless['boundary_penalty'] >= 0):
            raise ValueError('Invalid Boundless fixture schedule or boundary penalty')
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
    optimizer = torch.optim.Adam([p for p in instrument.parameters() if p.requires_grad], lr=options['lr'], betas=tuple(options['betas']),
                                 eps=options['eps'], weight_decay=options['weight_decay'])
    generator = torch.Generator().manual_seed(batch_seed)
    identity_inputs = {'revision': kernel.revision, 'site': vars(site), 'pairs': pairs, 'width': width,
                       'rank': rank, 'seed': seed, 'batch_seed': batch_seed, 'settings': settings}
    if donor_sources is not None:
        identity_inputs['cached_donors'] = True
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
            for index in batch:
                pair = pairs[index]
                cached = {} if donor_sources is None else {'source': donor_sources[pair['donor']['id']]}
                result = kernel.patch(pair['recipient'], pair['donor'], site,
                                      instrument=instrument, gradients=True, **cached)
                target = result['gap'].new_tensor(pair['target_p_a'])
                loss = torch.nn.functional.binary_cross_entropy_with_logits(result['gap'], target)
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

"""Configured auxiliary TopK SAE; reconstruction is not causal acceptance."""
import torch

from econ_interp.shared.guards import Blocked


class TopKSAE(torch.nn.Module):
    def __init__(self, width, expansion, k):
        super().__init__()
        hidden = width * expansion
        if not 0 < k <= hidden:
            raise ValueError('TopK must fit the configured dictionary')
        self.k = k
        self.encoder = torch.nn.Linear(width, hidden)
        self.decoder = torch.nn.Linear(hidden, width, bias=False)
        self.bias = torch.nn.Parameter(torch.zeros(width))
        self.register_buffer('center', torch.zeros(width))
        self.register_buffer('scale', torch.ones(()))
        self.normalize_decoder()

    def normalize_decoder(self):
        with torch.no_grad():
            norm = self.decoder.weight.norm(dim=0, keepdim=True)
            if torch.any(norm == 0):
                raise ValueError('Zero decoder direction')
            self.decoder.weight.div_(norm)

    def encode(self, raw):
        normalized = (raw-self.center)/self.scale
        dense = torch.relu(self.encoder(normalized-self.bias))
        values, indices = dense.topk(self.k, dim=-1)
        return torch.zeros_like(dense).scatter(-1, indices, values)

    def decode(self, sparse):
        return (self.decoder(sparse)+self.bias)*self.scale+self.center

    def forward(self, raw):
        return self.decode(self.encode(raw))


def fit(train, validation, *, train_clusters, validation_clusters, seed, settings):
    if set(train_clusters) & set(validation_clusters):
        raise Blocked('SAE fit/validation dependency clusters overlap')
    if len(train) != len(train_clusters) or len(validation) != len(validation_clusters):
        raise ValueError('SAE corpus/cluster alignment mismatch')
    if train.ndim != 2 or validation.ndim != 2 or train.shape[1] != validation.shape[1]:
        raise ValueError('SAE corpus must contain same-hook residual vectors')
    if len(train) < 2 or len(validation) < 2 or not torch.isfinite(train).all() or not torch.isfinite(validation).all():
        raise ValueError('Finite nonempty fit/validation corpora required')
    train, validation = train.float(), validation.float()
    devices = [train.device.index or 0] if train.device.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        model = TopKSAE(train.shape[1], settings['dictionary_width_multiplier'], settings['k']).to(train.device)
    with torch.no_grad():
        model.center.copy_(train.mean(dim=0))
        scale = ((train-model.center).square().mean()).sqrt()
        if scale <= 0:
            raise Blocked('Constant SAE corpus')
        model.scale.copy_(scale)
    opt = settings['optimizer']
    if opt['name'] != 'Adam':
        raise ValueError('Unsupported SAE optimizer')
    optimizer = torch.optim.Adam(model.parameters(), lr=opt['lr'], betas=tuple(opt['betas']),
                                 eps=opt['eps'], weight_decay=opt['weight_decay'])
    rng = torch.Generator().manual_seed(seed)
    losses = []
    for epoch in range(settings['epochs']):
        order = torch.randperm(len(train), generator=rng)
        for offset in range(0, len(train), settings['batch_size']):
            batch = train[order[offset:offset+settings['batch_size']].to(train.device)]
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(batch)-batch)/model.scale).square().mean()
            if not torch.isfinite(loss):
                raise Blocked('Nonfinite SAE loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), settings['gradient_clip_norm'], error_if_nonfinite=True)
            optimizer.step()
            model.normalize_decoder()
            losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        error = (model(validation)-validation).square().sum()
        variance = (validation-validation.mean(dim=0)).square().sum()
        ev = float(1-error/variance) if variance > 0 else None
    return model, {'seed': seed, 'losses': losses, 'validation_explained_variance': ev,
                   'status': 'RECONSTRUCTION_ONLY_LIVE_FIDELITY_PENDING', 'scientific_pass': False}

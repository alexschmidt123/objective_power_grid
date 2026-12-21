"""Soft MoE over causal history encodings, with a matched ordered uniform policy."""
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .soft_moe import BenchmarkSoftMoE


class HistoryRouter(nn.Module):
    """One score table for token dispatch and expert combination."""
    def __init__(self, width, mixing):
        super().__init__()
        if mixing not in ('full', 'uniform', 'dispatch', 'combine'):
            raise ValueError(mixing)
        self.mixing = mixing
        if mixing != 'uniform':
            # Zero logits give equal weights. Independent experts break symmetry.
            self.phi = nn.Parameter(torch.zeros(width, 4))

    def forward(self, x, force_uniform=False):
        mode = 'uniform' if force_uniform else self.mixing
        shape = (*x.shape[:2], 4)
        if mode != 'uniform':
            scores = F.layer_norm(x, (x.size(-1),)) @ self.phi
        d = (scores.softmax(1) if mode in ('full', 'dispatch')
             else x.new_full(shape, 1 / x.size(1)))
        c = (scores.softmax(2) if mode in ('full', 'combine')
             else x.new_full(shape, .25))
        return d, c


class HistorySoftMoE(BenchmarkSoftMoE):
    """Use the existing benchmark state, observation and feasibility interface.

    Each token summarizes an ordered prefix. The last token selects the
    action. Earlier prefixes can change what each expert receives.
    """
    def __init__(self, benchmark, horizon, expert_seeds, *, mixing='full', width=128):
        # Reuse the interface without constructing the older pair encoder.
        nn.Module.__init__(self)
        self.benchmark = benchmark
        self.horizon = horizon
        self.token_dim = benchmark.action_dim + benchmark.obs_dim
        if min(horizon, width, self.token_dim, benchmark.action_dim) < 1:
            raise ValueError('Positive dimensions required')
        if len(expert_seeds) != 4 or len(set(expert_seeds)) != 4:
            raise ValueError('Four distinct expert seeds required')
        self.stage = nn.Linear(horizon + (horizon - 1) * self.token_dim, width)
        self.encoder = nn.Sequential(nn.ReLU(), nn.Linear(width, width), nn.ReLU())
        self.experts = nn.ModuleList()
        for seed in expert_seeds:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.experts.append(nn.Sequential(
                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                    nn.LayerNorm(width, elementwise_affine=False)))
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(),
                                  nn.Linear(32, benchmark.action_dim))
        self.router = HistoryRouter(width, mixing)
        self.control = 'primary'

    def history_states(self, prefix):
        """Exactly a stage one-hot and zero-padded, ordered history MLP.

        Factor the affine layer into a stage column and a running sum of
        the observations' position-specific projections. No future tokens.
        """
        if prefix.ndim != 3 or prefix.size(2) != self.token_dim:
            raise ValueError('Expected batch, completed steps, token dimension')
        b, t, d = prefix.shape
        h = self.horizon
        if t >= h:
            raise ValueError('Design horizon exhausted')
        w = self.stage.weight
        base = w[:, :t + 1].T + self.stage.bias
        if not t:
            return self.encoder(base).expand(b, 1, -1)
        blocks = w[:, h:h + t*d].reshape(len(w), t, d)
        parts = torch.einsum('btd,wtd->btw', prefix, blocks)
        return self.encoder(base + F.pad(parts.cumsum(1), (0, 0, 1, 0)))

    def forward(self, prefix, *, intervention=None, force_uniform=False):
        states = self.history_states(prefix)
        current = states[:, -1:]
        # D.T @ X = current + (D - uniform).T @ states.
        # The full current history survives even with uniform dispatch.
        x = current + (states - states.mean(1, keepdim=True))
        d, c = self.router(x, force_uniform or self.control == 'uniform')
        if self.control == 'shuffled':
            d, c = d.roll(1, 0), c.roll(1, 0)
        slots = d.transpose(1, 2) @ x
        if self.control in ('e1', 'e2', 'e3', 'e4'):
            i = int(self.control[-1]) - 1
            return self.head(self.experts[i](slots[:, i])), {}
        features = torch.stack([e(slots[:, i]) for i, e in enumerate(self.experts)], 1)
        weights = c[:, -1]
        if intervention is not None:
            weights = intervention(weights)
        mixed = (weights.unsqueeze(-1) * features).sum(1)
        return self.head(mixed), dict(g=weights, responses=features.unbind(1),
            slots=slots.detach(), dispatch=d.detach(), combine=c.detach())


class LocationSoftMoE(HistorySoftMoE):
    """Raw location coordinates and responses in the historical encoder units."""
    def __init__(self, model, horizon, uniform, cfg):
        mode = cfg['mixing']
        if cfg['architecture'] != 'history_soft_moe' or mode not in ('uniform', 'full'):
            raise ValueError('Expected a history Soft MoE training configuration')
        if (uniform != (mode == 'uniform') or cfg['objective'] != 'terminal_spce_only'
                or cfg['estimators'] != ['spce'] or cfg['slots_per_expert'] != 1
                or cfg['token_width'] != 128 or cfg['uniform_updates'] or cfg['guided_updates']
                or cfg['actor_gradient'] != 'pathwise_terminal_spce'
                or any(cfg[k] for k in ('router_sigma_start', 'router_sigma_end', 'deployment_sigma'))):
            raise ValueError('Incompatible history Soft MoE settings')
        super().__init__(model.benchmark, horizon, cfg['expert_seeds'], mixing=mode)
        self.model, self.uniform = model, uniform
        self.calls = Counter()
        self.phase = 'joint'
        self.initialization_receipt = dict(inherited_checkpoints=0, expert_seeds=cfg['expert_seeds'],
            objective=cfg['objective'], mixing=mode, slots_per_expert=1,
            actor_gradient=cfg['actor_gradient'], teacher=False, critic=False,
            architecture=cfg['architecture'], router_initialization='none' if uniform else 'zero_logits')

    def history_states(self, prefix):
        a = self.benchmark.action_dim
        raw = torch.cat((prefix[..., :a] * self.benchmark.action_scale,
                         prefix[..., a:] * self.benchmark.obs_scale), -1)
        return super().history_states(raw)

    def design_parameters(self):
        return [p for k, p in self.named_parameters() if not k.startswith('router.')]

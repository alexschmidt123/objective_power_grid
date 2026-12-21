"""Sequential experimental design with Puigcerver et al. (ICLR 2024), Algorithm 1.

Each batch element is a separate group. Only completed measurements are
encoded. There is one slot per specialist. No learned action proposals,
routing noise, cross-episode attention or separately fitted gate.
"""
from collections import Counter
import math

import torch
from torch import nn


def unit(x, axis):
    return x * torch.rsqrt(x.square().sum(dim=axis, keepdim=True) + 1e-6)


class SoftRouter(nn.Module):
    """Normalized V-MoE scores. D sums over pairs, C sums over slots."""
    def __init__(self, width, mixing):
        super().__init__()
        if mixing not in ('full', 'uniform', 'dispatch', 'combine'):
            raise ValueError(mixing)
        self.mixing = mixing
        if mixing != 'uniform':
            self.phi = nn.Parameter(torch.empty(width, 4))
            # LeCun normal with variance correction for truncation at two SDs.
            std = 1 / (math.sqrt(width) * .8796256610342398)
            nn.init.trunc_normal_(self.phi, std=std, a=-2*std, b=2*std)
            self.scale = nn.Parameter(torch.ones(()))

    def forward(self, x, force_uniform=False):
        if x.ndim != 3 or x.size(1) == 0:
            raise ValueError('Expected nonempty, unpadded per-episode prefixes')
        mode = 'uniform' if force_uniform else self.mixing
        shape = (*x.shape[:2], 4)
        if mode != 'uniform':
            logits = self.scale * (unit(x, -1) @ unit(self.phi, 0))
        d = (logits.softmax(1) if mode in ('full', 'dispatch')
             else x.new_full(shape, 1 / x.size(1)))
        c = (logits.softmax(2) if mode in ('full', 'combine')
             else x.new_full(shape, .25))
        return d, c


class SequentialSoftMoE(nn.Module):
    """Application-independent policy over an unpadded, observed prefix.

    Input: [episode, completed steps, token_dim]. Returns unconstrained
    action scores and diagnostics. The application enforces feasibility.
    """
    def __init__(self, token_dim, output_dim, horizon, expert_seeds, *,
                 mixing='full', ordered=False, width=128):
        super().__init__()
        if len(expert_seeds) != 4 or len(set(expert_seeds)) != 4:
            raise ValueError('Four distinct expert seeds required')
        if min(token_dim, output_dim, horizon, width) < 1:
            raise ValueError('Positive input/output dimensions, horizon and width required')
        self.horizon, self.token_dim = horizon, token_dim
        self.encoder = nn.Sequential(nn.Linear(token_dim, width), nn.ReLU(), nn.Linear(width, width))
        self.stage = nn.Embedding(horizon, width)
        nn.init.normal_(self.stage.weight, std=1/math.sqrt(width))
        # Position must interact nonlinearly with content before averaging,
        # including in the uniform arm of an order-sensitive application.
        if ordered:
            self.position = nn.Embedding(horizon, width)
            nn.init.normal_(self.position.weight, std=1/math.sqrt(width))
        else:
            self.position = None
        self.experts = nn.ModuleList()
        for seed in expert_seeds:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.experts.append(nn.Sequential(
                    nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(),
                    nn.LayerNorm(width, elementwise_affine=False)))
        self.head = nn.Sequential(nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, output_dim))
        self.control = 'primary'
        # Construct the router last to preserve paired initialization.
        self.router = SoftRouter(width, mixing)

    def forward(self, prefix, *, intervention=None, force_uniform=False):
        if prefix.ndim != 3 or prefix.shape[-1] != self.token_dim:
            raise ValueError('Expected a batch of complete observed tokens')
        t = prefix.shape[1]
        if t >= self.horizon:
            raise ValueError('Design horizon exhausted')
        context = self.stage.weight[t].view(1, 1, -1)
        x = self.encoder(prefix) + context if t else context.expand(len(prefix), 1, -1)
        if t and self.position is not None:
            x = torch.nn.functional.silu(x + self.position.weight[:t])
        d, c = self.router(x, force_uniform or self.control == 'uniform')
        if self.control == 'shuffled':
            # Diagnostic only. Retain own tokens and shift both weight matrices.
            d, c = d.roll(1, 0), c.roll(1, 0)
        slots = d.transpose(1, 2) @ x
        if self.control in ('e1', 'e2', 'e3', 'e4'):
            k = int(self.control[-1]) - 1
            feature = self.experts[k](slots[:, k])
            return self.head(feature), {}
        features = torch.stack([expert(slots[:, i]) for i, expert in enumerate(self.experts)], 1)
        # Mean over combined tokens. By linearity mean(C @ F) = mean(C) @ F.
        weights = c.mean(1)
        if intervention is not None:
            weights = intervention(weights)
        mixed = (weights.unsqueeze(-1) * features).sum(1)
        action = self.head(mixed)
        return action, dict(g=weights, responses=features.unbind(1), slots=slots.detach(),
                            dispatch=d.detach(), combine=c.detach())


class BenchmarkSoftMoE(SequentialSoftMoE):
    """Adapter for the project's continuous Benchmark API; no simulator state."""
    def __init__(self, benchmark, horizon, expert_seeds, *, ordered, mixing='full', width=128):
        super().__init__(benchmark.action_dim + benchmark.obs_dim,
                         benchmark.action_dim, horizon, expert_seeds, mixing=mixing,
                         ordered=ordered, width=width)
        self.benchmark = benchmark

    def token(self, action, observation):
        return torch.cat((self.benchmark.encode_action(action),
                          observation / self.benchmark.obs_scale), -1)

    def initial(self, batch):
        ref = self.stage.weight
        # The generic trajectory interface reserves a second state for belief.
        return ref.new_zeros(batch, 0, self.token_dim), ref.new_empty(batch, 0)

    def observe(self, state, token):
        return torch.cat((state[0], token[:, None]), 1), state[1]

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        if state[0].size(1) != t or len(history) != t:
            raise ValueError('Only the observed prefix is allowed')
        raw, info = self(state[0], intervention=intervention, force_uniform=force_uniform)
        return self.benchmark.feasible(raw, history, self.horizon), info


class LocationSoftMoE(BenchmarkSoftMoE):
    """Adapter for the location trainer. All expert roles are learned."""
    def design_parameters(self):
        return [p for k, p in self.named_parameters() if not k.startswith('router.')]

    def __init__(self, model, horizon, uniform, cfg):
        mode = cfg['mixing']
        if cfg.get('objective') != 'terminal_spce_only' or cfg['estimators'] != ['spce']:
            raise ValueError('Only the terminal contrastive objective is supported')
        if uniform != (mode == 'uniform'):
            raise ValueError('Uniform config and method must agree')
        if (cfg['slots_per_expert'] != 1 or cfg['token_width'] != 128
                or cfg['uniform_updates'] or cfg['guided_updates']
                or cfg['actor_gradient'] != 'pathwise_terminal_spce'
                or any(cfg[k] for k in ('router_sigma_start','router_sigma_end','deployment_sigma'))):
            raise ValueError('Incompatible Soft MoE settings')
        seeds = cfg['expert_seeds']
        super().__init__(model.benchmark, horizon, seeds, ordered=False, mixing=mode)
        self.model, self.uniform = model, uniform
        self.calls = Counter()
        self.phase = 'joint'
        self.initialization_receipt = dict(inherited_checkpoints=0, expert_seeds=seeds,
            objective='terminal_spce_only', mixing=mode, slots_per_expert=1,
            actor_gradient=cfg['actor_gradient'], teacher=False, critic=False,
            router_initialization='none' if uniform else 'lecun_normal_scale_one')

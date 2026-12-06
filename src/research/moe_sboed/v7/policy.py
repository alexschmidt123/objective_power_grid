"""Four explicit design strategies, one soft router, and a categorical design policy."""
import math
from collections import Counter

import torch
from torch import nn

from src.research.moe_sboed.v6.staged_information import CubatureBelief
from .strategies import Continuation, inverse_cdf, strategy_values


class StrategyPolicy(nn.Module):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__()
        self.model, self.horizon, self.uniform = model, horizon, uniform
        self.phase = 'joint'
        self.calls = Counter()
        self.belief = CubatureBelief(model, cfg['posterior_width'], cfg['components'])
        self.register_buffer('cutpoints', torch.tensor(cfg['observation_cutpoints'], dtype=torch.double))
        self.continuation = Continuation(len(self.cutpoints) + 1)
        # One shared, bounded temperature can change decisiveness, but confers
        # no expert-specific weight and cannot reverse an individual ranking.
        self.log_temperature = nn.Parameter(torch.zeros(()))
        self.router = nn.Sequential(nn.Linear(cfg['posterior_width'] + 9, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        basis = torch.tensor([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]], dtype=torch.double)
        self.register_buffer('basis', basis / basis.norm(dim=0))
        def sobol(dim, count, seed):
            return torch.quasirandom.SobolEngine(dim, scramble=True, seed=seed).draw(count, dtype=torch.double)
        self.register_buffer('slate', sobol(model.design_dim, cfg['candidates'], cfg['slate_seed']))
        self.register_buffer('scenarios', sobol(horizon, cfg['scenarios'], cfg['scenario_seed']))
        self.initialization_receipt = dict(inherited_checkpoints=0, expert_roles=[
            'immediate', 'two_step_open_loop', 'two_step_adaptive', 'remaining_adaptive'],
            slate_seed=cfg['slate_seed'], scenario_seed=cfg['scenario_seed'])

    def initial(self, batch):
        hidden = self.log_temperature.new_zeros(batch, self.belief.encoder.hidden_size)
        return hidden[:, :0], hidden

    @torch.no_grad()
    def observe(self, state, token):
        _, hidden = self.belief.encoder(token[:, None], state[1].unsqueeze(0).contiguous())
        return state[0], hidden[0]

    @torch.no_grad()
    def plan(self, hidden, t, shift):
        # One randomized feasible slate per episode, shared across experts and suffixes.
        u = (self.slate[None] + shift[:, None]).remainder(1).clamp(1e-12, 1-1e-12)
        candidates = self.model.feasible(u.logit(), [])
        nodes, lw = self.belief.integration(hidden, t)
        w = lw.exp()
        mu = self.model.mean(nodes[:, None], candidates[:, :, None]).squeeze(-1)
        center = (mu * w[:, None]).sum(-1, keepdim=True)
        spread = ((w[:, None] * (mu-center).square()).sum(-1, keepdim=True) + self.model.sigma**2).sqrt()
        edges = center + spread * self.cutpoints
        cdf = torch.special.ndtr((edges[:, :, None] - mu[..., None]) / self.model.sigma)
        zero = torch.zeros_like(cdf[..., :1])
        channel = torch.cat((zero, cdf, torch.ones_like(zero)), -1).diff(dim=-1)
        self.calls['expert_predictive_means'] += mu.numel()
        self.calls['expert_gaussian_cdfs'] += cdf.numel()
        values, inputs = strategy_values(w, channel, self.horizon-t, self.horizon,
                                         self.continuation, self.scenarios, self.calls)
        return candidates, values, inputs

    def step(self, state, history, t, eps, sigma, intervention=None, force_uniform=False):
        hidden = state[1]
        if eps is None or eps.shape != (len(hidden), 4 + self.model.design_dim):
            raise ValueError('V7 requires explicit routing, categorical and slate randomness')
        candidates, values, plan_inputs = self.plan(hidden, t, eps[:, 4:])
        rem = hidden.new_full((len(hidden), 1), (self.horizon-t)/self.horizon)
        inputs = torch.cat((hidden, values.mean(-1), values.std(-1, unbiased=False), rem), -1)
        gates = hidden.new_full((len(hidden), 4), .25)
        if not (self.uniform or force_uniform):
            with torch.no_grad():
                gates = ((self.router(inputs) + sigma*eps[:, :3]) @ self.basis.T).softmax(-1)
        if intervention is not None:
            gates = intervention(gates)
        # Softmax is invariant to per-strategy offsets and gives each expert
        # total preference mass one. Utilities share one temperature in nats.
        temperature = (math.log(2.) * self.log_temperature.tanh()).exp()
        preferences = (values / temperature).softmax(-1)
        probabilities = (gates.detach()[:, :, None] * preferences).sum(1)
        which = inverse_cdf(probabilities.detach(), eps[:, 3])
        rows = torch.arange(len(hidden), device=hidden.device)
        return candidates[rows, which], dict(
            inputs=inputs.detach(), g=gates.detach(), responses=values.unbind(1),
            action_logprob=probabilities[rows, which].log(), plan_inputs=plan_inputs,
            expert_choice_prob=preferences.detach().gather(2, which[:,None,None].expand(-1,4,1)).squeeze(-1),
            full_value=values[:, 3], selected=which)

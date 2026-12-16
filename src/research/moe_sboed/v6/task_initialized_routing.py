"""Prior-predictive initialization and history-conditioned soft routing for location finding."""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def initialize_experts(encoder, experts, horizon, hypothesis_seed):
    """Align private output channels to four Bayesian readouts, once, before training.

    Use the existing auxiliary hypotheses and a fixed 3-by-3 prior-scale grid.
    Two equally weighted noise quadrature nodes reproduce the observation variance.
    No evaluation samples, stored trajectories or fitted prior policies enter here.
    """
    ref = encoder[0].weight
    theta = torch.as_tensor(np.random.default_rng(hypothesis_seed).standard_normal((16, 2, 2)),
                            device=ref.device, dtype=torch.float64)
    axis = theta.new_tensor([-1., 0., 1.])
    grid = torch.cartesian_prod(axis, axis)
    means = (.1 + ((grid[:, None, None] - theta).square().sum(-1) + 1e-4).reciprocal().sum(-1)).log()
    y = (means[..., None] + theta.new_tensor([-.5, .5])).reshape(len(grid), -1)
    ll = -2 * (y[..., None] - means[:, None]).square()
    ll = ll.flatten(0, 1)
    prob = ll.softmax(-1)
    x = ref.new_zeros(len(prob), encoder[0].in_features)
    x[:, 1] = 1
    x[:, horizon:horizon+2] = grid.repeat_interleave(y.size(1), 0).to(ref)
    x[:, horizon + 2*(horizon-1)] = y.flatten().to(ref)

    bins = torch.bucketize(theta.contiguous(), axis)
    occupancy = F.one_hot(bins[..., 0]*4 + bins[..., 1], 16).to(theta).mean(1)
    dx, dy = (theta[:, 0]-theta[:, 1]).unbind(-1)
    moments = torch.cat((theta.mean(1)*math.sqrt(2), torch.stack((
        (dx.square()-2)/math.sqrt(8), dx*dy/2, (dy.square()-2)/math.sqrt(8)), -1)), -1)
    variance = (prob @ means.square().T - (prob @ means.T).square()).clamp_min(0)
    # Gaussian maximum-entropy upper bound, used only as a planning-task initializer.
    opportunity = .5 * torch.log1p(variance.amax(-1, keepdim=True)/.25)
    targets = (prob @ occupancy, ((ll[:, ::2]-ll[:, 1::2])/10).clamp(-5, 5),
               prob @ moments, opportunity)

    encoded = encoder(x)
    counts = []
    for expert, target in zip(experts, targets):
        hidden = expert[1](expert[0](encoded)).double()
        centered = hidden - hidden.mean(0)
        gram = centered.T @ centered
        reg = gram.diag().mean().clamp_min(1e-12)
        rhs = centered.T @ (target - target.mean(0))
        directions = torch.linalg.solve(gram + reg * torch.eye(len(gram), device=gram.device,
                                                               dtype=gram.dtype), rhs).T
        directions = directions[directions.norm(dim=-1) > 1e-10]
        layer = expert[2]
        n = len(directions)
        unit = F.normalize(directions, dim=-1)
        rows = torch.cat((unit, -unit)) * layer.weight[:2*n].double().norm(dim=-1, keepdim=True)
        layer.weight[:2*n].copy_(rows)
        layer.bias[:2*n].copy_(-(rows @ hidden.mean(0)))
        counts.append(n)
    return dict(aligned_directions=counts, prior_hypotheses=len(theta), predictive_mean_queries=means.numel(),
                likelihood_evaluations=ll.numel(), deterministic_one_step_cases=len(prob),
                fresh_training_episodes=0, inherited_checkpoints=0)


LOCATION_PROBE_SCALE = 4.0


def design_shifts(features, head, feasible):
    """One batched head call for uniform and four double-odds soft preferences."""
    g = features.new_full((5, 4), .2)
    g[0] = .25
    g[1:].diagonal().fill_(.4)
    slots = (features.unsqueeze(-3) * g[..., None]).flatten(-2)
    actions = feasible(head(slots))
    return ((actions[..., 1:, :] - actions[..., :1, :]) / LOCATION_PROBE_SCALE).flatten(-2)


class EffectRouter(nn.Module):
    """Score how each soft change in design aligns with a history-dependent direction."""
    def __init__(self, state_width, basis):
        super().__init__()
        self.read = nn.Sequential(nn.Linear(state_width, 64), nn.SiLU(), nn.Linear(64, 6))
        nn.init.zeros_(self.read[-1].weight)
        nn.init.zeros_(self.read[-1].bias)
        self.register_buffer('basis', basis.detach().clone(), persistent=False)

    def forward(self, inputs):
        state, shifts = inputs[..., :-8], inputs[..., -8:].unflatten(-1, (4, 2))
        base, direction = self.read(state).split((4, 2), -1)
        logits = base + (shifts * direction.unsqueeze(-2)).sum(-1)
        return (10 * torch.tanh(logits/10)) @ self.basis


class RelativeFeatureRouter(nn.Module):
    """Score the same type of intervention for every expert at a given history."""

    def __init__(self, state_width, basis, *, quadratic=False):
        super().__init__()
        self.state_width = state_width
        self.quadratic = quadratic
        self.query = nn.Sequential(nn.Linear(state_width, 64), nn.SiLU(), nn.Linear(64, 133 if quadratic else 130))
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)
        self.register_buffer('basis', basis.detach().clone(), persistent=False)

    def forward(self, inputs):
        context, features, shifts = inputs.split((self.state_width, 4 * 128, 4 * 2), dim=-1)
        vectors = features.unflatten(-1, (4, 128))
        relative = vectors - vectors.mean(dim=-2, keepdim=True)
        readout = self.query(context)
        direction, physical = readout[..., :128], readout[..., 128:130]
        scores = (relative * direction.unsqueeze(-2)).sum(-1) / math.sqrt(128)
        shifts = shifts.unflatten(-1, (4, 2))
        scores = scores + (shifts * physical.unsqueeze(-2)).sum(-1)
        if self.quadratic:
            # design_shifts returns displacements divided by the location bound.
            dx, dy = (LOCATION_PROBE_SCALE * shifts).unbind(-1)
            terms = torch.stack((dx.square(), 2 * dx * dy, dy.square()), dim=-1)
            scores = scores + (terms * readout[..., 130:].unsqueeze(-2)).sum(-1)
        return (10 * torch.tanh(scores / 10)) @ self.basis


def shared_feature_head():
    return nn.Sequential(nn.Linear(128, 32), nn.ReLU(), nn.Linear(32, 2))


def sum_expert_slots(slots):
    return slots.unflatten(-1, (4, 128)).sum(-2)

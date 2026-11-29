"""Causal scientific views for the two-source location policy."""
import itertools
import math
from typing import NamedTuple

import torch
from torch import nn

from src.research.moe_sboed.v6.local_precision import signal_jacobian
from src.research.moe_sboed.v6.policy import METHODS
from src.research.policies import mlp


class History(NamedTuple):
    encoded: torch.Tensor
    means: torch.Tensor
    covariance: torch.Tensor
    log_weights: torch.Tensor
    views: tuple


def symmetric_entries(matrix):
    return torch.stack((matrix[..., 0, 0], matrix[..., 0, 1], matrix[..., 1, 1]), -1)


def average(weights, values):
    return (weights.unsqueeze(-1) * values).sum(1)


def invariant_moments(means, cov):
    """Conditional moments of midpoint and half-separation under each component."""
    a, b = means.split(2, dim=-1)
    center, difference = (a + b) / 2, (a - b) / 2
    diagonal = cov[..., :2, :2] + cov[..., 2:, 2:]
    cross = cov[..., :2, 2:] + cov[..., 2:, :2]
    center_second = (diagonal + cross) / 4 + center.unsqueeze(-1) * center.unsqueeze(-2)
    separation_second = (diagonal - cross) / 4 + difference.unsqueeze(-1) * difference.unsqueeze(-2)
    return torch.cat((center, symmetric_entries(center_second), symmetric_entries(separation_second)), -1)


def uncertainty(weights, moments):
    raw = average(weights, moments)
    center = raw[:, :2]
    center_cov = raw[:, 2:5] - symmetric_entries(center.unsqueeze(-1) * center.unsqueeze(-2))
    return torch.cat((center, center_cov, raw[:, 5:]), -1)


class ScientificRoleMoE(nn.Module):
    kind = "scientific_role_moe"

    def __init__(self, method, horizon, benchmark):
        super().__init__()
        if method not in METHODS[:2] or benchmark.name != "location_finding" or horizon < 1:
            raise ValueError("Scientific role pair requires the location benchmark and a positive horizon")
        self.horizon = horizon
        self.benchmark = benchmark
        # A deterministic Gaussian-sum approximation with the exact first two prior
        # moments. Each component has local covariance and moves after each observation.
        corners = torch.tensor(list(itertools.product((-1., 1.), repeat=4)), dtype=torch.float64)
        self.register_buffer("prior_means", corners / math.sqrt(2))
        self.register_buffer("prior_cov", torch.eye(4, dtype=torch.float64) / 2)
        self.encoder = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.experts = nn.ModuleList(mlp(17 + 8, 64, 17) for _ in range(4))
        self.head = nn.Linear(17, 2)
        self.router = None
        if method == METHODS[0]:
            self.router = nn.Sequential(nn.Linear(17 * 5, 32), nn.Tanh(), nn.Linear(32, 4))
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
        self.double()

    def start_history(self, sample):
        batch = len(sample)
        means = self.prior_means.expand(batch, -1, -1)
        cov = self.prior_cov.expand(batch, means.shape[1], -1, -1)
        logs = means.new_full(means.shape[:2], -math.log(means.shape[1]))
        belief = uncertainty(logs.exp(), invariant_moments(means, cov))
        zero = torch.zeros_like(belief)
        return History(means.new_zeros(batch, 16), means, cov, logs, (belief, zero, zero, zero))

    def update_history(self, state, token, stage):
        bench = self.benchmark
        action = token[:, :2] * bench.action_scale
        obs = token[:, 2:] * bench.obs_scale
        means, cov = state.means, state.covariance
        predicted = bench.propagate(means, None, action[:, None])[0].squeeze(-1)
        designs = action[:, None, :].expand_as(means[..., :2])
        jac = signal_jacobian(means.reshape(-1, 4), designs.reshape(-1, 1, 2)).reshape_as(means)
        cov_j = (cov @ jac.unsqueeze(-1)).squeeze(-1)
        variance = (jac * cov_j).sum(-1).clamp_min(0) + bench.sigma ** 2
        residual = obs - predicted
        new_logs = (state.log_weights - .5 * (variance.log() + residual.square()/variance)).log_softmax(-1)
        weights = state.log_weights.exp()
        new_weights = new_logs.exp()
        gain = cov_j / variance.unsqueeze(-1)
        new_means = means + gain * residual.unsqueeze(-1)
        new_cov = cov - gain.unsqueeze(-1) * cov_j.unsqueeze(-2)
        new_cov = (new_cov + new_cov.transpose(-1, -2)) / 2

        moments = invariant_moments(means, cov)
        belief = uncertainty(new_weights, invariant_moments(new_means, new_cov))
        centered_signal = predicted - (weights * predicted).sum(-1, keepdim=True)
        # Between-hypothesis signal/geometry covariance at the actual design.
        # Scaling by observation noise preserves how distinguishable the readings are.
        disagreement = average(weights * centered_signal / bench.sigma, moments)
        # Fisher information in common-translation and relative-separation directions.
        # These 2x2 blocks are invariant to swapping the source labels.
        a, b = (jac / bench.sigma).split(2, dim=-1)
        common, relative = a + b, a - b
        def block(direction):
            return average(weights, symmetric_entries(direction.unsqueeze(-1) * direction.unsqueeze(-2)))
        fisher = torch.cat((block(common), block(relative), token[:, :2]), -1)
        sensitivity = (stage * state.views[2] + fisher) / (stage + 1)
        # Change in belief geometry caused specifically by the most recent observation.
        progress = belief - state.views[0]
        views = (belief, disagreement, sensitivity, progress)
        return History(state.encoded + self.encoder(token), new_means, new_cov, new_logs, views)

    def mixture(self, state, stage):
        context = torch.cat((state.encoded, state.encoded.new_full((len(state.encoded), 1),
                             (self.horizon - stage) / self.horizon)), -1)
        features = torch.stack([expert(torch.cat((context, view.asinh()), -1))
                                for expert, view in zip(self.experts, state.views)], 1)
        weights = (context.new_full(features.shape[:2], .25) if self.router is None else
                   self.router(torch.cat((context, features.flatten(1)), -1)).softmax(-1))
        return features, weights

    def design_logits(self, state, stage):
        features, weights = self.mixture(state, stage)
        return self.head(average(weights, features))

    def forward(self, features, stage):
        tokens = features[:, 1:].reshape(len(features), self.horizon, 4)
        state = self.start_history(features)
        for t in range(stage):
            state = self.update_history(state, tokens[:, t, :3], t)
        return self.design_logits(state, stage)

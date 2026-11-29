"""Posterior-mixture design for two interchangeable 2D sources."""
import math

import torch
from torch import nn

from src.research.moe_sboed.v6.policy import METHODS
from src.research.policies import mlp


def coordinates(theta):
    a, b = theta.chunk(2, dim=-1)
    return torch.cat((a + b, a - b), -1) / math.sqrt(2)


def log_prior(theta):
    return -.5 * theta.square().sum(-1) - 2 * math.log(2 * math.pi)


def log_density(posterior, theta):
    """Symmetrized density in orthonormal midpoint/difference coordinates."""
    mean, chol, logits = posterior
    z = coordinates(theta)
    z_swap = torch.cat((z[..., :2], -z[..., 2:]), -1)
    z = torch.stack((z, z_swap), -1).unsqueeze(-3)
    residual = torch.linalg.solve_triangular(chol, z - mean.unsqueeze(-1), upper=False)
    log_normal = (-.5 * residual.square().sum(-2)
                  - chol.diagonal(dim1=-2, dim2=-1).log().sum(-1, keepdim=True)
                  - 2 * math.log(2 * math.pi))
    return torch.logsumexp(log_normal + logits.log_softmax(-1).unsqueeze(-1), (-2, -1)) - math.log(2)


def upper2(m):
    return torch.stack((m[..., 0, 0], m[..., 0, 1], m[..., 1, 1]), -1)


def component_summary(mean, chol):
    # Each term is unchanged when the two physical sources exchange labels.
    cov = chol @ chol.transpose(-1, -2)
    v = mean[..., 2:]
    cross = cov[..., :2, 2:]
    return torch.cat((mean[..., :2], upper2(cov[..., :2, :2]), upper2(cov[..., 2:, 2:]),
                      upper2(v.unsqueeze(-1) * v.unsqueeze(-2)),
                      (cross.unsqueeze(-1) * v[..., None, None, :]).flatten(-3)), -1)


class PosteriorExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.density = mlp(17, 64, 14)
        self.design_features = nn.Sequential(nn.Linear(20, 32), nn.Tanh())


class PosteriorMixture(nn.Module):
    kind = "posterior_mixture_moe"

    def __init__(self, method, horizon, expert_initialization="independent"):
        super().__init__()
        if method not in METHODS[:2] or horizon < 1:
            raise ValueError("Expected learned or Uniform routing and a positive horizon")
        self.horizon = horizon
        self.encoder = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.experts = nn.ModuleList(PosteriorExpert() for _ in range(4))
        if expert_initialization not in ("independent", "identical"):
            raise ValueError(f"Unknown expert initialization: {expert_initialization}")
        self.expert_initialization = expert_initialization
        if expert_initialization == "identical":
            # Draw all slots first to preserve the seeded head and router in both arms.
            first = self.experts[0].state_dict()
            for expert in self.experts[1:]:
                expert.load_state_dict(first)
        self.head = nn.Linear(32, 2)
        self.router = None
        if method == METHODS[0]:
            self.router = nn.Sequential(nn.Linear(17 + 4*19, 32), nn.Tanh(), nn.Linear(32, 4))
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
        self.register_buffer("identity", torch.eye(4))
        self.register_buffer("lower_indices", torch.tril_indices(4, 4, offset=-1))
        self.double()

    def start_history(self, sample):
        return self.head.weight.new_zeros(len(sample), 16)

    def update_history(self, state, token, stage):
        return state + self.encoder(token)

    def belief(self, state, fraction, *, empty=False):
        batch = len(state)
        if empty:
            return (state.new_zeros(batch, 4, 4), self.identity.expand(batch, 4, 4, 4),
                    state.new_zeros(batch, 4))
        context = torch.cat((state, fraction), -1)
        raw = torch.stack([expert.density(context) for expert in self.experts], 1)
        mean = raw[..., :4]
        # Smooth positive scales, with log standard deviations in (-6, 3).
        log_scale = -6 + 9 * (raw[..., 4:8] + math.log(2)).sigmoid()
        chol = self.identity.expand(*mean.shape, 4).clone()
        row, col = self.lower_indices
        chol[..., row, col] = raw[..., 8:].tanh()
        chol = chol * log_scale.exp().unsqueeze(-1)
        logits = state.new_zeros(batch, 4)
        if self.router is not None:
            summaries = component_summary(mean, chol).asinh().flatten(1)
            logits = self.router(torch.cat((context, summaries), -1))
        return mean, chol, logits

    def posterior(self, state, stage):
        fraction = state.new_full((len(state), 1), stage/self.horizon)
        return self.belief(state, fraction, empty=(stage == 0))

    def design_logits(self, state, stage):
        mean, chol, logits = self.posterior(state, stage)
        summary = component_summary(mean, chol).asinh()
        remaining = state.new_full((len(state), 1), 1 - stage/self.horizon)
        features = torch.stack([expert.design_features(torch.cat((summary[:, k], remaining), -1))
                                for k, expert in enumerate(self.experts)], 1)
        return self.head((logits.softmax(-1).unsqueeze(-1) * features).sum(1))

    def forward(self, features, stage):
        tokens = features[:, 1:].reshape(len(features), self.horizon, 4)
        history = self.encoder(tokens[:, :stage, :3]).sum(1)
        return self.design_logits(history, stage)


def prefix_fit(model, tokens, truth):
    """Nonterminal posterior supervision on fixed on-policy data."""
    length = tokens.shape[1] - 1
    if length == 0:
        return truth.new_zeros(len(truth))
    encoded = model.encoder(tokens[:, :length].detach()).cumsum(1)
    t = torch.arange(1, length + 1, device=truth.device, dtype=truth.dtype) / model.horizon
    fraction = t.expand(len(truth), -1).reshape(-1, 1)
    posterior = model.belief(encoded.flatten(0, 1), fraction)
    labels = truth[:, None].expand(-1, length, -1).reshape(-1, 4)
    return log_density(posterior, labels).reshape(len(truth), length).mean(1)


def training_terms(bench, model, truth, noise):
    state = model.start_history(noise)
    tokens, actions = [], []
    for stage in range(model.horizon):
        action = bench.feasible(model.design_logits(state, stage), actions, model.horizon)
        actions.append(action)
        observed = bench.propagate(truth, None, action)[0] + bench.sigma * noise[:, stage:stage+1]
        token = torch.cat((bench.encode_action(action), observed / bench.obs_scale), -1)
        tokens.append(token)
        state = model.update_history(state, token, stage)
    terminal = log_density(model.posterior(state, model.horizon), truth) - log_prior(truth)
    auxiliary = prefix_fit(model, torch.stack(tokens, 1), truth)
    return terminal, auxiliary

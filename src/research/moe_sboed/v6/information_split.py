"""Two history policies and a training-only finite-particle information decomposition."""
import math

import torch
from torch import nn

from src.research.moe_sboed.v6.observed_history import HistoryExpert


class TwoExpertPolicy(nn.Module):
    """Deployment interface accepts observed design/signal records and remaining budget."""
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.encoder = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.experts = nn.ModuleList([HistoryExpert(16), HistoryExpert(16)])
        self.router = nn.Sequential(nn.Linear(17, 32), nn.Tanh(), nn.Linear(32, 2))
        self.head = nn.Linear(17, 2)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.double()

    def forward(self, observed_tokens, remaining):
        if observed_tokens.shape[1] + remaining != self.horizon:
            raise ValueError("Observed history length and remaining budget disagree")
        tokens = self.encoder(observed_tokens)
        clock = tokens.new_full((len(tokens), 1), remaining / self.horizon)
        context = torch.cat((tokens.sum(1), clock), dim=-1)
        features = torch.stack([net(context, tokens) for net in self.experts], dim=1)
        weights = self.router(context).softmax(-1)
        own = self.head(context[:, None] + features)
        # The shared affine decoder commutes with the soft mixture of expert features.
        return (weights[:, :, None] * own).sum(1), own, weights


def rollout(bench, policy, truth, noise):
    actions, observations, gates = [], [], []
    tokens = truth.new_empty(len(truth), 0, bench.action_dim + 1)
    for t in range(policy.horizon):
        logits, _, weights = policy(tokens, policy.horizon - t)
        action = bench.feasible(logits, actions, policy.horizon)
        mean, _ = bench.propagate(truth, None, action)
        y = mean + bench.sigma * noise[:, t:t + 1]
        record = torch.cat((bench.encode_action(action), y / bench.obs_scale), -1)
        tokens = torch.cat((tokens, record[:, None]), 1)
        actions.append(action)
        observations.append(y)
        gates.append(weights)
    return torch.stack(actions, 1), torch.stack(observations, 1), tokens, torch.stack(gates, 1)


class PredictivePartition:
    """One prior-fitted split of full-parameter predictive signatures, fixed at all stages."""
    def __init__(self, anchors, center, direction, threshold):
        self.anchors = anchors
        self.center = center
        self.direction = direction
        self.threshold = threshold

    @staticmethod
    def signature(bench, theta, anchors):
        means, _ = bench.propagate(theta.unsqueeze(-2), None, anchors)
        return means.squeeze(-1) / bench.sigma

    @classmethod
    @torch.no_grad()
    def fit(cls, bench, theta, anchors):
        signatures = cls.signature(bench, theta, anchors)
        center = signatures.mean(0)
        _, variance_roots, right = torch.linalg.svd(signatures - center, full_matrices=False)
        direction = right[0] * right[0, right[0].abs().argmax()].sign()
        projection = (signatures - center) @ direction
        split = cls(anchors, center, direction, projection.median())
        return split, (variance_roots[0].square() / variance_roots.square().sum()).item()

    @torch.no_grad()
    def labels(self, bench, theta):
        return (self.signature(bench, theta, self.anchors) - self.center) @ self.direction > self.threshold


def information_terms(log_weights, labels, log_likelihood, indices):
    """Inputs [B,N], [B,N], [B,K,R,N], [B,R]. Return sample log ratios [B,K,R]."""
    log_weights = log_weights.log_softmax(-1)
    n_actions = log_likelihood.size(1)
    selected = indices[:, None, :, None].expand(-1, n_actions, -1, 1)
    conditional = log_likelihood.gather(-1, selected).squeeze(-1)
    same = labels[:, None, :] == labels.gather(1, indices)[:, :, None]
    weighted = log_likelihood + log_weights[:, None, None, :]
    marginal = weighted.logsumexp(-1)
    group_mass = log_weights[:, None, :].masked_fill(~same, -torch.inf).logsumexp(-1)
    group_predictive = weighted.masked_fill(~same[:, None], -torch.inf).logsumexp(-1) - group_mass[:, None]
    return group_predictive - marginal, conditional - group_predictive, conditional - marginal


def own_information(bench, actions, particles, log_weights, labels, indices, noise):
    means, _ = bench.propagate(particles[:, None], None, actions[:, :, None])
    means = means.squeeze(-1)
    chosen = indices[:, None].expand(-1, actions.size(1), -1)
    y = means.gather(-1, chosen) + bench.sigma * noise[:, None]
    likelihood = bench.log_likelihood(y[..., None, None], means[:, :, None, :, None])
    return information_terms(log_weights, labels, likelihood, indices)


def losses(bench, policy, particles, noise, stage, partition=None, aux_noise=None):
    actions, y, tokens, _ = rollout(bench, policy, particles[:, 0], noise)
    means, _ = bench.propagate(particles[:, :, None], None, actions[:, None])
    ll = bench.log_likelihood(y[:, None], means)
    full_ll = ll.sum(-1)
    spce = (full_ll.logsumexp(-1) - math.log(particles.size(1)) - full_ll[:, 0]).mean()
    if partition is None:
        return spce, None
    # Detach the observed prefix so a forced expert cannot update the other expert
    # or router through actions that generated the prefix. Share the sPCE likelihoods.
    prefix_weights = ll.detach()[:, :, :stage].sum(-1)
    _, own_logits, _ = policy(tokens[:, :stage].detach(), policy.horizon - stage)
    own = bench.feasible(own_logits, list(actions[:, :stage].detach().unbind(1)), policy.horizon)
    indices = torch.zeros_like(aux_noise, dtype=torch.long)
    between, within, _ = own_information(bench, own, particles, prefix_weights,
                                        partition.labels(bench, particles), indices, aux_noise)
    return spce, (-between[:, 0].mean(), -within[:, 1].mean())

"""Information utilities for a finite hidden hypothesis and a shared experiment slate.

channel[b,a,l,y] is the observation law for candidate a and particle l.
Only the location adapter discretizes an otherwise continuous observation.
"""
import torch
from torch import nn


def entropy(p):
    return torch.special.entr(p).sum(-1)


def information(weights, channel, conditional_entropy):
    """Mutual information for all actions, allowing arbitrary leading belief axes."""
    predictive = torch.einsum('b...p,bapo->b...ao', weights, channel)
    noise = torch.einsum('b...p,bap->b...a', weights, conditional_entropy)
    return entropy(predictive) - noise, predictive


def continuation_features(utility, predictive, weights, fraction):
    remaining = torch.full_like(utility, fraction)
    uncertainty = entropy(weights).unsqueeze(-1).expand_as(utility)
    return torch.cat((predictive, utility.unsqueeze(-1), uncertainty.unsqueeze(-1),
                      remaining.unsqueeze(-1)), dim=-1)


class Continuation(nn.Module):
    """Adaptive rollout policy, initialized to myopic information maximization."""
    def __init__(self, outcomes):
        super().__init__()
        self.correction = nn.Sequential(nn.Linear(outcomes + 3, 32), nn.Tanh(), nn.Linear(32, 1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, features):
        immediate = features[..., -3]
        return immediate + self.correction(features).squeeze(-1)


def inverse_cdf(probabilities, uniforms):
    return (probabilities.cumsum(-1) <= uniforms.unsqueeze(-1)).sum(-1).clamp_max(
        probabilities.size(-1) - 1)


@torch.no_grad()
def strategy_values(weights, channel, remaining, horizon, continuation, draws, calls):
    """Exact one- and two-step values for the supplied channel; QMC full-horizon rollout.

    draws[s,0] selects a hidden particle, and subsequent columns select observations.
    The same draws are used for every first action. A rollout policy sees only the
    updated belief. Its last decision always maximizes one-step information.
    """
    batch, candidates, particles, outcomes = channel.shape
    if not 1 <= remaining <= horizon or weights.shape != (batch, particles):
        raise ValueError('Invalid planning horizon or belief shape')
    if draws.ndim != 2 or draws.size(0) < 1 or draws.size(1) < remaining:
        raise ValueError('Each scenario needs a latent draw and enough observation draws')
    noise = entropy(channel)
    greedy, predictive = information(weights, channel, noise)
    inputs = continuation_features(greedy, predictive, weights, remaining / horizon)
    calls['first_action_utilities'] += batch * candidates
    if remaining == 1:
        return greedy[:, None].expand(-1, 4, -1), inputs

    # Compute all second decisions conditional on every first outcome. A zero-mass
    # outcome has no effect in either expectation.
    joint = weights[:, None, None, :] * channel.transpose(2, 3)
    posterior = joint / predictive.unsqueeze(-1).clamp_min(torch.finfo(weights.dtype).tiny)
    future, _ = information(posterior, channel, noise)
    calls['two_step_conditional_utilities'] += batch * candidates**2 * outcomes
    # Max outside the expectation commits to a follow-up. Max inside adapts it.
    batch_value = greedy + (predictive.unsqueeze(-1) * future).sum(2).amax(-1)
    short_value = greedy + (predictive * future.amax(-1)).sum(2)
    full_value = short_value
    if remaining > 2:
        scenarios = len(draws)
        rows = torch.arange(batch, device=weights.device)[:, None, None]
        first = torch.arange(candidates, device=weights.device)[None, :, None]
        hidden = inverse_cdf(weights[:, None], draws[None, :, 0])[:, None, :]
        belief = weights[:, None, None, :].expand(-1, candidates, scenarios, -1)
        chosen = first.expand(batch, -1, scenarios)
        full_value = greedy.clone()
        for step in range(1, remaining):
            obs = inverse_cdf(channel[rows, chosen, hidden], draws[None, None, :, step])
            likelihood = channel.transpose(2, 3)[rows, chosen, obs]
            mass = belief * likelihood
            belief = mass / mass.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
            utility, pred = information(belief, channel, noise)
            if step == remaining - 1:
                chosen = utility.argmax(-1)
            else:
                f = continuation_features(utility, pred, belief, (remaining-step)/horizon)
                chosen = continuation(f).argmax(-1)
            full_value += utility.gather(-1, chosen.unsqueeze(-1)).squeeze(-1).mean(-1)
        calls['rollout_observations'] += batch * candidates * scenarios * (remaining - 1)
        calls['rollout_conditional_utilities'] += batch * candidates**2 * scenarios * (remaining - 1)
    return torch.stack((greedy, batch_value, short_value, full_value), dim=1), inputs

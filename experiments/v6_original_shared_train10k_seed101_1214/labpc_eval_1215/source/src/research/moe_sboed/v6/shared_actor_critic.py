"""On-policy variational training with fixed readouts of the deployed MoE."""
import math

import torch
from torch.nn import functional as F


def posterior_log_density(features, weights, truth, settings):
    """Symmetrize each diagonal Gaussian over the two source labels."""
    means = features[..., :4]
    log_scales = features[..., 4:8].clamp(settings["min_log_scale"], settings["max_log_scale"])
    labels = torch.stack((truth, truth.roll(2, dims=-1)), dim=1)
    residual = (labels[:, None, None, :, :] - means.unsqueeze(-2)) * (-log_scales).exp().unsqueeze(-2)
    log_normal = -0.5 * residual.square().sum(-1) - log_scales.sum(-1, keepdim=True) - 2 * math.log(2 * math.pi)
    log_weights = weights.clamp_min(torch.finfo(weights.dtype).tiny).log()
    return torch.logsumexp(log_normal + log_weights.unsqueeze(-1), dim=(-2, -1)) - math.log(2)


def reward_to_go(log_q, truth):
    """Undiscounted sum of successive log-density changes from each history."""
    log_prior = -0.5 * truth.square().sum(-1) - 2 * math.log(2 * math.pi)
    previous = torch.cat((log_prior[:, None], log_q[:, :-1]), dim=1)
    return (log_q[:, -1:] - previous).detach()


def validate(settings):
    if not all(math.isfinite(v) for v in settings.values()):
        raise ValueError("Nonfinite shared actor-critic setting")
    if not (settings["min_log_scale"] < settings["max_log_scale"] and
            min(settings[k] for k in ("exploration_std", "critic_weight", "posterior_weight", "gradient_clip")) > 0):
        raise ValueError("Invalid shared actor-critic setting")


def training_terms(bench, policy, truth, observation_noise, exploration_noise, settings):
    horizon = observation_noise.shape[1]
    std = settings["exploration_std"]
    state = policy.start_history(observation_noise)
    features, weights, log_probs, values = [], [], [], []
    for stage in range(horizon):
        logits, experts, gate, mixed = policy.policy_step(state, stage)
        if stage:
            features.append(experts)
            weights.append(gate)
        values.append(mixed[:, 8])
        # The environment trajectory is sampled data for the score-function update.
        latent = (logits + std * exploration_noise[:, stage]).detach()
        log_probs.append(-0.5 * ((latent - logits) / std).square().sum(-1))
        with torch.no_grad():
            action = bench.feasible(latent, [], horizon)
            mean, _ = bench.propagate(truth, None, action)
            observed = mean + bench.sigma * observation_noise[:, stage:stage + 1]
            token = torch.cat((bench.encode_action(action), observed / bench.obs_scale), dim=-1)
        state = policy.update_history(state, token, stage)

    _, final_experts, final_gate = policy.mixture(state, horizon)
    features.append(final_experts)
    weights.append(final_gate)
    log_q = posterior_log_density(torch.stack(features, 1), torch.stack(weights, 1), truth, settings)
    returns = reward_to_go(log_q, truth)
    value = torch.stack(values, 1)
    advantage = returns - value.detach()
    actor = -(torch.stack(log_probs, 1) * advantage).mean(1)
    critic = F.smooth_l1_loss(value, returns, reduction="none").mean(1)
    posterior = -log_q.mean(1)
    loss = actor + settings["critic_weight"] * critic + settings["posterior_weight"] * posterior
    metrics = torch.stack((returns[:, 0], actor.detach(), critic.detach(), posterior.detach()), dim=1)
    return loss, metrics

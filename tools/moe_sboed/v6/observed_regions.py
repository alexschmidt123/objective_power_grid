"""Conditional information about the full latent vector on common observed prefixes."""
import math

import torch


def rng(seed):
    return torch.Generator().manual_seed(int(seed))


def state_from_prefix(model, bench, actions, observations):
    """Only observed pairs enter the policy. Works on empty and batched prefixes."""
    state = model.start_history(observations)
    for t in range(actions.shape[1]):
        token = torch.cat((bench.encode_action(actions[:, t]), observations[:, t] / bench.obs_scale), -1)
        state = model.update_history(state, token, t)
    return state


def readouts(model, bench, actions, observations):
    stage = actions.shape[1]
    state = state_from_prefix(model, bench, actions, observations)
    context, features, weights = model.mixture(state, stage)
    shared = model.head
    logits = [model.design_logits(state, stage), shared(context + features.mean(1))]
    logits.extend(shared(context + f) for f in features.unbind(1))
    physical = bench.feasible(torch.stack(logits, 1), actions.unbind(1), model.horizon)
    reconstructed = shared(context + (weights.unsqueeze(-1) * features).sum(1))
    torch.testing.assert_close(logits[0], reconstructed)
    return physical, weights


def rollout_prefix(model, bench, truth, noise, length):
    state = model.start_history(noise)
    actions, observations = [], []
    for stage in range(length):
        action = bench.feasible(model.design_logits(state, stage), actions, model.horizon)
        mean, _ = bench.propagate(truth, None, action)
        obs = mean + bench.sigma * noise[:, stage:stage+1]
        token = torch.cat((bench.encode_action(action), obs / bench.obs_scale), -1)
        state = model.update_history(state, token, stage)
        actions.append(action)
        observations.append(obs)
    return torch.stack(actions, 1), torch.stack(observations, 1)


def posterior_draws(bench, actions, observations, count, draws, generator):
    """Self-normalized prior importance sampling on a single observed prefix."""
    particles = bench.sample((count,), generator)
    log_weights = particles.new_zeros(count)
    for action, obs in zip(actions, observations):
        mean, _ = bench.propagate(particles, None, action)
        log_weights += bench.log_likelihood(obs, mean)
    weights = log_weights.softmax(0)
    ess = weights.square().sum().reciprocal().item()
    indices = torch.multinomial(weights, draws, replacement=True, generator=generator)
    return particles[indices], ess


def branch_values(bench, continuation, prefix, observations, candidates, truth, contrast, noise):
    """Paired returns [draw, candidate] and inner-sample sensitivity on each branch.

    Each outer draw gets its own future trajectory. Independent posterior contrast
    draws replay the actual actions taken on that branch, including feedback.
    """
    draws, steps = noise.shape
    width = len(candidates)
    samples = truth.repeat_interleave(width, 0)
    action = candidates.repeat(draws, 1)
    actions = list(prefix.expand(draws * width, -1, -1).unbind(1))
    state = state_from_prefix(continuation, bench, prefix.expand(draws * width, -1, -1),
                              observations.expand(draws * width, -1, -1))
    joint = truth.new_zeros(draws * width, len(contrast))
    positive = truth.new_zeros(draws * width)
    for t in range(steps):
        stage = len(actions)
        if t:
            action = bench.feasible(continuation.design_logits(state, stage), actions, continuation.horizon)
        mean, _ = bench.propagate(samples, None, action)
        obs = mean + bench.sigma * noise[:, t].repeat_interleave(width).unsqueeze(-1)
        positive += bench.log_likelihood(obs, mean)
        # Bound temporary storage when simulating all candidates for all outer draws.
        for start in range(0, len(action), 64):
            block = slice(start, start + 64)
            means, _ = bench.propagate(contrast[None], None, action[block, None])
            joint[block] += bench.log_likelihood(obs[block, None], means)
        if t + 1 < steps:
            token = torch.cat((bench.encode_action(action), obs / bench.obs_scale), -1)
            state = continuation.update_history(state, token, stage)
        actions.append(action)
    def gain(values):
        return (positive - values.logsumexp(-1) + math.log(values.shape[-1])).reshape(draws, width)
    return gain(joint), gain(joint[:, :len(contrast)//2])

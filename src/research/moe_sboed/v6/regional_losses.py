"""Pilot loss functions for static location finding, in float64 and nats."""
import math

import torch
from src.research.moe_sboed.v6.objective import scores


def terminal_spce_loss(bench, policy, truth, negatives, noise):
    """One positive and L negatives, full causal on-policy horizon."""
    return -scores(bench, policy, truth, negatives, noise).mean()


def conditional_terms(bench, designs, outer, inner, noise):
    """[prefix, expert, outer, inner]. Posterior draws are independent of design.
    Share outer truth, inner cloud and future noise across actions at each prefix.
    Cache simulator means per particle/action rather than simulating for every pair.
    """
    def means(particles):
        return bench.propagate(particles.detach()[:, None], None, designs[:, :, None])[0].squeeze(-1)
    outer_mean = means(outer)
    inner_mean = means(inner)
    observed = outer_mean + bench.sigma * noise.detach()[:, None]
    positive = -0.5 * noise.detach()[:, None].square()
    inner_ll = -0.5 * ((observed.unsqueeze(-1) - inner_mean.unsqueeze(-2))/bench.sigma).square()
    return positive, inner_ll


def information_samples(positive, inner_ll):
    return positive - inner_ll.logsumexp(-1) + math.log(inner_ll.shape[-1])


def auxiliary_losses(bench, designs, logits, membership, outer, inner, noise):
    """Membership rows sum to one or zero (abstention). No target-label gradients."""
    membership = membership.detach()
    n = membership.sum().clamp_min(1)
    values = information_samples(*conditional_terms(bench, designs, outer, inner, noise)).mean(-1)
    local = -(membership * values).sum() / n
    router = -(membership * logits.log_softmax(-1)).sum() / n
    return local, router


def auxiliary_weight(mode, step, total):
    """Matched schedules. First third at one, next third fades, last third zero."""
    if mode == "constant":
        return 1.
    if mode == "off":
        return 0.
    if mode != "fade" or total < 3:
        raise ValueError("Expected fade, constant or off")
    return min(1., max(0., (2*total/3-step)/(total/3)))

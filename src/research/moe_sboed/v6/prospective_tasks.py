"""Training-only soft-mixture utilities for the two-source Gaussian location model."""
import math

import torch
from torch.nn import functional as F


def source_summaries(nodes):
    # Both targets are invariant to the unobserved ordering of the sources.
    sources = nodes.unflatten(-1, (2, 2))
    cells = torch.bucketize(sources.contiguous(), nodes.new_tensor([-1., 0., 1.]))
    occupancy = F.one_hot(cells[..., 0]*4 + cells[..., 1], 16).to(nodes).mean(-2)
    dx, dy = (sources[..., 0, :] - sources[..., 1, :]).unbind(-1)
    geometry = torch.cat((sources.mean(-2)*math.sqrt(2),
                          torch.stack(((dx.square()-2)/math.sqrt(8), dx*dy/2,
                                       (dy.square()-2)/math.sqrt(8)), -1)), -1)
    return occupancy, geometry


def updated_beliefs(means, logw, sigma):
    # Three-point Gauss–Hermite quadrature for the Gaussian observation noise.
    offsets = means.new_tensor([-math.sqrt(3), 0., math.sqrt(3)])
    mass = means.new_tensor([1/6, 2/3, 1/6])
    y = (means.unsqueeze(-1) + sigma*offsets).flatten(1)
    residual = (y.unsqueeze(-1) - means.unsqueeze(1))/sigma
    posterior = (logw.unsqueeze(1) - .5*residual.square()).log_softmax(-1)
    return posterior, (logw.exp().unsqueeze(-1)*mass).flatten(1)


def explained_variance(means, logw, labels, sigma):
    # Law of total variance: Bayes squared-error risk removed by this design.
    posterior, mass = updated_beliefs(means, logw, sigma)
    centered = labels - (logw.exp().unsqueeze(-1)*labels).sum(1, keepdim=True)
    shift = posterior.exp() @ centered
    return (mass * shift.square().sum(-1)).sum(-1)


def affinity(means, sigma):
    delta = means.unsqueeze(-1) - means.unsqueeze(-2)
    return (-delta.square()/(8*sigma**2)).exp()


def two_step_utility(first, followup_affinity, logw, sigma):
    logpost, mass = updated_beliefs(first, logw, sigma)
    post = logpost.exp()
    immediate = (post * (logpost - logw.unsqueeze(1))).sum(-1)
    # Each hypothetical observation can favor a different feasible follow-up.
    # A soft probe's predictive overlap is a proxy for future information.
    p = post.unsqueeze(1)
    overlap = ((p @ followup_affinity)*p).sum(-1)
    best = -overlap.amin(1).clamp_min(torch.finfo(post.dtype).tiny).log()
    return (mass*(immediate + best)).sum(-1)


def prospective_losses(net, features, path, rows, stages):
    # In each probe, the chosen expert and the shared decoder receive credit.
    # Freezing the peer features prevents a private task from updating its peers.
    f = torch.stack(features, dim=1)
    peer_sum = f.detach().sum(1, keepdim=True) - f.detach()
    actions = net.model.feasible(net.head((2*f + peer_sum)/5), [])
    net.calls['auxiliary_prefixes'] += len(rows)
    net.calls['auxiliary_probe_decodes'] += actions.shape[0]*actions.shape[1]
    totals = actions.new_zeros(4)
    for empty in (True, False):
        selected = (stages == 0) if empty else (stages > 0)
        ids = selected.nonzero().flatten()
        if not len(ids):
            continue
        with torch.no_grad():
            if empty:
                nodes = net.belief.prior_nodes.expand(len(ids), -1, -1)
                logw = net.belief.prior_logw.expand(len(ids), -1)
            else:
                hidden = path['belief_states'][rows[ids], stages[ids]-1]
                nodes, logw = net.belief.integration(hidden, 1)
            occupancy, geometry = source_summaries(nodes)
        means = net.model.mean(nodes[:, None], actions[ids, :, None]).squeeze(-1)
        sigma = net.model.sigma
        w = logw.exp()
        occ_gain = explained_variance(means[:, 0], logw, occupancy, sigma)
        geom_gain = explained_variance(means[:, 2], logw, geometry, sigma)/geometry.size(-1)
        e2_affinity = affinity(means[:, 1], sigma)
        overlap = (w.unsqueeze(1) @ e2_affinity @ w.unsqueeze(-1)).sum()
        future = stages[ids] + 1 < net.horizon
        # At the final decision E4 gets only the common direct design objective.
        prospective = means[:, 3].sum()*0
        future_rows = int(future.sum().item())
        k = nodes.size(1)
        if future_rows:
            active = means[future]
            # The follow-up menu is a fixed reference for this private gradient.
            menu = affinity(active.detach(), sigma)
            prospective = two_step_utility(active[:, 3], menu, logw[future], sigma).sum()
        totals = totals + torch.stack((-occ_gain.sum(), overlap, -geom_gain.sum(), -prospective))
        net.calls['auxiliary_predictive_means'] += means.numel()
        net.calls['auxiliary_affinity_pairs'] += (len(ids) + 4*future_rows)*k*k
        net.calls['auxiliary_belief_update_likelihoods'] += 3*k*k*(2*len(ids) + future_rows)
        net.calls['auxiliary_future_candidate_scores'] += 4*3*k*future_rows
    return totals / len(rows)

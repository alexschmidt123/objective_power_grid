"""One-step mutual information for a finite belief and a scalar Gaussian observation."""
import torch


def gaussian_information(means, log_weights, sigma, noise_nodes, noise_weights):
    # Axes of residuals: prefix, generating latent, noise scenario, scored latent.
    difference = (means[:, :, None] - means[:, None, :]) / sigma
    residuals = difference[:, :, None, :] + noise_nodes[None, None, :, None]
    log_evidence = (log_weights[:, None, None, :] - 0.5 * residuals.square()).logsumexp(-1)
    log_ratio = -0.5 * noise_nodes.square() - log_evidence
    return ((log_ratio @ noise_weights) * log_weights.exp()).sum(-1)


def design_information(net, features, path, rows, stages):
    """Score a feasible soft tilt at the pre-decision belief. Only E2 receives gradients."""
    slots = torch.stack([f if j == 1 else f.detach() for j, f in enumerate(features)], dim=1)
    slots = slots * slots.new_tensor([0.2, 0.4, 0.2, 0.2])[None, :, None]
    frozen_head = {name: p.detach() for name, p in net.head.named_parameters()}
    logits = torch.func.functional_call(net.head, frozen_head, (slots.flatten(1),))
    # The location benchmark's feasible transform is a static box.
    actions = net.model.feasible(logits, [])
    total = actions.new_zeros(())
    for use_prior in (True, False):
        mask = (stages == 0) if use_prior else (stages > 0)
        selected = rows[mask]
        if selected.numel() == 0:
            continue
        with torch.no_grad():
            if use_prior:
                nodes = net.belief.prior_nodes.expand(len(selected), -1, -1)
                log_weights = net.belief.prior_logw.expand(len(selected), -1)
            else:
                hidden = path['belief_states'][selected, stages[mask] - 1]
                # All positive stages use the same posterior cubature rule.
                nodes, log_weights = net.belief.integration(hidden, 1)
        means = net.model.mean(nodes, actions[mask, None]).squeeze(-1)
        gain = gaussian_information(means, log_weights, net.model.sigma,
                                    net.aux_noise_nodes, net.aux_noise_weights)
        total = total + gain.sum()
        count, particles = means.shape
        scenarios = count * particles * len(net.aux_noise_nodes)
        net.calls['auxiliary_design_predictions'] += count * particles
        net.calls['auxiliary_observation_scenarios'] += scenarios
        net.calls['auxiliary_mixture_likelihoods'] += scenarios * particles
    return total / len(rows)

"""Defensive importance sampling for the location development audit only."""
import math

import torch


def prefix_log_likelihood(bench, particles, actions, observations):
    values = particles.new_zeros(len(particles))
    for action, obs in zip(actions, observations):
        means, _ = bench.propagate(particles, None, action)
        values += bench.log_likelihood(obs, means)
    return values


def component_log_probs(x, centers, chol):
    delta = x.unsqueeze(0) - centers[:, None]
    standardized = torch.linalg.solve_triangular(chol, delta.transpose(1, 2), upper=False)
    return (-.5 * (standardized.square().sum(1) + x.shape[-1]*math.log(2*math.pi))
            - chol.diagonal(dim1=-2, dim2=-1).log().sum(1, keepdim=True))


def pilot_distribution(log_lik, target):
    """Temper only the pilot to keep enough distinct points to fit a proposal."""
    def weights(power):
        return (power * log_lik).softmax(0)
    if weights(1.).square().sum() <= 1/target:
        return weights(1.)
    lo, hi = 0., 1.
    for _ in range(18):
        mid = (lo + hi) / 2
        if weights(mid).square().sum() <= 1/target:
            lo = mid
        else:
            hi = mid
    return weights(lo)


def fit_components(x, count, iterations, generator):
    """Fit a small Gaussian mixture on an independent pilot cloud."""
    centers = [x[torch.randint(len(x), (), generator=generator)]]
    dist = (x - centers[0]).square().sum(-1)
    for _ in range(1, count):
        index = torch.multinomial(dist.clamp_min(1e-12), 1, generator=generator)
        centers.append(x[index.item()])
        dist = torch.minimum(dist, (x - centers[-1]).square().sum(-1))
    centers = torch.stack(centers)
    cov = torch.cov(x.T)
    ridge = torch.diag(cov.diag().clamp_min(.01)*.002 + .0001)
    chol = torch.linalg.cholesky(cov + ridge).expand(count, -1, -1)
    weights = x.new_full((count,), 1/count)
    for _ in range(iterations):
        resp = (weights.log()[:, None] + component_log_probs(x, centers, chol)).softmax(0)
        mass = resp.sum(1).clamp_min(1e-12)
        weights = mass / mass.sum()
        centers = (resp @ x) / mass[:, None]
        delta = x[None] - centers[:, None]
        covs = (delta * resp[:, :, None]).transpose(1, 2) @ delta / mass[:, None, None]
        chol = torch.linalg.cholesky(covs + ridge)
    return weights, centers, chol


def draw_defensive(bench, actions, observations, count, draws, generator, settings):
    pilot = bench.sample((settings["pilot_particles"],), generator)
    pilot_ll = prefix_log_likelihood(bench, pilot, actions, observations)
    pilot_weights = pilot_distribution(pilot_ll, settings["pilot_minimum_ess"])
    pilot_ids = torch.multinomial(pilot_weights, settings["fit_draws"], True, generator=generator)
    mixture, centers, chol = fit_components(pilot[pilot_ids], settings["components"],
                                             settings["fit_iterations"], generator)
    fraction = settings["prior_fraction"]
    log_weights, samples = [], []
    for offset in range(0, count, 8192):
        n = min(8192, count-offset)
        is_prior = torch.rand(n, generator=generator) < fraction
        labels = torch.multinomial(mixture, n, True, generator=generator)
        z = bench.sample((n,), generator)
        proposed = centers[labels] + (chol[labels] @ z.unsqueeze(-1)).squeeze(-1)
        particles = torch.where(is_prior[:, None], z, proposed)
        prior = bench.log_prior_z(particles)
        local_density = torch.logsumexp(mixture.log()[:, None] + component_log_probs(particles, centers, chol), 0)
        proposal = torch.logaddexp(prior + math.log(fraction), local_density + math.log1p(-fraction))
        ll = prefix_log_likelihood(bench, particles, actions, observations)
        log_weights.append(ll + prior - proposal)
        samples.append(particles)
    weights = torch.cat(log_weights).softmax(0)
    ess = weights.square().sum().reciprocal().item()
    ids = torch.multinomial(weights, draws, True, generator=generator)
    return torch.cat(samples)[ids], ess

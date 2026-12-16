"""Independent simulated-history checks of the location posterior."""
import math

import torch

from src.research.moe_sboed.v6.posterior_mixture import coordinates, log_density, log_prior


def posterior_draws(posterior, count, rng):
    mean, chol, logits = posterior
    batch = len(mean)
    index = torch.multinomial(logits.softmax(-1), count, replacement=True, generator=rng)
    rows = torch.arange(batch, device=mean.device)[:, None]
    noise = torch.randn(batch, count, 4, device=mean.device, dtype=mean.dtype, generator=rng)
    draw = mean[rows, index] + (chol[rows, index] @ noise.unsqueeze(-1)).squeeze(-1)
    swap = torch.randint(2, (batch, count, 1), device=mean.device, generator=rng)
    z = torch.cat((draw[..., :2], draw[..., 2:] * (1 - 2*swap)), -1)
    return coordinates(z)  # orthonormal transform is its own inverse


@torch.inference_mode()
def check(model, bench, cases=512, draws=128, seed=1701129):
    tensor = model.head.weight
    rng = torch.Generator(device=tensor.device).manual_seed(seed)
    truth = torch.randn(cases, 4, device=tensor.device, dtype=tensor.dtype, generator=rng)
    noise = torch.randn(cases, model.horizon, device=tensor.device, dtype=tensor.dtype, generator=rng)
    state = model.start_history(noise)
    actions, rows = [], []
    stages = {0, 1, model.horizon//2, model.horizon}
    for t in range(model.horizon + 1):
        if t in stages:
            posterior = model.posterior(state, t)
            score = log_density(posterior, truth)
            samples = posterior_draws(posterior, draws, rng)
            expanded = tuple(x[:, None] for x in posterior)
            simulated = log_density(expanded, samples)
            # Membership of the approximate 90% highest-density region.
            inside = (simulated < score[:, None]).double().mean(1) >= .1
            gain = score - log_prior(truth)
            paired = score - log_density(posterior, truth.roll(1, 0))
            rows.append(dict(stage=t, posterior_log_density=score.mean().item(),
                             gain_over_prior_nats=gain.mean().item(),
                             gain_case_mcse=gain.std().item()/math.sqrt(cases),
                             paired_minus_shuffled_log_density=paired.mean().item(),
                             hpd90_hits=inside.sum().item(), hpd90_fraction=inside.double().mean().item(),
                             mean_component_weights=posterior[-1].softmax(-1).mean(0).tolist()))
        if t < model.horizon:
            action = bench.feasible(model.design_logits(state, t), actions, model.horizon)
            actions.append(action)
            observed = bench.propagate(truth, None, action)[0] + bench.sigma * noise[:, t:t+1]
            token = torch.cat((bench.encode_action(action), observed/bench.obs_scale), -1)
            state = model.update_history(state, token, t)
    return dict(seed=seed, cases=cases, draws_per_history=draws, stages=rows,
                purpose="Posterior fit and marginal coverage on fresh simulation histories")

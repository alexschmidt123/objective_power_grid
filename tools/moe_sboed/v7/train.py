"""V7 independent strategy planning and score-function design training."""
from pathlib import Path
import os
import math
import torch
from torch.nn import functional as F

from src.research.moe_sboed.v6.information_experts import LocationQueries
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.moe_sboed.v7.policy import StrategyPolicy
from tools.moe_sboed.v6.information_experts import (
    group_stages, main, posterior_loss)
from tools.moe_sboed.v6.staged_deployment import route_noise
from tools.moe_sboed.v6.staged_training import streams

CONFIG = Path('configs/moe_sboed/v7/v7_strategy.yaml')


def build(cfg, base, horizon, uniform, device, policy_type=StrategyPolicy):
    torch.manual_seed(cfg['seed'])
    net = policy_type(LocationQueries(base), horizon, uniform, cfg).double().to(device)
    groups = dict(design=[net.log_temperature], posterior=net.belief.parameters(),
                  continuation=net.continuation.parameters())
    if not uniform:
        groups['router'] = net.router.parameters()
    opts = {name: torch.optim.Adam(params, lr=cfg['learning_rate'], betas=tuple(cfg['betas']))
            for name, params in groups.items()}
    return net, opts


def deployment_noise(seed, start, count, horizon, device):
    # Preserve V6's case-indexed Gaussian routing innovations. Independent streams
    # supply categorical choices and one location-slate shift per episode.
    routing = route_noise(seed, start, count, horizon, device)
    extras = []
    for case in range(start, start + count):
        rng = torch.Generator().manual_seed(seed + 100003*case + 5000000029)
        choices = torch.rand(horizon, 1, dtype=torch.double, generator=rng)
        shift = torch.rand(1, 2, dtype=torch.double, generator=rng).expand(horizon, -1)
        extras.append(torch.cat((choices, shift), -1))
    return torch.cat((routing, torch.stack(extras).to(device)), -1)


def sign_given_choice(mean, innovation, sigma, basis, expert_choice_prob):
    """Posterior mean of a symmetric route sign given the executed candidate."""
    plus = ((mean + sigma*innovation) @ basis.T).softmax(-1)
    minus = ((mean - sigma*innovation) @ basis.T).softmax(-1)
    p = (plus * expert_choice_prob).sum(-1)
    q = (minus * expert_choice_prob).sum(-1)
    return (p-q) / (p+q)


@torch.no_grad()
def information_returns(net, path, mode, negatives, stage):
    """Score factual trajectories and, when requested, conditional remaining gain."""
    theta = path['truth']
    if mode == 'variational_ba':
        states = path['belief_states']
        prior = net.model.log_prior(theta)
        final = net.belief.log_density(states[:, -1], theta)
        if stage is None:
            return final-prior, None
        rows = torch.arange(len(theta), device=theta.device)
        initial = net.belief.log_density(states[rows, (stage-1).clamp_min(0)], theta)
        return final-prior, final-torch.where(stage==0, prior, initial)
    particles = torch.cat((theta[:,None], negatives), 1)
    cumulative = theta.new_zeros(particles.shape[:2])
    prefix = torch.zeros_like(cumulative) if stage is not None else None
    for t, (x,y) in enumerate(zip(path['actions'], path['observations'])):
        ll = net.model.log_channel(particles, x[:,None], y[:,None])
        cumulative += ll
        if prefix is not None:
            prefix += (stage>t)[:,None] * ll
    log_final = cumulative.log_softmax(-1)
    terminal = math.log(particles.size(1)) + log_final[:,0]
    if prefix is None:
        return terminal, None
    gain = (log_final.exp() * (log_final-prefix.log_softmax(-1))).sum(-1)
    net.calls['router_particle_reductions'] += gain.numel() * particles.size(1)
    return terminal, gain


def training_draws(net, count, horizon, contrasts, generators, device):
    args = dict(dtype=torch.double, device=device)
    truth = net.model.prior((count,), generators[0])
    obs = torch.randn(count, horizon, 1, generator=generators[1], **args)
    route = torch.randn(count, horizon, 3, generator=generators[2], **args)
    choice = torch.rand(count, horizon, 1, generator=generators[4], **args)
    shift = torch.rand(count, 1, net.model.design_dim, generator=generators[4], **args)
    eps = torch.cat((route, choice, shift.expand(-1, horizon, -1)), -1)
    negatives = net.model.prior((count, contrasts), generators[3]) if contrasts else None
    return truth, obs, eps, negatives


def update(net, cfg, opts, u, mode, device, micro):
    batch, h, block = cfg['batch_size'], net.horizon, cfg['sampling_block']
    if batch % block or micro % block or block < 2:
        raise ValueError('Physical chunks must preserve independent leave-one-out blocks')
    if mode not in ('spce', 'variational_ba'):
        raise ValueError('Unknown design estimator')
    contrasts = cfg['contrasts'] if mode == 'spce' else 0
    sigma = cfg['router_sigma_start'] + (cfg['router_sigma_end'] - cfg['router_sigma_start']) * (
        (u-1)/max(cfg['joint_updates']-1, 1))
    stages = group_stages(cfg['seed']+701023*u, h, (batch + cfg['credit_group']-1)//cfg['credit_group'])
    generators = streams(device, cfg['seed']+100003*u)
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    totals = dict(spce_or_ba=0., posterior_nll=0., continuation_loss=0.)
    for start in range(0, batch, micro):
        n = min(micro, batch-start)
        pieces = [training_draws(net, block, h, contrasts, generators, device) for _ in range(n//block)]
        theta, noise, eps, neg = [torch.cat(items) if items[0] is not None else None for items in zip(*pieces)]
        path = trajectory(net, theta, noise, eps, sigma)
        records = path['records']
        index = None if net.uniform else torch.tensor(
            [stages[j//cfg['credit_group']] for j in range(start,start+n)], device=device)
        with torch.no_grad():
            returns, gain = information_returns(net, path, mode, neg, index)
            peers = returns.reshape(-1, block)
            baseline = ((peers.sum(1, keepdim=True)-peers)/(block-1)).reshape(-1)
        # Discrete candidate sampling: sum the log probabilities of the actual
        # actions, then multiply by the detached full-trajectory return.
        logp = torch.stack([r['action_logprob'] for r in records], 1).sum(1)
        design_loss = -((returns-baseline) * logp).mean()
        fit = posterior_loss(net, path)
        features = torch.stack([r['plan_inputs'] for r in records], 1)
        full_targets = torch.stack([r['full_value'] for r in records], 1)
        # Fitted policy improvement using this run's full-rollout action values.
        # Center per slate to fit the action differences that determine the policy.
        pred = net.continuation(features)
        continuation_loss = F.mse_loss(pred-pred.mean(-1,keepdim=True),
                                       full_targets-full_targets.mean(-1,keepdim=True))
        loss = design_loss + fit + continuation_loss
        if not net.uniform:
            rows = torch.arange(n, device=device)
            inputs = torch.stack([r['inputs'] for r in records], 1)[rows, index]
            mean = net.router(inputs)
            innovation = eps[rows,index,:3]
            choice_prob = torch.stack([r['expert_choice_prob'] for r in records], 1)[rows,index]
            sign = sign_given_choice(mean.detach(), innovation, sigma, net.basis, choice_prob)
            # Conditioning on the actual design accounts for both route alternatives.
            # Given that design, neither the likelihood nor any future policy input
            # depends on the unobserved sign. Use the complete factual suffix gain.
            direction = innovation * (sign*gain)[:,None] * (h/sigma)
            loss = loss - (mean * direction.detach()).sum(-1).mean()
        (loss * (n/batch)).backward()
        for key, value in zip(totals, (returns.mean(), fit, continuation_loss)):
            totals[key] += float(value.detach()) * n / batch
    norms = {}
    for name, opt in opts.items():
        params = opt.param_groups[0]['params']
        norms[name] = float(torch.nn.utils.clip_grad_norm_(params, cfg['group_gradient_cap'], error_if_nonfinite=True))
        opt.step()
        if u % cfg['decay_every'] == 0:
            opt.param_groups[0]['lr'] *= cfg['lr_decay']
    net.calls['continuation_updates'] += 1
    return dict(update=u, phase='joint', training_contrasts=contrasts, raw_gradient_norm=norms, **totals)


if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIG, StrategyPolicy, route_flag='--moe-sboed-v7', make_policy=build,
         train_update=update, policy_noise=deployment_noise)

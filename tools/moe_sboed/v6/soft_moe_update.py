"""From-scratch terminal sPCE training. No assigned auxiliary labels or critic."""
import math

import torch
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.staged_training import streams


def update(net, cfg, opts, u, mode, device, micro):
    from tools.moe_sboed.v6.information_experts import terminal_design_score
    if mode != 'spce' or net.control != 'primary':
        raise ValueError('Expected terminal sPCE and primary policy')
    batch, group, k = cfg['batch_size'], cfg['credit_group'], cfg['contrasts']
    if micro % group or batch % micro:
        raise ValueError('Invalid batch partition')
    gen = streams(device, cfg['seed'] + 100003*u)
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    log = u <= 5 or u % 25 == 0
    total = torch.zeros((), device=device, dtype=torch.double)
    if log:
        stats = total.new_zeros(4)
    for _ in range(0, batch, micro):
        # Fixed generation groups keep the data streams identical across arms
        # even when different microbatch sizes fit on the device.
        draws = []
        for _ in range(micro // group):
            th = net.model.prior((group,), gen[0])
            eps = torch.randn(group, net.horizon, 1, dtype=th.dtype, device=device, generator=gen[1])
            draws.append((th, eps, net.model.prior((group, k), gen[3])))
        th, eps, neg = [torch.cat(parts) for parts in zip(*draws)]
        path = trajectory(net, th, eps)
        score = terminal_design_score(net, path, mode, neg)
        (-score.sum() / batch).backward()
        total += score.detach().sum()/batch
        if log:
            w = torch.stack([r['g'].detach() for r in path['records']], 1)
            dist = torch.stack([(r['dispatch']-1/r['dispatch'].size(1)).abs().sum(1).mean()
                                for r in path['records']])
            stats += torch.stack(((score.detach()>math.log(.99*(k+1))).double().mean(),
                                  w.amax(-1).mean(), (w-.25).abs().mean(),
                                  dist.mean()*.5)) * (micro / batch)
        del path, score, draws, neg
    norms = {}
    for name, opt in opts.items():
        pars = opt.param_groups[0]['params']
        norms[name] = float(torch.nn.utils.clip_grad_norm_(
            pars, cfg['group_gradient_cap'], error_if_nonfinite=True))
        opt.step()
        if u % cfg['decay_every'] == 0:
            opt.param_groups[0]['lr'] *= cfg['lr_decay']
    row = dict(update=u, phase='joint', spce_or_ba=float(total),
               raw_gradient_norm=norms, training_contrasts=k)
    if log:
        if u == 1 and not net.uniform and not norms['router'] > 0:
            raise RuntimeError('Initial routing gradient missing')
        row.update(zip(('terminal_true_particle_mass_above_99pct_fraction',
                        'max_weight_mean','combine_abs_deviation','dispatch_tv'), stats.tolist()))
    return row


@torch.no_grad()
def development(net, cfg, mode):
    from tools.moe_sboed.v6.information_experts import terminal_design_score
    device = net.stage.weight.device
    gen = streams(device, cfg['validation_seed'])
    count = cfg['validation_cases']
    th = net.model.prior((count,), gen[0])
    noise = torch.randn(count, net.horizon, 1, dtype=th.dtype, device=device, generator=gen[1])
    neg = net.model.prior((count, cfg['contrasts']), gen[3])
    s = terminal_design_score(net, trajectory(net, th, noise), mode, neg)
    return dict(terminal_spce=float(s.mean()), case_se=float(s.std()/math.sqrt(count)),
                cases=count, contrasts=cfg['contrasts'])

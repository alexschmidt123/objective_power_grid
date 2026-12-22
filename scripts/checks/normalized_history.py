"""CPU correctness check on synthetic data. No evaluation bank or saved weights."""
import math
import sys

import torch

from src.research.moe_sboed.v6.history_soft_moe import LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.normalized_history import CONFIGS, NormalizedHistoryPolicy
from tools.moe_sboed.v6.information_experts import configuration, new, terminal_design_score, update


def reference(policy, prefix, mode):
    # Independent slot-by-slot implementation of Soft MoE, Algorithms 1 and 2.
    # Use the epsilon placement in Google's V-MoE reference code.
    h = policy.history_states(prefix)
    x = h[:, -1:] + (h - h.mean(1, keepdim=True))
    n = x.shape[1]
    d, c = x.new_full((len(x), n, 4), 1/n), x.new_full((len(x), n, 4), .25)
    if mode != 'uniform':
        phi = policy.router.phi
        norm_x = torch.sqrt((x*x).sum(2, keepdim=True) + 1.e-6)
        norm_phi = torch.sqrt((phi*phi).sum(0, keepdim=True) + 1.e-6)
        logits = torch.einsum('btd,di->bti', x/norm_x, phi/norm_phi) * policy.router.scale
        exp = logits.exp()
        if mode in ('full', 'dispatch'):
            d = exp/exp.sum(1, keepdim=True)
        if mode in ('full', 'combine'):
            c = exp/exp.sum(2, keepdim=True)
    slots = torch.einsum('bti,btd->bid', d, x)
    outputs = torch.stack([e(slots[:, i]) for i, e in enumerate(policy.experts)], 1)
    # Materialize all output tokens to check the newest-token optimization.
    y = torch.einsum('bti,bid->btd', c, outputs)
    return policy.head(y[:, -1]), d, c, slots


def compare(a, b):
    torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-9)


def check(h, seed):
    uniform_cfg, base = configuration(CONFIGS['uniform'])
    assert uniform_cfg['seed'] == seed
    baseline, _ = new(dict(uniform_cfg, architecture='history_soft_moe'),
                      base, h, True, 'cpu', LocationSoftMoE)
    rng = torch.Generator().manual_seed(125987+h)
    truth, noise, negatives = [torch.randn(*shape, generator=rng, dtype=torch.double)
                               for shape in [(4,4), (4,h,1), (4,16000,4)]]
    with torch.no_grad():
        old = trajectory(baseline, truth, noise)
    for mode, name in CONFIGS.items():
        cfg, _ = configuration(name)
        assert dict(cfg, mixing='uniform') == uniform_cfg and cfg['mixing'] == mode
        net, opts = new(cfg, base, h, mode == 'uniform', 'cpu', NormalizedHistoryPolicy)
        assert sum(p.numel() for p in net.router.parameters()) == (0 if net.uniform else 513)
        assert {id(p) for opt in opts.values() for g in opt.param_groups for p in g['params']} == {
            id(p) for p in net.parameters()}
        for key, value in baseline.named_parameters():
            torch.testing.assert_close(net.get_parameter(key), value, atol=0, rtol=0)
        if not net.uniform:
            assert net.router.scale.item() == 1 and net.router.phi.std() > 0
        for t in (0, 1, h-1):
            prefix = old['tokens'][:, :t].detach().requires_grad_(True)
            result, info = net(prefix)
            target, d, c, slots = reference(net, prefix, mode)
            compare(info['dispatch'], d)
            compare(info['combine'], c)
            compare(info['slots'], slots)
            compare(result, target)
            compare(result[:1], net(prefix[:1])[0])
            compare(d.sum(1), torch.ones_like(d[:, 0]))
            compare(c.sum(2), torch.ones_like(c[:, :, 0]))
            if t == h-1:
                params = (prefix, *net.parameters())
                g = torch.autograd.grad(result.square().sum(), params)
                ref = torch.autograd.grad(target.square().sum(), params)
                for a, b in zip(g, ref):
                    compare(a, b)
                if mode in ('full', 'dispatch'):
                    assert (d - 1/h).abs().max() > 1e-7
                if mode in ('full', 'combine'):
                    assert (c - .25).abs().max() > 1e-7
        path = trajectory(net, truth, noise)
        if net.uniform:
            compare(torch.stack(path['actions']), torch.stack(old['actions']))
        actual = terminal_design_score(net, path, 'spce', negatives)
        particles = torch.cat([truth[:, None], negatives], 1)
        ll = sum(-.5*((y[:, None]-net.model.mean(particles, x[:, None]))/net.model.sigma
                      ).square().squeeze(-1) for x,y in zip(path['actions'], path['observations']))
        expected = ll[:, 0] - ll.logsumexp(1) + math.log(16001)
        compare(actual, expected)
        params = tuple(net.parameters())
        grad = torch.autograd.grad(actual.sum(), params, retain_graph=True)
        reference_grad = torch.autograd.grad(expected.sum(), params)
        for a, b in zip(grad, reference_grad):
            torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-8)
        norms = {k:float(v.norm()) for k,v in zip(dict(net.named_parameters()), grad)}
        for key in ('encoder.', 'head.', *(f'experts.{i}.' for i in range(4))):
            assert sum(v for k,v in norms.items() if k.startswith(key)) > 0
        if not net.uniform:
            assert norms['router.phi'] > 0 and norms['router.scale'] > 0
        smoke = dict(cfg, seed=317923, batch_size=8, credit_group=4, contrasts=257)
        row = update(net, smoke, opts, 1, 'spce', 'cpu', 4)
        assert all(math.isfinite(z) and z>0 for z in row['raw_gradient_norm'].values())
        print('PASS', seed, h, mode, 'max_score_error', (actual-expected).abs().max().item(),
              'max_grad_error', max((a-b).abs().max().item() for a,b in zip(grad, reference_grad)),
              flush=True)


if __name__ == '__main__':
    torch.set_num_threads(1)
    for horizon in (15, 30):
        check(horizon, int(sys.argv[1]))

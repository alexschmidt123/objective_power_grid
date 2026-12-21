"""Disposable CPU checks only. Never load evaluation cases or trained weights."""
import math
import torch
from torch.testing import assert_close
from src.research.moe_sboed.v6.soft_moe import SoftRouter, LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.soft_moe import CONFIG, UNIFORM
from tools.moe_sboed.v6.information_experts import configuration, new, terminal_design_score, update

torch.set_num_threads(1)
torch.manual_seed(12021)
x = torch.randn(3, 7, 128, dtype=torch.double)
for mode in ('full', 'dispatch', 'combine', 'uniform'):
    r = SoftRouter(128, mode).double()
    d, c = r(x)
    if mode != 'uniform':
        def norm(v):
            return v / torch.sqrt((v*v).sum()+1e-6)
        logits = torch.stack([torch.stack([torch.stack(
            [norm(a).dot(norm(b)) for b in r.phi.T]) for a in z]) for z in x])
        scores = (logits*r.scale).exp()
        if mode != 'combine':
            assert_close(d, scores / scores.sum(1, keepdim=True))
        if mode != 'dispatch':
            assert_close(c, scores / scores.sum(2, keepdim=True))
    if mode in ('uniform', 'combine'):
        assert_close(d, torch.full_like(d, 1/7))
    if mode in ('uniform', 'dispatch'):
        assert_close(c, torch.full_like(c, .25))
    assert_close(d.sum(1), torch.ones_like(d[:, 0]))
    assert_close(c.sum(2), torch.ones_like(c[:, :, 0]))
print('PASS reference equations, normalization axes, all four mixing choices')

cfg, base = configuration(CONFIG)
uniform_cfg, _ = configuration(UNIFORM)
assert dict(cfg, mixing='uniform') == uniform_cfg
for h in (15, 30):
    nets = []
    for uniform, conf in [(False, cfg), (True, uniform_cfg)]:
        c = dict(conf, batch_size=8, credit_group=4, contrasts=32)
        n, opt = new(c, base, h, uniform, 'cpu', LocationSoftMoE)
        assert n.initialization_receipt['inherited_checkpoints'] == 0
        assert bool(list(n.router.parameters())) != uniform
        nets.append((n, opt, c))
    net = nets[0][0]
    for key, param in nets[1][0].state_dict().items():
        assert torch.equal(net.state_dict()[key], param), key
    truth = torch.randn(8, 4, dtype=torch.double)
    noise = torch.randn(8, h, 1, dtype=torch.double)
    neg = torch.randn(8, 32, 4, dtype=torch.double)
    with torch.no_grad():
        p = trajectory(net, truth, noise)
        pu = trajectory(nets[1][0], truth, noise)
        pf = trajectory(net, truth, noise, force_uniform=True)
        single = trajectory(net, truth[:1], noise[:1])
        other = noise.clone()
        other[:, h//2:] += 9
        changed = trajectory(net, truth, other)
        for t in range(h):
            row = p['records'][t]
            assert torch.all(pu['records'][t]['g']==.25)
            assert_close(pu['actions'][t], pf['actions'][t])
            assert_close(single['actions'][t], p['actions'][t][:1], atol=1e-8, rtol=1e-8)
            if t <= h//2:
                assert_close(p['actions'][t], changed['actions'][t])
            assert row['dispatch'].shape == (8, max(1,t), 4)
            assert torch.all(p['actions'][t].abs()<=4)
            expected = (row['combine'] @ torch.stack(row['responses'],1)).mean(1)
            assert_close(net.model.feasible(net.head(expected), []), p['actions'][t])
        a = p['tokens'][:,:6].flip(1)
        rotated, _ = net.step((a, None), p['actions'][:6], 6)
        assert_close(rotated, p['actions'][6])
        assert p['records'][6]['g'].std(0).mean()>0
        assert p['records'][6]['dispatch'].std(2).mean()>0
    def score():
        return terminal_design_score(net, trajectory(net, truth, noise), 'spce', neg).mean()
    theta = net.router.phi
    grad = torch.autograd.grad(score(), theta)[0]
    assert grad.norm()>0
    with torch.no_grad():
        saved = theta.clone()
        direction = grad/grad.norm()
        theta.copy_(saved + 1e-6*direction)
        plus = score()
        theta.copy_(saved - 1e-6*direction)
        minus = score()
        theta.copy_(saved)
        assert_close((plus-minus)/2e-6, grad.norm(), atol=1e-6, rtol=1e-3)
    for n, opts, c in nets:
        modules = [n.encoder, n.head, n.stage, *n.experts]
        if not n.uniform:
            modules.append(n.router)
        before = [next(m.parameters()).detach().clone() for m in modules]
        row = update(n, c, opts, 1, 'spce', 'cpu', 4)
        assert all(not torch.equal(next(m.parameters()), v) for m,v in zip(modules,before))
        assert ('router' in opts) != n.uniform
        assert math.isfinite(row['spce_or_ba'])
        assert not hasattr(n,'belief') and not hasattr(n,'task_heads')
        assert set(opts)==({'design'} if n.uniform else {'design','router'})
        from tools.moe_sboed.v6.information_experts import development
        assert math.isfinite(development(n, c, 'spce')['terminal_spce'])
        with torch.no_grad():
            for name in ['uniform', 'shuffled', 'e1', 'e2', 'e3', 'e4']:
                n.control = name
                result = trajectory(n, truth, noise)
                assert torch.isfinite(result['actions'][-1]).all()
            n.control = 'primary'
        print('PASS', h, c['mixing'], 'gradient norms', row['raw_gradient_norm'])
# No domain-specific data, labels, posterior or likelihood enters the core.
from src.research.moe_sboed.v6.soft_moe import SequentialSoftMoE, BenchmarkSoftMoE
from src.research.benchmarks import make_benchmark
from pathlib import Path
import yaml

for mode in ['full', 'uniform']:
    general = SequentialSoftMoE(7, 5, 8, cfg['expert_seeds'], ordered=True, mixing=mode).double()
    tokens = torch.randn(4, 3, 7, dtype=torch.double)
    logits, _ = general(tokens)
    assert logits.shape == (4, 5)
    assert not torch.allclose(general(tokens.flip(1))[0], logits)
    logits.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in general.parameters())
    for tag in ('sir/sir_ode_research', 'power_grid/ieee9_research_eig',
                'power_grid/ieee14_research_eig'):
        file = Path('configs') / (tag + '.yaml')
        raw = yaml.safe_load(file.read_text())
        raw['_config_path'] = str(file.resolve())
        if tag.startswith('power_grid/'):
            # CPU-only contract test. Instantiate just the policy-facing
            # attributes for the actual Grid.feasible and encode_action.
            # Grid.__init__ builds the PyCUDA simulator even for fake data.
            from types import SimpleNamespace
            from src.research.benchmarks import Grid
            b = Grid.__new__(Grid)
            b.name = raw['system']['name']
            b.observer = SimpleNamespace(bounds=tuple(raw['swing_equation']['probe_duration_bounds']))
            b.action_scale, b.obs_scale = b.observer.bounds[1], .05
            b.gap = float(raw['experiment']['min_duration_separation'])
        else:
            b = make_benchmark(raw)
        steps = int(raw['experiment']['step_number'])
        policy = BenchmarkSoftMoE(b, steps, cfg['expert_seeds'], ordered=True, mixing=mode).double()
        state, history = policy.initial(3), []
        for t in range(steps):
            action, _ = policy.step(state, history, t)
            assert action.shape == (3, b.action_dim) and torch.isfinite(action).all()
            lo, hi = (b.gap, b.end) if b.name=='sir_ode' else b.observer.bounds
            assert ((action>=lo) & (action<=hi)).all()
            if t:
                assert (action - history[-1] >= b.gap - 1e-9).all()
            obs = torch.randn(3, b.obs_dim, dtype=torch.double) * b.obs_scale
            state = policy.observe(state, policy.token(action, obs))
            history.append(action)
        print('PASS synthetic observed prefixes and action bounds', tag, mode, steps)
print('PASS checks complete', flush=True)

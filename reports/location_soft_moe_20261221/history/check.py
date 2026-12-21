"""Check the two independent routing paths and exact uniform recovery."""
from types import SimpleNamespace

import torch
from torch.nn import functional as F
from src.research.moe_sboed.v6.history_soft_moe import HistorySoftMoE


def check():
    torch.set_num_threads(1)
    benchmark = SimpleNamespace(action_dim=3, obs_dim=2)
    seeds = (101, 102, 103, 104)

    def build(mode):
        torch.manual_seed(48932)
        return HistorySoftMoE(benchmark, 9, seeds, mixing=mode, width=32).double()

    full, uniform = build('full'), build('uniform')
    assert not list(uniform.router.parameters())
    assert len({e[0].weight.detach().numpy().tobytes() for e in full.experts}) == 4
    x = torch.randn(7, 8, 5, dtype=torch.double)
    states = full.history_states(x)
    for t in range(9):
        p = x[:, :t]
        stage = torch.eye(9, dtype=x.dtype)[t].expand(7, -1)
        data = torch.cat((stage, F.pad(p, (0, 0, 0, 8-t)).flatten(1)), 1)
        h = full.encoder(full.stage(data))
        torch.testing.assert_close(states[:, t], h)
        torch.testing.assert_close(full.history_states(p), states[:, :t+1])
        reference = full.head(torch.stack([e(h) for e in full.experts]).mean(0))
        for net in (full, uniform):
            y, r = net(p)
            torch.testing.assert_close(y, reference)
            torch.testing.assert_close(r['g'], x.new_full((7, 4), .25))
            torch.testing.assert_close(r['slots'], h[:, None].expand(-1, 4, -1))

    assert not torch.allclose(full(x)[0], full(x.flip(1))[0])
    with torch.no_grad():
        full.router.phi.normal_(0, .08)
    y, r = full(x)
    z = states[:, -1:] + (states - states.mean(1, keepdim=True))
    logits = F.layer_norm(z, (32,)) @ full.router.phi
    slots = logits.softmax(1).transpose(1, 2) @ z
    features = torch.stack([e(slots[:, i]) for i, e in enumerate(full.experts)], 1)
    torch.testing.assert_close(y, full.head((logits.softmax(2) @ features)[:, -1]))
    torch.testing.assert_close(y[:1], full(x[:1])[0])
    torch.testing.assert_close(full(x, force_uniform=True)[0], uniform(x)[0])
    assert r['g'].std(0).mean() > 0
    for mode in ('dispatch', 'combine'):
        full.router.mixing = mode
        out = full(x)[0]
        assert not torch.allclose(y, out)
        assert not torch.allclose(out, uniform(x)[0])
    print('PASS causal history, explicit uniform reference, distinct experts, Soft MoE and both paths')


if __name__ == '__main__':
    check()

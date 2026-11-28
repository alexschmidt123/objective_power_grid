from pathlib import Path
import math

import pytest
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.objective import trajectory
from src.research.moe_sboed.v6.policy import build_policy
from src.research.moe_sboed.v6.shared_actor_critic import posterior_log_density, reward_to_go, training_terms

CFG = yaml.safe_load(Path("configs/moe_sboed/v6/observed_shared_ac_seed101.yaml").read_text())
AC = CFG["training"]["shared_actor_critic"]

@pytest.mark.parametrize("method", ["moe-sboed", "moe-sboed-uniform"])
def test_policy_and_gradients_match_reference_at_every_stage(method):
    old = dict(CFG, training={"objective": "terminal_spce_local_precision"})
    bench = LocationFinding(CFG)
    torch.manual_seed(101)
    original = build_policy(method, old, bench)
    torch.manual_seed(101)
    model = build_policy(method, CFG, bench)
    assert type(model) is type(original)
    assert model.state_dict().keys() == original.state_dict().keys()
    for name, tensor in original.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)
    histories = torch.randn(3, 30, 3, dtype=torch.double)
    state = model.start_history(histories)
    old_state = original.start_history(histories)
    for stage in range(30):
        ctx, features, weights = original.mixture(old_state,stage)
        reference = original.head(ctx + (weights.unsqueeze(-1)*features).sum(1))
        actual = model.policy_step(state,stage)[0]
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        want = torch.autograd.grad(reference.sum(),tuple(original.parameters()),allow_unused=True,retain_graph=True)
        got = torch.autograd.grad(actual.sum(),tuple(model.parameters()),allow_unused=True,retain_graph=True)
        for a,b in zip(got,want):
            if a is None or b is None:
                assert a is b
            else:
                torch.testing.assert_close(a,b,rtol=0,atol=0)
        old_state = original.update_history(old_state,histories[:,stage],stage)
        state = model.update_history(state,histories[:,stage],stage)

def test_posterior_density_and_return():
    torch.manual_seed(19)
    b,t,k = 3,5,4
    f = torch.randn(b,t,k,17,dtype=torch.double)
    w = torch.randn(b,t,k,dtype=torch.double).softmax(-1)
    truth = torch.randn(b,4,dtype=torch.double)
    q = posterior_log_density(f,w,truth,AC)
    normal = torch.distributions.Normal(f[..., :4], f[...,4:8].clamp(-4,1.5).exp())
    direct = sum(normal.log_prob(z[:,None,None]).sum(-1).exp() for z in (truth,truth.roll(2,-1))) / 2
    torch.testing.assert_close(q,(w*direct).sum(-1).log())
    torch.testing.assert_close(q,posterior_log_density(f,w,truth.roll(2,-1),AC))
    prior = -0.5*truth.square().sum(-1) - 2*math.log(2*math.pi)
    rewards = torch.cat((prior[:,None],q),1).diff(dim=1)
    targets = reward_to_go(q.requires_grad_(),truth)
    torch.testing.assert_close(targets,rewards.flip((1,)).cumsum(1).flip((1,)))
    assert not targets.requires_grad

@pytest.mark.parametrize("method", ["moe-sboed", "moe-sboed-uniform"])
def test_training_actions_and_shared_gradients(method):
    torch.manual_seed(101)
    bench = LocationFinding(CFG)
    model = build_policy(method,CFG,bench)
    truth = torch.randn(5,4,dtype=torch.double)
    noise = torch.randn(5,30,dtype=torch.double)
    exploration = torch.zeros(5,30,2,dtype=torch.double)
    with torch.no_grad():
        expected = trajectory(bench,model,truth,noise)[0]
    executed = []
    propagate = bench.propagate
    def record(truth, state, action):
        executed.append(action)
        return propagate(truth,state,action)
    bench.propagate = record
    loss, metrics = training_terms(bench,model,truth,noise,exploration,AC)
    torch.testing.assert_close(torch.stack(executed,1),expected,rtol=0,atol=0)
    assert not metrics.requires_grad and torch.isfinite(loss).all()
    exploration.normal_()
    loss,_ = training_terms(bench,model,truth,noise,exploration,AC)
    loss.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.head.weight.grad.abs().max() > 0
    for expert in model.experts:
        assert expert.features[-1].weight.grad.abs().max() > 0
    if model.router is not None:
        assert model.router[-1].weight.grad.abs().max() > 0

import torch
import pytest
from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.objective import scores
from src.research.moe_sboed.v6.policy import build_policy
from src.research.moe_sboed.v6.role_belief import invariant_moments

CFG = dict(horizon=30, location_finding=dict(design_bounds=[-4, 4]), architecture="scientific_role_moe",
           training=dict(objective="terminal_spce"))
BENCH = LocationFinding(CFG)


def make(method):
    torch.manual_seed(101)
    return build_policy(method, CFG, BENCH)


def test_matched_initialization_and_information_boundary():
    learned, uniform = [make(name) for name in ("moe-sboed", "moe-sboed-uniform")]
    for name, value in uniform.state_dict().items():
        torch.testing.assert_close(learned.state_dict()[name], value)
    assert uniform.router is None
    assert not torch.equal(uniform.experts[0][0].weight, uniform.experts[1][0].weight)
    x = torch.randn(3, 121, dtype=torch.double)
    y = x.clone()
    y[:, 1+4*6:] = 500
    torch.testing.assert_close(learned(x, 6), uniform(y, 6))
    torch.testing.assert_close(learned(x, 0), learned(-x, 0))
    state = learned.start_history(x)
    means = state.means[0]
    torch.testing.assert_close(means.T @ means / len(means) + state.covariance[0, 0],
                               torch.eye(4, dtype=x.dtype))
    features, weights = uniform.mixture(state, 0)
    torch.testing.assert_close(weights, torch.full_like(weights, .25))


def test_all_views_exchangeable_and_causal():
    model = make("moe-sboed")
    tokens = torch.randn(4, 30, 3, dtype=torch.double)
    state = model.start_history(tokens)
    order = [2, 3, 0, 1]
    swapped = state._replace(means=state.means[..., order],
                             covariance=state.covariance[..., order, :][..., order])
    for t in range(29):
        state = model.update_history(state, tokens[:, t], t)
        swapped = model.update_history(swapped, tokens[:, t], t)
        for left, right in zip(state.views, swapped.views):
            torch.testing.assert_close(left, right, rtol=1e-6, atol=1e-8)
        assert torch.linalg.eigvalsh(state.covariance.detach()).amin() > -1e-9
        torch.testing.assert_close(state.log_weights.exp().sum(-1), torch.ones_like(tokens[:, 0, 0]))
    assert all(view.abs().sum() > 0 for view in state.views)
    assert torch.isfinite(invariant_moments(state.means, state.covariance)).all()


@pytest.mark.parametrize("method", ["moe-sboed", "moe-sboed-uniform"])
def test_full_horizon_objective_trains_every_expert(method):
    model = make(method)
    truth, negatives, noise = [torch.randn(*shape, dtype=torch.double) for shape in ((8,4),(8,64,4),(8,30))]
    values = scores(BENCH, model, truth, negatives, noise)
    (-values.mean()).backward()
    for module in [model.encoder, *model.experts, model.head] + ([model.router] if model.router else []):
        grads = [p.grad for p in module.parameters()]
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum() for g in grads) > 0

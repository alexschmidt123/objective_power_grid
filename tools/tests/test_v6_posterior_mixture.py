import math
import pytest
import torch

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.posterior_mixture import (
    PosteriorMixture, component_summary, coordinates, log_density, log_prior, prefix_fit, training_terms)
from src.research.moe_sboed.v6.posterior_calibration import check

BENCH = LocationFinding(dict(location_finding=dict(design_bounds=[-4,4])))
DT = torch.float64


def test_prior_and_mixture_against_independent_density():
    torch.manual_seed(14)
    model = PosteriorMixture("moe-sboed", 4)
    truth = torch.randn(11, 4, dtype=DT)
    state = model.start_history(truth)
    torch.testing.assert_close(log_density(model.posterior(state, 0), truth), log_prior(truth))
    mean, chol, logits = model.posterior(model.update_history(state, truth[:, :3], 0), 1)
    gaussian = torch.distributions.MultivariateNormal(mean, scale_tril=chol)
    z = coordinates(truth)
    reflected = coordinates(truth.roll(2, -1))
    ref = (gaussian.log_prob(z[:, None]).exp() + gaussian.log_prob(reflected[:, None]).exp())/2
    torch.testing.assert_close(log_density((mean, chol, logits), truth), (logits.softmax(-1)*ref).sum(-1).log())
    reflection = truth.new_tensor([1,1,-1,-1])
    torch.testing.assert_close(component_summary(mean, chol),
            component_summary(mean*reflection, chol*reflection[:, None]*reflection))
    torch.testing.assert_close(log_density((mean, chol, logits), truth),
                               log_density((mean, chol, logits), truth.roll(2, -1)))


@pytest.mark.parametrize("method", ["moe-sboed", "moe-sboed-uniform"])
def test_gradient_paths(method):
    torch.manual_seed(117)
    model = PosteriorMixture(method, 4)
    truth = torch.randn(12, 4, dtype=DT)
    noise = torch.randn_like(truth)
    gain, prefix = training_terms(BENCH, model, truth, noise)
    assert torch.autograd.grad(prefix.sum(), model.head.weight, allow_unused=True, retain_graph=True)[0] is None
    gain.mean().backward()
    for group in [model.head, *(e.density for e in model.experts), *(e.design_features for e in model.experts)]:
        assert all(torch.isfinite(p.grad).all() for p in group.parameters())
        assert sum(p.grad.abs().sum() for p in group.parameters()) > 0
    if model.router is not None:
        assert model.router[-1].weight.grad.abs().sum() > 0
    # Check the pathwise design gradient with the same latent and simulator noise.
    grad = model.head.bias.grad[0].item()
    with torch.no_grad():
        eps = 1e-5
        model.head.bias[0] += eps
        hi = training_terms(BENCH, model, truth, noise)[0].mean().item()
        model.head.bias[0] -= 2*eps
        lo = training_terms(BENCH, model, truth, noise)[0].mean().item()
    assert math.isclose(grad, (hi-lo)/(2*eps), rel_tol=1e-4, abs_tol=1e-7)


def test_causal_matched_pair_and_calibration():
    torch.manual_seed(101)
    learned = PosteriorMixture("moe-sboed", 4)
    torch.manual_seed(101)
    uniform = PosteriorMixture("moe-sboed-uniform", 4)
    assert uniform.router is None
    for name, value in uniform.state_dict().items():
        torch.testing.assert_close(learned.state_dict()[name], value)
    x = torch.randn(7, 17, dtype=DT)
    y = x.clone()
    y[:, 9:] = 1e6
    torch.testing.assert_close(uniform(x, 2), learned(y, 2))
    report = check(learned, BENCH, cases=512, draws=128)
    initial = report["stages"][0]
    assert abs(initial["gain_over_prior_nats"]) < 1e-12
    assert .84 < initial["hpd90_fraction"] < .95
    assert len(report["stages"]) == 4


@pytest.mark.parametrize("method", ["moe-sboed", "moe-sboed-uniform"])
def test_identical_experts_config(method):
    from pathlib import Path
    import yaml
    from src.research.moe_sboed.v6.policy import build_policy

    folder = Path(__file__).resolve().parents[2] / "configs/moe_sboed/v6"
    cfg = yaml.safe_load((folder / "posterior_mixture_identical_seed101.yaml").read_text())
    original = yaml.safe_load((folder / "posterior_mixture_seed101.yaml").read_text())
    torch.manual_seed(101)
    model = build_policy(method, cfg, BENCH)
    torch.manual_seed(101)
    ref = build_policy(method, original, BENCH)
    assert cfg["training"].pop("expert_initialization") == "identical" and cfg == original
    for name, p in model.named_parameters():
        if not name.startswith("experts.") or name.startswith("experts.0."):
            assert torch.equal(p, dict(ref.named_parameters())[name])
    for params in zip(*(expert.parameters() for expert in model.experts)):
        assert len({p.data_ptr() for p in params}) == 4
        assert all(p.requires_grad and torch.equal(p, params[0]) for p in params)
    assert not torch.equal(ref.experts[0].density[0].weight, ref.experts[1].density[0].weight)
    truth = torch.randn(4, 4, dtype=DT)
    noise = torch.randn(4, model.horizon, dtype=DT)
    gain, prefix = training_terms(BENCH, model, truth, noise)
    (-(gain + prefix).mean()).backward()
    for params in zip(*(expert.parameters() for expert in model.experts)):
        for p in params:
            torch.testing.assert_close(p.grad, params[0].grad, atol=1e-10, rtol=1e-10)

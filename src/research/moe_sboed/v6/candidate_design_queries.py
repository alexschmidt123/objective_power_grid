"""Private expert reads for the scalar Gaussian location likelihood."""
import torch
from torch import nn

from .information_experts import upper


class CandidateDesignQueries(nn.Module):
    """All roles inspect the same feasible designs. No simulated truth is an input."""
    def __init__(self, model):
        super().__init__()
        self.model = model
        d = model.latent_dim
        a = model.design_dim
        axes = torch.eye(a, dtype=torch.float64)
        self.register_buffer('directions', torch.cat((axes, -axes)))
        count = 2 * a
        triangle = d * (d + 1) // 2
        self.widths = (triangle + count * (a + d), count * (a + 3),
                       count * (a + triangle), count * (a + 2 * count + 2))

    def forward(self, nodes, logw, history, future, calls):
        model = self.model
        w = logw.exp()
        center = (w.unsqueeze(-1) * nodes).sum(1)
        centered = nodes - center[:, None]
        cov = centered.transpose(1, 2) @ (w.unsqueeze(-1) * centered)
        anchor = model.query_anchor(center)
        # A one-prior-SD offset in each physical axis, bounded on approach to the box edge.
        lo, hi = model.benchmark.design_bounds
        normalized = anchor[:, None] + (2 / (hi-lo)) * (1-anchor.abs())[:, None] * self.directions
        designs = model.query_design(normalized, history)
        pred = model.predictions(nodes, designs, history)
        calls['expert_candidate_predictive_means'] += pred.numel()
        noise = model.noise_variance(history)
        mean = (pred * w[:, None]).sum(-1)
        residual = pred - mean.unsqueeze(-1)
        var = (residual.square() * w[:, None]).sum(-1)
        # Cov(theta,y) / SD(y) gives the signed, linearly observable latent direction.
        observable = ((residual * w[:, None]) @ centered) / (var + noise).sqrt().unsqueeze(-1)
        geometry = torch.cat((upper(cov), torch.cat((normalized, observable), -1).flatten(1)), -1)
        # For equal scalar Gaussian noise, E pairwise KL = Var[predictive mean] / noise variance.
        pos = (residual.clamp_min(0).square() * w[:, None]).sum(-1)
        discrimination = torch.cat((normalized, torch.stack((mean, var/noise, pos/noise), -1)), -1)
        factors = model.score_factors(nodes[:, None], designs, None, history)
        calls['expert_candidate_fisher_scores'] += pred.numel()
        fisher = factors.transpose(-1, -2) @ (factors * w[:, None, :, None])
        sensitivity = torch.cat((normalized, upper(fisher)), -1)
        if future:
            # Two predictive moment scenarios. Each can prefer a different next candidate.
            sd = (var + noise).sqrt()
            observations = torch.stack((mean - sd, mean + sd), -1)
            error = observations.unsqueeze(-1) - pred.unsqueeze(-2)
            updated = (logw[:, None, None] - error.square() / (2*noise)).softmax(-1)
            calls['expert_opportunity_scenario_likelihoods'] += error.numel()
            post = updated.flatten(1, 2)
            # Centering by the old mean stabilizes the conditional variance calculation.
            expected = post @ residual.transpose(1, 2)
            second = post @ residual.square().transpose(1, 2)
            utility = 0.5 * torch.log1p((second - expected.square()).clamp_min(0) / noise)
            utility = utility.unflatten(1, (pred.size(1), 2))
            calls['expert_opportunity_followup_utilities'] += utility.numel()
            # Gaussian predictive entropy bound used as a proxy, not exact adaptive EIG.
            adaptive = (utility.softmax(-1) * utility).sum(-1)
            opportunity = torch.cat((normalized, utility.flatten(2), adaptive), -1).flatten(1)
        else:
            opportunity = nodes.new_zeros(len(nodes), self.widths[-1])
        return tuple(x.flatten(1).asinh() for x in (geometry, discrimination, sensitivity, opportunity))

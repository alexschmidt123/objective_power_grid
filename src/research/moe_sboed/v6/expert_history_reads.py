"""Four normalized, order-invariant reads of completed location measurements."""
import torch
from torch import nn
from torch.nn import functional as F


class ExpertHistoryReads(nn.Module):
    def __init__(self, token_dim, width, horizon, output_dim, expert_seeds):
        super().__init__()
        self.width = width
        self.token = nn.Sequential(nn.Linear(token_dim, width), nn.SiLU(),
                                   nn.Linear(width, width), nn.Tanh())
        self.query = nn.Linear(width, len(expert_seeds), bias=False)
        with torch.no_grad():
            for row, seed in zip(self.query.weight, expert_seeds):
                gen = torch.Generator().manual_seed(seed + 1_000_000)
                row.normal_(std=width**-0.5, generator=gen)
        self.project = nn.Linear(horizon + width, output_dim)

    def initial(self, batch):
        return self.query.weight.new_zeros(batch, self.query.out_features, self.width + 1)

    def contributions(self, values):
        # Bounded logits permit stable online accumulation of exact softmax reads.
        mass = (4 * torch.tanh(self.query(values) / 4)).exp()
        return mass.unsqueeze(-1) * F.pad(values, (0, 1), value=1.).unsqueeze(-2)

    def append(self, sums, token):
        return sums + self.contributions(self.token(token))

    def read(self, sums, stage, *, private=False):
        mass = sums[..., -1:]
        pooled = sums[..., :-1] / torch.where(mass > 0, mass, torch.ones_like(mass))
        stage = stage[:, None].expand(-1, sums.size(1), -1)
        inputs = torch.cat((pooled, stage), dim=-1)
        if private:
            return F.linear(inputs, self.project.weight.detach(), self.project.bias.detach()).relu()
        return self.project(inputs).relu()

    def private_inputs(self, tokens, stages, stage_vectors):
        # Recompute only the sampled prefixes for per-expert auxiliary gradients.
        # The shared token/project parameters train through the terminal design score.
        with torch.no_grad():
            values = self.token(tokens.detach())
        mask = torch.arange(tokens.size(1), device=tokens.device)[None, :] < stages[:, None]
        sums = (self.contributions(values) * mask[..., None, None]).sum(1)
        return self.read(sums, stage_vectors, private=True)

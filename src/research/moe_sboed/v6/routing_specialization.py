"""Soft routing among four initially identical experts on common Bayesian evidence."""
from copy import deepcopy

import torch
from torch import nn

from .information_experts import BoundedQuery, InformationExperts


class RoutingSpecialization(InformationExperts):
    def build_experts(self, ctx, commands, widths):
        # These four mathematical measurements describe the same history for every
        # expert. None belongs to a particular routing slot.
        self.evidence_queries = nn.ModuleList(
            BoundedQuery(ctx, command, width) for command, width in zip(commands, widths)
        )
        prototype = nn.Sequential(
            nn.Linear(ctx + sum(widths), 128), nn.SiLU(),
            nn.Linear(128, 128), nn.SiLU(),
            nn.LayerNorm(128, eps=1e-5, elementwise_affine=False),
        )
        self.experts = nn.ModuleList([prototype] + [deepcopy(prototype) for _ in range(3)])

    @property
    def query_modules(self):
        return self.evidence_queries

    def encode_responses(self, responses, gains, context, summary):
        evidence = [value.asinh() * gain for value, gain in zip(responses, gains)]
        common = torch.cat([context, summary, *evidence], dim=-1)
        return torch.stack([expert(common) for expert in self.experts], dim=1)

    def fuse(self, features, gates):
        # Algebraically the simplex-weighted sum. Centering makes the result
        # independent of gate rounding when the four feature vectors coincide.
        center = features.mean(dim=1, keepdim=True)
        return center[:, 0] + (gates[..., None] * (features - center)).sum(dim=1)

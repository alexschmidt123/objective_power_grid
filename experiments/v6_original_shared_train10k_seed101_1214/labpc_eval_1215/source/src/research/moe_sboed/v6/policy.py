"""Homogeneous residual feature experts for the T=30 location benchmark."""
import torch
from torch import nn

from src.research.policies import mlp


METHODS = ("moe-sboed", "moe-sboed-uniform", *(f"moe-sboed-e{i}" for i in range(1, 5)))


class LocationMoE(nn.Module):
    kind = "location_moe_v6"

    def __init__(self, method, horizon):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.horizon = horizon
        self.encoder = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.head = nn.Linear(17, 2)
        # Draw the identical seed-specific four slots for every arm. A standalone
        # arm keeps only its own fresh slot; no other slot is registered or trained.
        slots = [mlp(17, 64, 17) for _ in range(4)]
        self.experts = nn.ModuleList(slots if method in METHODS[:2] else [slots[METHODS.index(method) - 2]])
        self.router = nn.Linear(17, 4) if method == METHODS[0] else None
        self.double()

    def start_history(self, sample):
        return sample.new_zeros(len(sample), 16)

    def update_history(self, encoded, token, stage):
        return encoded + self.encoder(token)

    def weights(self, context):
        if self.router is not None:
            return self.router(context).softmax(-1)
        return context.new_full((len(context), len(self.experts)), 1 / len(self.experts))

    def design_logits(self, encoded, stage):
        context = torch.cat((encoded, encoded.new_full((len(encoded), 1), stage / self.horizon)), -1)
        expert_features = torch.stack([expert(context) for expert in self.experts], 1)
        mixed = (self.weights(context).unsqueeze(-1) * expert_features).sum(1)
        return self.head(context + mixed)

    def forward(self, features, stage):
        # Interface used by the existing rollout. Location history stores x/4 and y/3.
        slots = features[:, 1:].reshape(len(features), self.horizon, 4)
        encoded = self.encoder(slots[:, :stage, :3]).sum(1)
        return self.design_logits(encoded, stage)

def build_policy(method, cfg, benchmark):
    architecture = cfg.get("architecture", "residual_sum")
    if architecture == "posterior_mixture_moe":
        from src.research.moe_sboed.v6.posterior_mixture import PosteriorMixture
        if benchmark.name != "location_finding" or cfg["training"]["objective"] != "terminal_variational_mixture":
            raise ValueError("Posterior mixture requires the two-source location variational objective")
        return PosteriorMixture(method, cfg["horizon"], cfg["training"].get("expert_initialization", "independent"))
    if architecture == "scientific_role_moe":
        from src.research.moe_sboed.v6.role_belief import ScientificRoleMoE
        if cfg["training"]["objective"] != "terminal_spce":
            raise ValueError("Scientific role comparison uses full-horizon sPCE")
        return ScientificRoleMoE(method, cfg["horizon"], benchmark)
    if architecture == "relative_history_moe":
        from src.research.moe_sboed.v6.relative_history import RelativeHistoryMoE
        if benchmark.name != "location_finding" or benchmark.design_bounds != [-4, 4]:
            raise ValueError("Relative-history policy requires the canonical location bounds")
        if cfg["training"]["objective"] not in ("terminal_spce", "terminal_spce_local_precision"):
            raise ValueError("Unexpected relative-history objective")
        return RelativeHistoryMoE(method, cfg["horizon"])
    if architecture in ("observed_history_moe", "structured_history_moe"):
        from src.research.moe_sboed.v6.observed_history import ObservedHistoryMoE
        allowed = ("terminal_spce", "terminal_spce_local_precision", "shared_variational_actor_critic") if architecture == "observed_history_moe" else ("terminal_spce",)
        if benchmark.name != "location_finding" or cfg["training"]["objective"] not in allowed:
            raise ValueError("Unsupported observed-history location objective")
        if architecture == "structured_history_moe":
            from src.research.moe_sboed.v6.structured_history import StructuredHistoryMoE
            return StructuredHistoryMoE(method, cfg["horizon"])
        return ObservedHistoryMoE(method, cfg["horizon"])
    if architecture == "residual_sum":
        return LocationMoE(method, cfg["horizon"])
    if architecture == "fresh_history_query":
        from src.research.moe_sboed.v6.history_query import HistoryQueryPolicy
        return HistoryQueryPolicy(method, cfg, benchmark)
    if architecture == "belief_expert_history":
        from src.research.moe_sboed.v6.belief_policy import BeliefHistoryPolicy
        return BeliefHistoryPolicy(method, cfg, benchmark)
    if architecture == "expert_history":
        from src.research.moe_sboed.v6.feature_policy import FeaturePolicy
        return FeaturePolicy(
            method, cfg["horizon"], benchmark.action_dim, benchmark.obs_dim, expert_history=True,
            router_uniform_fraction=cfg.get("router_uniform_fraction", 0.0),
        )
    if architecture == "independent_feature":
        from src.research.moe_sboed.v6.feature_policy import FeaturePolicy
        if cfg.get("training", {}).get("objective") == "vsoed_gmm_i":
            from src.research.moe_sboed.v6.variational import NativeFeaturePolicy
            return NativeFeaturePolicy(method, cfg["horizon"], benchmark.action_dim, benchmark.obs_dim).float()
        return FeaturePolicy(method, cfg["horizon"], benchmark.action_dim, benchmark.obs_dim)
    raise ValueError(f"Unknown V6 architecture: {architecture}")

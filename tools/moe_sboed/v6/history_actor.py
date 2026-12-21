"""Full-horizon pathwise policy gradient for four jointly trained experts."""
import os
from pathlib import Path
import torch
from torch import nn
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path("configs/moe_sboed/v6/history_actor_8k.yaml")


class HistoryActor(nn.Module):
    """Compare each expert with the current mean feature and design."""
    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.LayerNorm(137), nn.Linear(137, 64),
                                   nn.SiLU(), nn.Linear(64, 34, bias=False))
        self.key = nn.Linear(128, 32, bias=False)
        nn.init.zeros_(self.query[-1].weight)

    def forward(self, inputs):
        context, slots, shifts = inputs.split((137, 512, 8), -1)
        features = slots.reshape(-1, 4, 128)
        relative = features - features.mean(1, keepdim=True)
        q, direction = self.query(context).split((32, 2), -1)
        feature_score = (self.key(relative) * q[:, None]).sum(-1) / (32 ** .5)
        design_score = (shifts.reshape(-1, 4, 2) * direction[:, None]).sum(-1)
        return (feature_score + design_score).softmax(-1)


class RoutedDesign(CollaborativeSoft):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__(model, horizon, uniform, cfg)
        if uniform or not self.shared_features or cfg["uniform_updates"] or cfg["guided_updates"]:
            raise ValueError("Only independent joint learned routing is allowed")
        self.router = HistoryActor()
        self.arm = "learned"
        self.initialization_receipt.update(
            actor="continuous pathwise gradient of terminal sPCE",
            initial_weights=[.25]*4, critic=False, pretraining=False)

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        # Build the same four task features without invoking a second actor.
        uniform, info = super().step(state, history, t, force_uniform=True)
        if force_uniform or self.arm == "uniform":
            return uniform, info
        f = info["features"]
        # Decoder responses to 40/20/20/20 preferences. Use only the observed prefix.
        mean = f.mean(1, keepdim=True)
        probes = self.model.feasible(self.head(.8*mean + .2*f), history)
        shifts = (probes - uniform[:, None])/self.model.benchmark.action_scale
        inputs = torch.cat((info["inputs"], shifts.flatten(1)), dim=-1)
        w = self.router(inputs)
        self.calls["router_probe_head_decodes"] += 5*len(w)
        if self.arm == "shuffled":
            w = w.roll(1, dims=0)
        if intervention is not None:
            w = intervention(w)
        info.update(g=w, inputs=inputs)
        x = self.model.feasible(self.head((w[..., None]*f).sum(1)), history)
        return x, info


if __name__ == "__main__":
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    main(CONFIG, RoutedDesign, route_flag="--history-actor")

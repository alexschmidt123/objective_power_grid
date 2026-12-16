"""Full-trajectory direct sPCE for the same design actor used by native joint BA."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.information_experts import EvidenceEncoder
from src.research.moe_sboed.v6.native_collaborative import NativeCollaborativeActor
from src.research.moe_sboed.v6.staged_information import CubatureBelief
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path("configs/moe_sboed/v6/native_joint_direct_spce.yaml")


class DirectJointActor(NativeCollaborativeActor):
    # Match the four independent task objectives used by the direct sPCE trainer.
    task_targets = CollaborativeSoft.task_targets
    auxiliary_losses = CollaborativeSoft.auxiliary_losses
    losses_from_features = CollaborativeSoft.losses_from_features
    observe = CollaborativeSoft.observe
    prospective_tasks = False
    action_discrimination = False

    def __init__(self, model, horizon, uniform, cfg):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(cfg["actor_seed"])
            super().__init__(horizon, uniform, cfg)
        self.deterministic_gate = cfg.get("frozen_expert_gate", False) and not cfg.get("separate_rl", False)
        if self.deterministic_gate and (not cfg["joint_pathwise_gate"] or not cfg["task_initialized_routing"]
                or any(cfg[key] != 0 for key in ("router_sigma_start", "router_sigma_end", "deployment_sigma"))):
            raise ValueError("The frozen-expert gate requires direct gradients, design probes and zero routing noise")
        self.model = model
        self.calls = Counter()
        self.router.requires_grad_(not uniform)
        self.belief = CubatureBelief(model, cfg["posterior_width"], cfg["components"])
        self.belief.encoder = EvidenceEncoder(3, cfg["posterior_width"])
        self.register_buffer("stages", torch.eye(horizon))
        probes = np.random.default_rng(cfg["hypothesis_seed"]).standard_normal((16, 4))
        self.register_buffer("hypotheses", torch.from_numpy(probes))
        self.initialization_receipt = dict(expert_seeds=cfg["expert_seeds"], actor_seed=cfg["actor_seed"],
                                           inherited_checkpoints=0, task_calibration=self.calibration)

    def gate_weights(self, x, encoded, features, eps=None, force_uniform=False):
        return super().gate_weights(x, encoded, features, None if self.deterministic_gate else eps,
                                    force_uniform=force_uniform)

    def design_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith("belief.")]

    def initial(self, batch):
        ref = self.encoder[0].weight
        return ref.new_zeros(batch, 0, 3), ref.new_zeros(batch, self.belief.encoder.hidden_size)

    def expert_reads(self, state, history, t, encoded):
        return self.fusion_features(encoded), {}

    def design_context(self, state, history, t):
        prefix, _ = state
        batch = len(prefix)
        padded = F.pad(prefix, (0, 0, 0, self.horizon-1-t))
        x = torch.cat((self.stages[t].expand(batch, -1),
                       padded[:, :, :2].flatten(1) * self.model.benchmark.action_scale,
                       padded[:, :, 2] * self.model.benchmark.obs_scale), -1)
        encoded = self.encoder(x)
        features, context = self.expert_reads(state, history, t, encoded)
        return x, encoded, features, context

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        self.sigma = sigma
        x, encoded, features, context = self.design_context(state, history, t)
        before = self.probe_decodes
        gates = self.gate_weights(x, encoded, features, eps,
                                  force_uniform=force_uniform or self.phase == 'uniform')
        self.calls['router_probe_head_decodes'] += self.probe_decodes - before
        if intervention is not None:
            gates = intervention(gates)
        slots = (gates.unsqueeze(-1) * features).flatten(-2)
        action = -4 + 8*self.decode_slots(slots).sigmoid()
        return action, dict(g=gates, encoded=encoded, responses=features.unbind(-2), **context)


if __name__ == "__main__":
    main(CONFIG, DirectJointActor, route_flag="--joint-direct-spce",
         additional_configs=(CONFIG.with_name("native_frozen_expert_gate_spce.yaml"),))

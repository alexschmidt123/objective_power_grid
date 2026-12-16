"""Check equivalence with the fresh reference before the query projections start learning."""
import os

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new, terminal_design_score
from tools.moe_sboed.v6.joint_direct_spce import DirectJointActor
from tools.moe_sboed.v6.zero_query_gate import CONFIG, ZeroQueryActor
from tools.tests import test_frozen_expert_gate


class ZeroQueryGateTest(test_frozen_expert_gate.FrozenExpertGateTest):
    config = CONFIG
    actor = ZeroQueryActor

    def test_reference_trajectory_and_first_design_gradients(self):
        cfg, base = configuration(self.config)
        ref_cfg, _ = configuration(self.config.with_name("native_frozen_expert_gate_spce.yaml"))
        self.assertEqual({k: v for k, v in cfg.items()
                          if k not in ("candidate_design_queries", "query_projection_initialization")}, ref_cfg)
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        for horizon in (15, 30):
            with self.subTest(horizon=horizon):
                reference, _ = new(ref_cfg, base, horizon, False, device, DirectJointActor)
                policy, optimizers = new(cfg, base, horizon, False, device, self.actor)
                generator = torch.Generator(device=device).manual_seed(815)
                def draw(*shape):
                    return torch.randn(shape, generator=generator, device=device, dtype=torch.float64)
                truth, noise, negatives = draw(8, 4), draw(8, horizon, 1), draw(8, 32, 4)
                trajectories = []
                for net in (reference, policy):
                    net.phase = "uniform"
                    net.belief.requires_grad_(False)
                    path = trajectory(net, truth, noise, force_uniform=True)
                    trajectories.append(path["tokens"].detach())
                    (-terminal_design_score(net, path, "spce", negatives).mean()).backward()
                torch.testing.assert_close(*trajectories, rtol=0, atol=0)
                new_parameters = dict(policy.named_parameters())
                for name, p in reference.named_parameters():
                    torch.testing.assert_close(p, new_parameters[name], rtol=0, atol=0)
                    if p.grad is not None:
                        torch.testing.assert_close(p.grad, new_parameters[name].grad)
                for projection in policy.query_projections:
                    weight = projection.weight
                    self.assertEqual(torch.count_nonzero(weight).item(), 0)
                    self.assertTrue(torch.isfinite(weight.grad).all())
                    self.assertGreater(weight.grad.norm().item(), 0)
                optimizers["design"].step()
                self.assertTrue(all(p.weight.norm().item() > 0 for p in policy.query_projections))

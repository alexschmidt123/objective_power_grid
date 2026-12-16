"""Verify uniform expert training and isolated likelihood-based router training."""
import os
import unittest

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from src.research.v6_retirement import check_training
from tools.moe_sboed.v6.information_experts import configuration, frozen_module_hashes, new, update
from tools.moe_sboed.v6.shared_feature_cycle import CONFIG, CollaborativeSoft


class TwoPhaseTrainingTest(unittest.TestCase):
    def test_freeze_boundary_and_same_expert_control(self):
        torch.set_num_threads(1)
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        for horizon in (15, 30):
            with self.subTest(horizon=horizon):
                recipe = CONFIG.with_name(f"shared_feature_two_phase_t{horizon}_spce_10k.yaml")
                cfg, base = configuration(recipe)
                check_training(recipe, cfg, ["--shared-feature-cycle"])
                self.assertNotIn("expert_router_cycle", cfg)
                self.assertEqual((cfg["uniform_updates"], cfg["joint_updates"], cfg["contrasts"]),
                                 (14000, 6000, 10000))
                cfg.update(batch_size=4, credit_group=2, auxiliary_prefix_batch=4)
                net, opts = new(cfg, base, horizon, False, device, CollaborativeSoft)
                gate = [p.detach().clone() for p in net.router.parameters()]
                before = frozen_module_hashes(net)
                def roll(force_uniform=False):
                    return trajectory(net, truth, noise, eps, .15, force_uniform=force_uniform)
                truth = torch.ones(4, 4, device=device, dtype=torch.double)
                noise = truth.new_zeros(4, horizon, 1)
                eps = truth.new_ones(4, horizon, 3)
                row = update(net, cfg, opts, 14000, "spce", device, 4)
                self.assertEqual(set(row["raw_gradient_norm"]), {"design", "posterior"})
                self.assertEqual(net.phase, "uniform")
                with torch.no_grad():
                    uniform = roll()
                    self.assertTrue(all((r["g"] == .25).all() for r in uniform["records"]))
                locked = frozen_module_hashes(net)
                self.assertNotEqual(before["experts"], locked["experts"])
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(gate, net.router.parameters())))
                row = update(net, cfg, opts, 14001, "spce", device, 4)
                self.assertEqual(set(row["raw_gradient_norm"]), {"router"})
                self.assertIsNone(row["posterior_nll"])
                self.assertEqual(locked, frozen_module_hashes(net))
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(gate, net.router.parameters())))
                with torch.no_grad():
                    learned = roll()
                    fixed = roll(force_uniform=True)
                    torch.testing.assert_close(uniform["tokens"], fixed["tokens"], atol=0, rtol=0)
                    self.assertTrue(all((r["g"] > 0).all() for r in learned["records"]))
                    self.assertFalse(torch.equal(learned["tokens"], fixed["tokens"]))

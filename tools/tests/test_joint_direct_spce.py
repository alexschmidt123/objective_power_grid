import os
import unittest
from unittest.mock import patch

import torch

from tools.moe_sboed.v6.information_experts import configuration, new, update
from tools.moe_sboed.v6.joint_direct_spce import CONFIG, DirectJointActor
from tools.moe_sboed.v6.native_collaborative import settings, build, CONFIG as BA_CONFIG


class JointDirectSPCE(unittest.TestCase):
    def test_native_actor_and_direct_updates(self):
        torch.set_num_threads(1)
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        cfg, base = configuration(CONFIG)
        self.assertEqual((cfg["joint_updates"], cfg["batch_size"], cfg["contrasts"]), (20000, 2000, 8000))
        cfg.update(batch_size=8, contrasts=16, credit_group=4, auxiliary_prefix_batch=6)
        bacfg, _, _ = settings(BA_CONFIG.with_name("native_joint_actor.yaml"))
        for horizon in (15, 30):
            with self.subTest(horizon=horizon):
                net, opts = new(cfg, base, horizon, False, device, DirectJointActor)
                net.phase = "joint"
                self.assertEqual(set(opts), {"design", "posterior"})
                native, _ = build(bacfg, horizon, False)
                actor = native.actor_net.to(device).double()
                # Both policies implement the same physical action for a nonempty history.
                prefix = torch.randn(8, 2, 3, device=device, dtype=torch.float64)
                hidden = net.initial(8)[1]
                eps = torch.randn(8, 3, device=device, dtype=torch.float64)
                d = prefix[:, :, :2] * net.model.benchmark.action_scale
                y = prefix[:, :, 2:] * net.model.benchmark.obs_scale
                x = native.form_actor_input(2, d.cpu().float(), y.cpu().float()).to(prefix)
                actual, _ = net.step((prefix, hidden), [], 2, eps, actor.sigma)
                torch.testing.assert_close(actual, actor.action(x, eps), atol=1e-6, rtol=1e-5)
                with patch("tools.moe_sboed.v6.information_experts.grouped_credit",
                           side_effect=AssertionError("Unexpected second router update")):
                    row = update(net,cfg,opts,1,"spce",device,4)
                self.assertTrue(torch.isfinite(torch.tensor(row["spce_or_ba"])))
                for block in (net.router, *net.experts, net.decision):
                    self.assertTrue(all(opts["design"].state[p]["step"] == 1 for p in block.parameters()))
                    norm = torch.stack([p.grad.norm() for p in block.parameters()]).norm()
                    self.assertTrue(torch.isfinite(norm) and norm > 0)

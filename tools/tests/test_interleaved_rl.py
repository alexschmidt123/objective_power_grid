import os
import unittest

import torch

from tools.moe_sboed.v6.information_experts import configuration, frozen_module_hashes, new
from tools.moe_sboed.v6.routing_schedule import completed_router_updates, expert_freeze_step, profile_steps, router_step
from tools.moe_sboed.v6.separate_rl import CONFIG, SeparateRLActor, update_rl

INTERLEAVED = CONFIG.with_name("native_interleaved_rl_spce.yaml")


class InterleavedRLTest(unittest.TestCase):
    def test_production_schedule_and_profile(self):
        cfg, _ = configuration(INTERLEAVED)
        old, _ = configuration(CONFIG)
        self.assertEqual({k:v for k,v in cfg.items() if k != "expert_router_cycle"}, old)
        steps = range(1, 20001)
        self.assertEqual(sum(router_step(cfg, u) for u in steps), 6000)
        self.assertEqual(completed_router_updates(cfg, 18000), 4000)
        self.assertEqual(max(u for u in steps if not router_step(cfg, u)), expert_freeze_step(cfg))
        for phase, samples in profile_steps(cfg).items():
            self.assertEqual(len(samples), 3)
            self.assertTrue(all(router_step(cfg, u) == (phase == "joint") for u in samples))

    def test_frozen_blocks_learned_exposure_and_uniform_control(self):
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        cfg, base = configuration(INTERLEAVED)
        cfg.update(uniform_updates=2, joint_updates=3, expert_router_cycle=[1,1],
                   batch_size=8, contrasts=16, auxiliary_prefix_batch=8, credit_group=2)
        def router_state(net):
            return [p.detach().clone() for p in net.router.parameters()]
        for horizon in (15,30):
            with self.subTest(horizon=horizon):
                net, opts = new(cfg, base, horizon, False, device, SeparateRLActor)
                for u in range(1, 6):
                    before = frozen_module_hashes(net)
                    router = router_state(net)
                    row = update_rl(net,cfg,opts,u,"spce",device,4)
                    same_gate = all(torch.equal(p,q) for p,q in zip(router,net.router.parameters()))
                    if router_step(cfg,u):
                        self.assertEqual(frozen_module_hashes(net),before)
                        self.assertFalse(same_gate)
                        self.assertEqual(set(row["raw_gradient_norm"]), {"router"})
                    else:
                        self.assertTrue(same_gate)
                        self.assertNotEqual(frozen_module_hashes(net)["experts"],before["experts"])
                        self.assertEqual(set(row["raw_gradient_norm"]), {"design","posterior"})
                        self.assertGreater(row["sampled_gate_mean_abs_deviation"],0)
                        # The first expert step sees exploration. The next also sees a learned preference.
                        if u == 1:
                            self.assertEqual(row["noise_free_gate_mean_abs_deviation"],0)
                        else:
                            self.assertGreater(row["noise_free_gate_mean_abs_deviation"],0)
                uniform, uopts = new(cfg,base,horizon,True,device,SeparateRLActor)
                row = update_rl(uniform,cfg,uopts,2,"spce",device,4)
                self.assertEqual(row["phase"],"uniform")
                self.assertNotIn("router",row["raw_gradient_norm"])
                self.assertEqual(uniform.probe_decodes,0)

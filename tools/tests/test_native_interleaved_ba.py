import os
import unittest

import torch

from tools.moe_sboed.v6.native_collaborative import CONFIG, build, digest, settings, train

RECIPE = CONFIG.with_name("native_ba_interleaved_7_2.yaml")


class InterleavedBATest(unittest.TestCase):
    def test_reference_and_alternating_updates(self):
        torch.set_num_threads(1)
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        with torch.device(device):
            cfg, _, _ = settings(RECIPE)
            original, _, _ = settings(CONFIG)
            self.assertEqual({k: v for k, v in cfg.items() if k not in ("expert_router_cycle", "architecture")},
                             original)
            self.assertEqual((cfg["updates"], cfg["initial_replay"], cfg["new_trajectories"]),
                             (10001, 20000, 1000))
            cfg.update(updates=10, initial_replay=12, new_trajectories=6, replay_batch=8,
                       replay_capacity=32, critic_updates=1, posterior_updates=1,
                       credit_group=2, auxiliary_prefix_batch=8)
            for horizon in (15,30):
                with self.subTest(horizon=horizon):
                    a, logger = build(cfg, horizon, False)
                    parent, _ = build(original, horizon, False)
                    self.assertEqual(digest(a.actor_net), digest(parent.actor_net))
                    self.assertEqual(digest(a.critic_net), digest(parent.critic_net))
                    self.assertEqual(a.actor_net.router.weight.shape, (4,128))
                    if horizon == 30 and device == "cuda":
                        self.assertEqual(digest(a.actor_net),
                                         "8dad43b359ca2c5559d35a86ce9a13bad5c8b340afd179b419011263aa660507")
                    del parent
                    def snapshot():
                        actor = a.actor_net
                        return (tuple(digest(m) for m in (actor.encoder, actor.experts, actor.decision,
                                                          actor.task_heads)), digest(actor.router))
                    history = [snapshot()]
                    def record():
                        history.append(snapshot())
                    logger.journal_callback = record
                    train(a, logger, cfg)
                    self.assertEqual((a.expert_steps, a.route_steps), (8,2))
                    self.assertEqual(len(history), 11)
                    for i, ((old_experts,old_router),(experts,router)) in enumerate(zip(history,history[1:])):
                        gate_step = i in (7,8)
                        self.assertEqual(experts == old_experts, gate_step)
                        self.assertEqual(router != old_router, gate_step)
                    self.assertEqual(a.tasks.query_count, 8*8*(horizon-1)*16)
                    self.assertGreater(a.replay_likelihoods,0)
                    x = torch.randn(6,a.actor_net.encoder[0].in_features)
                    eps = torch.zeros(6,3)
                    learned = a.actor_net.action(x,eps)
                    a.actor_net.uniform = True
                    self.assertGreater((learned-a.actor_net.action(x,eps)).abs().max().item(),0)

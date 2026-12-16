"""Exercise the actual decision, auxiliary and RL update paths with tiny fresh batches."""
import os
import unittest
from pathlib import Path

import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class SharedFeatureCoordination(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')

    def test_native_decision_and_router_symmetry(self):
        cfg, _, _ = settings()
        cfg.update(task_initialized_routing=True, shared_feature_coordination=True)
        with torch.device(self.device):
            algorithm, _ = build(cfg, 15, False)
            actor = algorithm.actor_net
            x = torch.randn(8, actor.encoder[0].in_features)
            encoded = actor.encoder(x)
            f = actor.fusion_features(encoded)
            self.assertEqual(f.shape, (8, 4, 128))
            for expert, task in zip(actor.experts, actor.task_heads):
                self.assertFalse(expert[-1].elementwise_affine)
                self.assertEqual(expert[-1].eps, 1e-5)
                self.assertEqual(task.in_features, 128)
            self.assertEqual(actor.decision[0].out_features, 32)
            self.assertEqual(actor.decision[2].out_features, 2)
            state = actor.routing_state(x, encoded, f)
            torch.testing.assert_close(actor.mean(state), torch.zeros(8, 3))
            # Exercise nonzero preferences. The zero initial readout alone would
            # pass the permutation test even with an index-dependent router.
            with torch.no_grad():
                actor.router.query[-1].weight.normal_(std=.12)
            gates = (actor.mean(state) @ actor.basis.T).softmax(-1)
            self.assertTrue((gates > 0).all())
            self.assertGreater(gates.std(dim=-1).mean().item(), 1e-4)
            actual = actor.action(x, torch.zeros(8, 3))
            mixed = (gates[..., None] * f).sum(-2)
            torch.testing.assert_close(actual, -4 + 8 * actor.decision(mixed).sigmoid())
            perm = [2, 0, 3, 1]
            reordered = actor.routing_state(x, encoded, f[:, perm])
            reordered_gates = (actor.mean(reordered) @ actor.basis.T).softmax(-1)
            torch.testing.assert_close(reordered_gates, gates[:, perm])
            torch.testing.assert_close((reordered_gates[..., None] * f[:, perm]).sum(-2), mixed)
            identical = f[:, :1].expand_as(f)
            equivalent = actor.routing_state(x, encoded, identical)
            torch.testing.assert_close(actor.mean(equivalent), torch.zeros(8, 3), atol=1e-6, rtol=0.)

    def test_native_ba_train_and_control(self):
        cfg, _, _ = settings()
        cfg.update(task_initialized_routing=True, shared_feature_coordination=True, updates=2,
                   initial_replay=12, replay_batch=8, new_trajectories=8, replay_capacity=32,
                   critic_updates=1, posterior_updates=1, auxiliary_prefix_batch=8, discount=1.,
                   auxiliary_discount=.9)
        with torch.device(self.device):
            for horizon in (15, 30):
                starts = []
                for uniform in (False, True):
                    a, logger = build(dict(cfg, stage_peer_credit=not uniform,
                                           critic_route_control=not uniform), horizon, uniform)
                    starts.append(digest(a.actor_net))
                    router_before = digest(a.actor_net.router)
                    x = torch.randn(4, a.actor_net.encoder[0].in_features)
                    if uniform:
                        features = a.actor_net.fusion_features(a.actor_net.encoder(x))
                        torch.testing.assert_close(a.actor_net.weighted_slots(x), (.25 * features).flatten(-2))
                    train(a, logger, cfg)
                    self.assertTrue(all(p.isfinite().all() for p in a.actor_net.parameters()))
                    self.assertEqual(a.route_steps, 0 if uniform else 2)
                    self.assertEqual(a.route_critic_rows, 0 if uniform else 32)
                    self.assertEqual(digest(a.actor_net.router) == router_before, uniform)
                self.assertEqual(*starts)

    def test_direct_spce_train_and_control(self):
        path = Path('configs/moe_sboed/v6/collaborative_shared_features.yaml')
        cfg, base = configuration(path)
        cfg.update(batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=8)
        for horizon in (15, 30):
            starts = []
            for uniform in (False, True):
                net, opts = new(cfg, base, horizon, uniform, self.device, CollaborativeSoft)
                starts.append(digest(net))
                init = net.initial(4)
                eps = torch.zeros(4, 3).to(init[0])
                action, rec = net.step(init, [], 0, eps, .15)
                f = rec['features']
                self.assertEqual(f.shape, (4, 4, 128))
                torch.testing.assert_close(rec['g'], torch.full_like(rec['g'], .25))
                torch.testing.assert_close(action, net.model.feasible(net.head(f.mean(1)), []))
                before = digest(net.router)
                row = update(net, cfg, opts, 1, 'spce', self.device, 4)
                self.assertEqual(row['auxiliary']['prefixes'], 8)
                self.assertEqual(digest(net.router) == before, uniform)
                self.assertTrue(all(p.isfinite().all() for p in net.parameters()))
            self.assertEqual(*starts)

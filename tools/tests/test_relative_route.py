import os
import unittest

import torch

from src.research.moe_sboed.v6.native_collaborative import route_critic_pair
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class RelativeRouteTest(unittest.TestCase):
    def test_geometry_and_training_paths(self):
        torch.set_num_threads(1)
        with torch.device(os.environ.get('V6_TEST_DEVICE', 'cpu')):
            cfg, _, _ = settings()
            cfg.update(task_initialized_routing=True, relative_route=True, updates=2,
                       initial_replay=20, replay_batch=12, new_trajectories=13, replay_capacity=40,
                       critic_updates=1, posterior_updates=1, auxiliary_prefix_batch=8)
            learned, logger = build(dict(cfg, stage_peer_credit=True, critic_route_control=True), 5, False)
            uniform, uniform_logger = build(cfg, 5, True)
            old_uniform, _ = build(dict(cfg, relative_route=False), 5, True)
            actor = learned.actor_net
            for name in ('encoder', 'experts', 'decision'):
                self.assertEqual(digest(getattr(actor, name)), digest(getattr(uniform.actor_net, name)))
            x = torch.randn(6, 17)
            eps = torch.randn(6, 3)
            torch.testing.assert_close(uniform.actor_net.action(x, eps), old_uniform.actor_net.action(x, eps),
                                       atol=0, rtol=0)
            enc = actor.encoder(x)
            feat = torch.stack([net(enc) for net in actor.experts], -2)
            state, anchor = actor._state_and_reference(x, enc, feat)
            gate = ((actor.mean(state) + actor.sigma * eps) @ actor.basis.T).softmax(-1)
            def decode(g):
                slots = (g[..., None] * feat).flatten(-2)
                z = actor.decision(slots)
                return -4 + 8*(anchor + 4*(z-anchor)).sigmoid()
            torch.testing.assert_close(actor.action(x, eps), decode(gate))
            for j in range(4):
                g = torch.full_like(gate, .2)
                g[:, j] = .4
                shift = (decode(g) - uniform.actor_net.action(x, None)) / 4
                torch.testing.assert_close(state[:, -8:].unflatten(-1, (4, 2))[:, j], shift)
            # Verify the critic corrects the same executed actions, including the derivative.
            center = actor.mean(state)
            noise = torch.zeros_like(x[:, :2])
            values, slope = route_critic_pair(actor, learned.critic_net, x, feat, center, eps, noise, anchor)
            def values_at(offset):
                return torch.cat([learned.critic_net(torch.cat((x, actor.action(x, s*eps + offset/actor.sigma)), -1))
                                  for s in (1, -1)], -1)
            torch.testing.assert_close(values, values_at(0))
            for j in range(3):
                delta = torch.zeros_like(eps)
                delta[:, j] = .001
                fd = (values_at(delta)-values_at(-delta)).mean(-1)/.002
                torch.testing.assert_close(slope[:, j], fd, atol=4e-5, rtol=.03)
            before = digest(actor.router)
            train(learned, logger, learned.cfg)
            train(uniform, uniform_logger, uniform.cfg)
            self.assertNotEqual(before, digest(actor.router))
            self.assertEqual((learned.route_steps, uniform.route_steps), (2, 0))
            self.assertEqual(learned.actor_net.reference_decodes, 0)

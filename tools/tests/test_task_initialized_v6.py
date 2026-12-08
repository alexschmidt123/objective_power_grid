import os
import unittest
from pathlib import Path

import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class TaskInitializedTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')

    def test_direct_pair(self):
        cfg, base = configuration(Path('configs/moe_sboed/v6/collaborative_task_init_effect_router.yaml'))
        cfg.update(batch_size=8, contrasts=8, auxiliary_prefix_batch=8, credit_group=2)
        for h in (15, 30):
            initials = []
            for uniform in (False, True):
                net, opts = new(cfg, base, h, uniform, self.device, CollaborativeSoft)
                initials.append(digest(net))
                receipt = net.initialization_receipt['task_calibration']
                self.assertEqual(receipt['likelihood_evaluations'], 288*16)
                self.assertTrue(all(n > 0 for n in receipt['aligned_directions']))
                _, rec = net.step(net.initial(4), [], 0, torch.zeros(4, 3, device=self.device), .15)
                torch.testing.assert_close(rec['g'], torch.full_like(rec['g'], .25))
                if not uniform:
                    expected = []
                    f = rec['features']
                    center = net.model.feasible(net.head((f*.25).flatten(1)), [])
                    for k in range(4):
                        g = f.new_full((4,), .2)
                        g[k] = .4
                        shifted = net.model.feasible(net.head((f*g[:, None]).flatten(1)), [])
                        expected.append((shifted-center)/4)
                    torch.testing.assert_close(rec['inputs'][:, -8:], torch.cat(expected, -1))
                row = update(net, cfg, opts, 1, 'spce', self.device, 4)
                self.assertEqual('router' in row['raw_gradient_norm'], not uniform)
                if not uniform:
                    self.assertGreater(row['raw_gradient_norm']['router'], 0)
                self.assertTrue(all(torch.isfinite(p).all() for p in net.parameters()))
            self.assertEqual(*initials)

    def test_native_pair(self):
        cfg, _, _ = settings()
        cfg.update(task_initialized_routing=True, updates=2, new_trajectories=8, initial_replay=12,
                   replay_capacity=32, replay_batch=8, auxiliary_prefix_batch=8, credit_group=2,
                   critic_updates=1, posterior_updates=1)
        with torch.device(self.device):
            for h in (15, 30):
                initials = []
                for uniform in (False, True):
                    a, logger = build(cfg, h, uniform)
                    actor = a.actor_net
                    initials.append(digest(actor))
                    self.assertTrue(all(n > 0 for n in actor.calibration['aligned_directions']))
                    x = torch.randn(4, h+3*(h-1))
                    enc = actor.encoder(x)
                    f = torch.stack([e(enc) for e in actor.experts], dim=1)
                    torch.testing.assert_close(actor.action(x, torch.zeros(4, 3)),
                                               -4+8*actor.decision((.25*f).flatten(1)).sigmoid())
                    train(a, logger, cfg)
                    self.assertEqual(a.route_steps, 0 if uniform else 2)
                    if not uniform:
                        self.assertGreater(a.router_norm, 0)
                        self.assertGreater(actor.probe_decodes, 0)
                    self.assertTrue(all(torch.isfinite(p).all() for p in actor.parameters()))
                self.assertEqual(*initials)

"""Verify the action-facing private loss and both independently initialized training paths."""
import os
import unittest
from pathlib import Path

import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new, update


class ActionDiscrimination(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        self.cfg, self.base = configuration(Path('configs/moe_sboed/v6/collaborative_action_discrimination.yaml'))
        self.cfg.update(batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=8)

    def model(self, horizon, uniform=False):
        return new(self.cfg, self.base, horizon, uniform, self.device, CollaborativeSoft)

    def test_prefix_only_overlap_gradient_and_cost(self):
        net, _ = self.model(15)
        ref = net.head[0].weight
        truth = torch.randn(4, 4).to(ref)
        with torch.no_grad():
            path = trajectory(net, truth, torch.randn(4, 15, 1).to(ref),
                              torch.randn(4, 15, 3).to(ref), .15)
        rows = torch.arange(4, device=ref.device)
        stages = rows * 4
        enc = torch.stack([rec['encoded'] for rec in path['records']], 1)[rows, stages]
        features = [expert(enc) for expert in net.experts]
        cost = net.discrimination_overlap(features, path, rows, stages)
        gradients = torch.autograd.grad(cost, features, allow_unused=True)
        self.assertTrue(all(gradients[j] is None for j in (0, 2, 3)))
        self.assertGreater(gradients[1].norm().item(), 0)
        self.assertTrue(gradients[1].isfinite().all())
        self.assertEqual(net.calls['discrimination_predictive_means'], 8 + 3*64)
        self.assertEqual(net.calls['discrimination_affinity_pairs'], 8**2 + 3*64**2)
        with torch.no_grad():
            # Independent reference uses the exact factual prefix for each row.
            scores = []
            for i, t in enumerate(stages.tolist()):
                f = path['records'][t]['features'][i]
                x = net.model.feasible(net.head((f.sum(0) + f[1])/5), [])
                hidden = net.initial(1)[1] if t == 0 else path['belief_states'][i:i+1, t-1]
                nodes, w = net.belief.quadrature(hidden, t)
                means = net.model.mean(nodes, x).flatten()
                delta = torch.cdist(means[:, None], means[:, None])
                scores.append((w.T @ w * (-delta.square()/(8*net.model.sigma**2)).exp()).sum())
            torch.testing.assert_close(cost, torch.stack(scores).mean())
            altered = dict(path, belief_states=path['belief_states'].clone())
            for i, t in enumerate(stages.tolist()):
                altered['belief_states'][i, t:] = 1e4
            torch.testing.assert_close(cost, net.discrimination_overlap(features, altered, rows, stages))

    def test_matched_updates(self):
        for horizon in (15, 30):
            learned, opts = self.model(horizon)
            control, control_opts = self.model(horizon, uniform=True)
            for x, y in zip(learned.parameters(), control.parameters()):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
            for net, optimizers in ((learned, opts), (control, control_opts)):
                router_before = [v.detach().clone() for v in net.router.parameters()]
                row = update(net, self.cfg, optimizers, 1, 'spce', self.device, 4)
                self.assertTrue(0 < row['auxiliary']['losses'][1] <= 1)
                self.assertEqual(net.calls['discrimination_probe_decodes'], 8)
                self.assertEqual(all(torch.equal(old, p) for old, p in zip(router_before, net.router.parameters())), net.uniform)
                self.assertTrue(all(p.isfinite().all() for p in net.parameters()))

    def test_replay_reuse_preserves_complete_update(self):
        for horizon in (15, 30):
            original, opts = self.model(horizon)
            reused, reused_opts = self.model(horizon)
            reference = update(original, dict(self.cfg, reuse_factual_likelihoods=False),
                               opts, 1, 'spce', self.device, 4)
            actual = update(reused, self.cfg, reused_opts, 1, 'spce', self.device, 4)
            self.assertEqual(reference['spce_or_ba'], actual['spce_or_ba'])
            self.assertEqual(reference['raw_gradient_norm'], actual['raw_gradient_norm'])
            for p, q in zip(original.parameters(), reused.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            expected = horizon * self.cfg['batch_size'] * (self.cfg['contrasts'] + 1)
            self.assertEqual(original.calls['router_replay_likelihoods'] -
                             reused.calls['router_replay_likelihoods'], expected)

    def test_private_gradient_improves_late_probe_on_same_histories(self):
        net, _ = self.model(30)
        ref = net.head[0].weight
        gen = torch.Generator(device=ref.device).manual_seed(41023)
        def normal(*shape):
            return torch.randn(*shape, generator=gen, device=ref.device, dtype=ref.dtype)
        with torch.no_grad():
            path = trajectory(net, normal(10, 4), normal(10, 30, 1), normal(10, 30, 3), .15)
        rows = torch.arange(10, device=ref.device)
        stages = rows + 20

        def loss():
            return net.auxiliary_losses(path, rows, stages, self.cfg['auxiliary_discount'])[1]

        initial = loss()
        params = list(net.experts[1].parameters())
        grads = torch.autograd.grad(initial, params)
        norm = torch.stack([g.norm() for g in grads]).norm()
        self.assertGreater(norm.item(), 0.)
        with torch.no_grad():
            # Verify a local descent direction on a fresh test model only.
            for p, grad in zip(params, grads):
                p.add_(-1e-5 * grad / norm)
            actual_decrease = initial - loss()
            torch.testing.assert_close(actual_decrease, 1e-5 * norm, rtol=.02, atol=1e-12)

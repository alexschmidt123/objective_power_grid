"""Quadratic route scoring on physical design displacements and in the RL update."""
import os
import unittest
from pathlib import Path

import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class QuadraticRouting(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        self.cfg, self.base = configuration(Path('configs/moe_sboed/v6/collaborative_quadratic_routing.yaml'))
        self.cfg.update(batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=8)

    def model(self, horizon, uniform=False, quadratic=True):
        return new(dict(self.cfg, quadratic_routing=quadratic), self.base, horizon,
                   uniform, self.device, CollaborativeSoft)

    def test_physical_quadratic_and_expert_permutation(self):
        net, _ = self.model(15)
        router = net.router
        shifts = net.basis.new_tensor([[1., 1.], [-1., -1.], [1., -1.], [0., 1.]])
        inputs = shifts.new_zeros(2, router.state_width + 4*128 + 8)
        inputs[1, 0] = 1.
        inputs[:, -8:] = shifts.flatten()/4
        # Drive B through observed context only; verify the symmetric cross term.
        with torch.no_grad():
            router.query[0].weight.zero_()
            router.query[0].bias.zero_()
            router.query[0].weight[0, 0] = 1.
            router.query[-1].weight[130:, 0] = shifts.new_tensor([2., .5, -1.])
            score = shifts.new_tensor([2., 2., 0., -1.]) * torch.nn.functional.silu(inputs[:, :1])
            expected = (10 * (score / 10).tanh()) @ net.basis
            torch.testing.assert_close(router(inputs), expected)
            perm = [2, 0, 3, 1]
            inputs[:, -8:] = shifts[perm].flatten()/4
            expected_gates = (expected @ net.basis.T).softmax(-1)
            torch.testing.assert_close((router(inputs) @ net.basis.T).softmax(-1), expected_gates[:, perm])

    def test_initial_trajectory_and_real_router_update(self):
        from src.research.moe_sboed.v6.information_training import trajectory
        for horizon in (15, 30):
            linear, _ = self.model(horizon, quadratic=False)
            net, opts = self.model(horizon)
            control, control_opts = self.model(horizon, uniform=True)
            for (name, p), (other_name, q) in zip(net.named_parameters(), control.named_parameters()):
                self.assertEqual(name, other_name)
                torch.testing.assert_close(p, q, rtol=0, atol=0)
            theta = torch.randn(8, 4).to(net.basis)
            noise = torch.randn(8, horizon, 1).to(net.basis)
            eps = torch.randn(8, horizon, 3).to(net.basis)
            with torch.no_grad():
                ref = trajectory(linear, theta, noise, eps, .15)
                actual = trajectory(net, theta, noise, eps, .15)
                fixed = trajectory(control, theta, noise, eps, .15)
                for x, y, row in zip(ref['actions'], actual['actions'], fixed['records']):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
                    torch.testing.assert_close(row['g'], torch.full_like(row['g'], .25), rtol=0, atol=0)
            self.assertEqual(net.calls['router_probe_head_decodes'], linear.calls['router_probe_head_decodes'])
            update(net, self.cfg, opts, 1, 'spce', self.device, 4)
            update(control, self.cfg, control_opts, 1, 'spce', self.device, 4)
            coeff = net.router.query[-1].weight[130:]
            self.assertTrue(coeff.isfinite().all())
            self.assertGreater(coeff.abs().sum().item(), 0)
            self.assertEqual(control.router.query[-1].weight[130:].count_nonzero().item(), 0)

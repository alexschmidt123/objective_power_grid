import unittest

import torch

from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new, update
from tools.moe_sboed.v6.routing_specialization import CONFIG, RoutingSpecialization


class RoutingSymmetryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg, self.base = configuration(CONFIG)
        self.cfg.update(batch_size=8, credit_group=2, contrasts=12)

    def build(self, uniform=False):
        return new(self.cfg, self.base, 3, uniform, 'cpu', RoutingSpecialization)

    def assert_identical_slots(self, net):
        for params in zip(*(expert.parameters() for expert in net.experts)):
            self.assertEqual(len({p.data_ptr() for p in params}), 4)
            self.assertTrue(all(torch.equal(params[0], p) for p in params[1:]))

    def test_common_inputs_identical_features_and_zero_initial_credit(self):
        net, _ = self.build()
        uniform, _ = self.build(True)
        self.assert_identical_slots(net)
        for k, p in net.state_dict().items():
            self.assertTrue(torch.equal(p, uniform.state_dict()[k]), k)
        src = []
        hooks = [e.register_forward_pre_hook(lambda mod, args: src.append(args[0])) for e in net.experts]
        th = torch.randn(8, 4, dtype=torch.double)
        noise = torch.randn(8, 3, 1, dtype=torch.double)
        eps = torch.randn(8, 3, 3, dtype=torch.double)
        path = trajectory(net, th, noise, eps, .4)
        for hook in hooks:
            hook.remove()
        for t, record in enumerate(path['records']):
            self.assertTrue(all(x is src[4*t] for x in src[4*t:4*t+4]))
            f = record['features']
            self.assertEqual(f.shape, (8, 4, 128))
            self.assertTrue(torch.equal(f, f[:, :1].expand_as(f)))
            self.assertTrue((record['g'] > 0).all())
            self.assertGreater(record['g'].std(1).max().item(), 0.)
        other = trajectory(net, th, noise, -eps, .4)
        fixed = trajectory(uniform, th, noise)
        for x, y, z in zip(path['actions'], other['actions'], fixed['actions']):
            self.assertTrue(torch.equal(x, y))
            self.assertTrue(torch.equal(x, z))
        neg = torch.randn(8, 12, 4, dtype=torch.double)
        for mode, contrasts in [('spce', neg), ('variational_ba', None)]:
            credit = grouped_credit(net, path, eps, .4, [0, 1, 2, 0, 1, 2, 0, 1], mode, contrasts)
            torch.testing.assert_close(credit, torch.zeros_like(credit), rtol=0., atol=1e-11)

    def test_only_routing_breaks_symmetry_at_phase_transition(self):
        for mode in ('spce', 'variational_ba'):
            with self.subTest(estimator=mode):
                net, opts = self.build()
                fixed, fixed_opts = self.build(True)
                self.assertNotIn('router', fixed_opts)
                # Actual optimizer and phase switch with small CPU batches.
                cfg = dict(self.cfg, uniform_updates=2, joint_updates=2)
                for u in range(1, 3):
                    update(net, cfg, opts, u, mode, 'cpu', 4)
                    update(fixed, cfg, fixed_opts, u, mode, 'cpu', 4)
                    self.assert_identical_slots(net)
                    for k, p in net.state_dict().items():
                        self.assertTrue(torch.equal(p, fixed.state_dict()[k]), k)
                row = update(net, cfg, opts, 3, mode, 'cpu', 4)
                self.assertLess(row['raw_gradient_norm']['router'], 1e-9)
                self.assertTrue(all(not torch.equal(net.experts[i][0].weight, net.experts[j][0].weight)
                                    for i in range(4) for j in range(i)))
                row = update(net, cfg, opts, 4, mode, 'cpu', 4)
                self.assertGreater(row['raw_gradient_norm']['router'], 1e-9)
                for u in (3, 4):
                    update(fixed, cfg, fixed_opts, u, mode, 'cpu', 4)
                self.assert_identical_slots(fixed)
                _, record = fixed.step(fixed.initial(2), [], 0)
                self.assertTrue((record['g'] == .25).all())

    def test_fusion_is_a_weighted_sum_with_gate_weighted_expert_derivatives(self):
        net, _ = self.build()
        f = torch.randn(3, 4, 128, dtype=torch.double, requires_grad=True)
        g = torch.randn(3, 4, dtype=torch.double).softmax(1)
        mixture = net.fuse(f, g)
        torch.testing.assert_close(mixture, (g[..., None] * f).sum(1))
        df, = torch.autograd.grad(mixture.sum(), f)
        torch.testing.assert_close(df, g[..., None].expand_as(df))

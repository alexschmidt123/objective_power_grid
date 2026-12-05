import unittest
from unittest.mock import patch

import torch

from src.research.moe_sboed.v6.information_training import prefix_scores, trajectory
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, spce_design_scores, update


class PrefixDesignTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        cfg, self.base = configuration(CONFIG.with_name('collaborative_soft_t30_prefix15_8k.yaml'))
        original, _ = configuration(CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'))
        self.assertEqual(cfg, dict(original, design_prefix_stage=15, design_prefix_weight=0.1))
        self.cfg = dict(cfg, batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=12)

    def build(self, uniform=False):
        return new(self.cfg, self.base, 30, uniform, 'cpu', CollaborativeSoft)

    def test_one_pass_matches_prefix_and_terminal_values_and_gradients(self):
        net, _ = self.build()
        theta = torch.randn(4, 4, dtype=torch.double)
        path = trajectory(net, theta, torch.randn(4, 30, 1, dtype=torch.double),
                          torch.randn(4, 30, 3, dtype=torch.double), .3)
        negatives = torch.randn(4, 8, 4, dtype=torch.double)
        with patch.object(net.model, 'mean', wraps=net.model.mean) as means:
            terminal, prefix = spce_design_scores(net, path, negatives, 15)
            self.assertEqual(means.call_count, 30)
        reference = prefix_scores(net, path, 'spce', negatives)
        params = tuple(net.head.parameters())
        for score, stage in ((prefix, 15), (terminal, 30)):
            expected = reference[:, stage - 1]
            torch.testing.assert_close(score, expected)
            actual_grad = torch.autograd.grad(score.sum(), params, retain_graph=True)
            expected_grad = torch.autograd.grad(expected.sum(), params, retain_graph=True)
            for actual, ref in zip(actual_grad, expected_grad):
                torch.testing.assert_close(actual, ref)
        self.assertIsNone(torch.autograd.grad(prefix.sum(), path['actions'][15],
                                              allow_unused=True)[0])

    def test_only_design_gradient_changes_on_first_update(self):
        for uniform in (False, True):
            with self.subTest(uniform=uniform):
                net, opts = self.build(uniform)
                ref, ropts = self.build(uniform)
                old = {k: v for k, v in self.cfg.items() if not k.startswith('design_prefix_')}
                row = update(net, self.cfg, opts, 1, 'spce', 'cpu', 4)
                base_row = update(ref, old, ropts, 1, 'spce', 'cpu', 4)
                self.assertAlmostEqual(row['design_objective'], .9 * row['spce_or_ba'] + .1 * row['prefix_spce'])
                self.assertEqual(row['spce_or_ba'], base_row['spce_or_ba'])
                self.assertEqual(net.calls, ref.calls)
                for module, original in ((net.router, ref.router), (net.belief, ref.belief)):
                    for a, b in zip(module.parameters(), original.parameters()):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(net.head.parameters(), ref.head.parameters())))

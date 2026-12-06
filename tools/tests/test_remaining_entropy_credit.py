import itertools
import unittest

import torch

from src.research.moe_sboed.v6.channel_coordination import posterior_branch_credit
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class RemainingEntropyTests(unittest.TestCase):
    def test_exact_adaptive_two_step_expectation(self):
        prior = torch.tensor([.13, .31, .56], dtype=torch.double)
        p_first = prior.new_tensor([[.35, .45, .87], [.17, .68, .2]])
        # The second design depends on both the route and the first observation.
        p_followup = prior.new_tensor([[[.1, .85, .43], [.45, .6, .19]],
                                       [[.6, .21, .8], [.82, .37, .48]]])
        total = original = direct = mass = second_rb = second_raw = 0.
        for first, second in itertools.product((0, 1), repeat=2):
            follow = p_followup[:, first]
            likelihood = (p_first if first else 1-p_first) * (follow if second else 1-follow)
            joint = prior * likelihood / 2
            prob = joint.sum().item()
            mass += prob
            post = joint / joint.sum(-1, keepdim=True)
            signed = prior.new_tensor([[1.], [-1.]])
            direct += (joint * signed * (post/prior).log()).sum().item()
            args = prior.log()[None], likelihood.log()[None]
            raw = posterior_branch_credit(*args).item()
            credit = posterior_branch_credit(*args, remaining_entropy=True).item()
            self.assertAlmostEqual(credit, (joint*signed*post.log()).sum().item()/prob, places=13)
            total += prob * credit
            original += prob * raw
            second_rb += prob * credit**2
            second_raw += (joint * post.log().square()).sum().item()
        self.assertAlmostEqual(mass, 1., places=13)
        self.assertGreater(abs(direct), 1e-4)
        self.assertAlmostEqual(total, direct, places=13)
        self.assertAlmostEqual(original, total, places=13)
        self.assertLess(second_rb, second_raw)

    def test_fully_resolved_particle_identity(self):
        prefix = torch.tensor([[0., -3.]], dtype=torch.double)
        # Both routes identify the same particle with certainty on this observation.
        likelihoods = prefix.new_tensor([[[0., -torch.inf], [-2., -torch.inf]]])
        credit = posterior_branch_credit(prefix, likelihoods, remaining_entropy=True)
        torch.testing.assert_close(credit, torch.zeros_like(credit))

    def test_only_router_update_changes_with_identical_samples(self):
        torch.set_num_threads(1)
        cfg, base = configuration(CONFIG.with_name('collaborative_soft_t30_remaining_entropy_8k.yaml'))
        ref, _ = configuration(CONFIG.with_name('collaborative_soft_t30_prefix15_8k.yaml'))
        self.assertEqual(cfg, dict(ref, router_remaining_entropy=True))
        for fixed in (False, True):
            nets = []
            logs = []
            for config in (cfg, ref):
                small = dict(config, batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=12)
                net, opts = new(small, base, 30, fixed, 'cpu', CollaborativeSoft)
                logs.append(update(net, small, opts, 1, 'spce', 'cpu', 4))
                nets.append(net)
            self.assertEqual(nets[0].calls, nets[1].calls)
            for key in ('spce_or_ba', 'prefix_spce', 'design_objective', 'posterior_nll'):
                self.assertEqual(logs[0][key], logs[1][key])
            changed = []
            for name, val in nets[0].state_dict().items():
                if not torch.equal(val, nets[1].state_dict()[name]):
                    changed.append(name)
            self.assertEqual(bool(changed), not fixed)
            self.assertTrue(all(name.startswith('router.') for name in changed))

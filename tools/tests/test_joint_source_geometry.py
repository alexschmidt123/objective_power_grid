import os
import unittest
from pathlib import Path

import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft, joint_source_geometry
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new, update


class JointGeometryTests(unittest.TestCase):
    def test_exchangeability_and_joint_orientation(self):
        diagonal = torch.tensor([[[1., 1., -1., -1.], [-1., -1., 1., 1.]]])
        other = diagonal * diagonal.new_tensor([1., -1., 1., -1.])
        w = diagonal.new_full((1, 2, 1), .5)
        z = joint_source_geometry(diagonal, w)
        torch.testing.assert_close(z, joint_source_geometry(diagonal.roll(2, -1), w))
        torch.testing.assert_close(diagonal.mean(1), other.mean(1))
        torch.testing.assert_close(diagonal.std(1), other.std(1))
        self.assertGreater(z[0, 6].item(), 0)
        self.assertLess(joint_source_geometry(other, w)[0, 6].item(), 0)

    def test_initial_actions_and_offline_update(self):
        torch.set_num_threads(1)
        device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        cfg, base = configuration(Path('configs/moe_sboed/v6/collaborative_joint_geometry_t30.yaml'))
        cfg.update(batch_size=8, contrasts=8, auxiliary_prefix_batch=8, credit_group=2)
        for uniform in (False, True):
            policy, opts = new(cfg, base, 30, uniform, device, CollaborativeSoft)
            parent, _ = new(dict(cfg, joint_source_geometry=False), base, 30, uniform, device, CollaborativeSoft)
            for k, v in parent.state_dict().items():
                torch.testing.assert_close(policy.state_dict()[k], v, rtol=0, atol=0)
            sample = lambda *s: torch.randn(*s, device=device, dtype=torch.double)
            x, y, eps = sample(4, 4), sample(4, 30, 1), sample(4, 30, 3)
            with torch.no_grad():
                p = trajectory(policy, x, y, eps, .15)
                old = trajectory(parent, x, y, eps, .15)
                torch.testing.assert_close(torch.stack(p['actions']), torch.stack(old['actions']), rtol=0, atol=0)
            row = update(policy, cfg, opts, 1, 'spce', device, 4)
            self.assertGreater(policy.geometry_projection.weight.abs().sum().item(), 0)
            self.assertEqual('router' in row['raw_gradient_norm'], not uniform)
            self.assertTrue(all(torch.isfinite(v).all() for v in policy.parameters()))

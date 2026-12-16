"""Verify deterministic routing, the freeze boundary and terminal sPCE credit."""
import os
import unittest

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import (
    configuration, frozen_module_hashes, new, terminal_design_score, update,
)
from tools.moe_sboed.v6.joint_direct_spce import CONFIG, DirectJointActor


class FrozenExpertGateTest(unittest.TestCase):
    actor = DirectJointActor
    config = CONFIG.with_name("native_frozen_expert_gate_spce.yaml")

    def test_freeze_and_full_trajectory_gradient(self):
        torch.set_num_threads(1)
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        cfg, base = configuration(self.config)
        self.assertEqual((cfg['uniform_updates'], cfg['joint_updates'], cfg['batch_size'], cfg['contrasts']),
                         (14000, 6000, 2000, 8000))
        cfg.update(uniform_updates=2, joint_updates=2, batch_size=8, contrasts=16,
                   credit_group=4, auxiliary_prefix_batch=8)
        for h in (15, 30):
            with self.subTest(horizon=h):
                net, opt = new(cfg, base, h, False, device, self.actor)
                uniform, uopt = new(cfg, base, h, True, device, self.actor)
                for i in (1, 2):
                    update(net, cfg, opt, i, 'spce', device, 4)
                    update(uniform, cfg, uopt, i, 'spce', device, 4)
                frozen = frozen_module_hashes(net)
                self.assertEqual(frozen, frozen_module_hashes(uniform))
                self.assertTrue(all(p not in opt['design'].state for p in net.router.parameters()))
                gen = torch.Generator(device=device).manual_seed(314)
                rand = lambda *shape: torch.randn(shape, device=device, generator=gen, dtype=torch.float64)
                theta, obs, eps, neg = rand(8,4), rand(8,h,1), rand(8,h,3), rand(8,16,4)
                net.phase = 'joint'
                def roll(force=False, sign=1):
                    return trajectory(net, theta, obs, sign*eps, .7, force_uniform=force)
                start = roll()
                reference = roll(True)
                torch.testing.assert_close(start['tokens'],reference['tokens'],rtol=0,atol=0)
                for r in start['records']:
                    self.assertTrue(torch.all(r['g'] == .25))
                for i in (3,4):
                    row = update(net,cfg,opt,i,'spce',device,4)
                    self.assertEqual(row['phase'],'gate_only')
                    self.assertIsNone(row['posterior_nll'])
                    self.assertNotIn('auxiliary',row)
                self.assertEqual(frozen, frozen_module_hashes(net))
                self.assertTrue(all(p.requires_grad == name.startswith('router.')
                                    for name,p in net.named_parameters()))
                self.assertTrue(all(opt['design'].state[p]['step'] == 2 for p in net.router.parameters()))
                final = roll()
                torch.testing.assert_close(final['tokens'],roll(sign=-1)['tokens'],rtol=0,atol=0)
                torch.testing.assert_close(reference['tokens'],roll(True)['tokens'],rtol=0,atol=0)
                self.assertGreater((final['tokens']-reference['tokens']).abs().max().item(),0.)
                self.assertTrue(all(torch.all(r['g']>0) for r in final['records']))
                # Differentiate through the full adaptive suffix, with identical draws at both offsets.
                loss = lambda: terminal_design_score(net,roll(),'spce',neg).mean()
                param = net.router.read[-1].bias
                grad, = torch.autograd.grad(loss(),param)
                direction = grad.detach()/grad.norm()
                eps_fd = 1e-6
                with torch.no_grad():
                    old = param.clone()
                    param.copy_(old + eps_fd*direction)
                    plus = loss()
                    param.copy_(old - eps_fd*direction)
                    minus = loss()
                    param.copy_(old)
                torch.testing.assert_close((plus-minus)/(2*eps_fd),grad.norm(),rtol=3e-4,atol=1e-7)
                # An independently trained uniform control keeps learning in phase two.
                update(uniform,cfg,uopt,3,'spce',device,4)
                self.assertNotEqual(frozen['experts'], frozen_module_hashes(uniform)['experts'])

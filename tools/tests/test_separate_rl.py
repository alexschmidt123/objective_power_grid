import os
import unittest

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, frozen_module_hashes, new
from tools.moe_sboed.v6.separate_rl import CONFIG, SeparateRLActor, expert_objective, update_rl


class SeparateRLTest(unittest.TestCase):
    def test_expert_gaussian_score(self):
        # Fixed-action Gaussian score times remaining return, explicitly centered by independent peers.
        means = torch.zeros(4, 2, dtype=torch.float64, requires_grad=True)
        noise = means.new_tensor([[1., -1.], [-1., .5], [.5, 1.], [-.5, -1.]])
        scores = means.new_tensor([[0., 2.], [.1, 1.], [1., 0.], [.5, 2.]])
        sd = .15
        samples = (means + sd*noise).detach()
        logp = -.5*((samples-means)/sd).square()
        path = {"records": [{"design_logp": logp[:,t]} for t in range(2)]}
        loss = expert_objective(path, scores, 2)
        grad, = torch.autograd.grad(loss, means)
        returns = scores[:, -1:] - torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :1]), 1)
        other = torch.tensor([1,0,3,2])
        torch.testing.assert_close(grad, -(returns - returns[other])*noise/(len(means)*sd))

    def test_stages_and_deployment(self):
        device = os.environ.get("V6_TEST_DEVICE", "cpu")
        cfg, base = configuration(CONFIG)
        self.assertEqual((cfg["uniform_updates"], cfg["joint_updates"], cfg["batch_size"], cfg["contrasts"]),
                         (14000,6000,2000,8000))
        cfg.update(uniform_updates=1, joint_updates=2, batch_size=8, credit_group=2,
                   contrasts=16, auxiliary_prefix_batch=8)
        for h in (15,30):
            with self.subTest(horizon=h):
                net, opts = new(cfg, base, h, False, device, SeparateRLActor)
                experts = {id(p) for p in net.design_parameters()}
                self.assertTrue(experts.isdisjoint(id(p) for p in net.router.parameters()))
                initial = frozen_module_hashes(net)
                router_start = [p.detach().clone() for p in net.router.parameters()]
                row = update_rl(net,cfg,opts,1,"spce",device,4)
                self.assertEqual(set(row["raw_gradient_norm"]), {"design","posterior"})
                frozen = frozen_module_hashes(net)
                for key in ("experts","decision","query_projections","belief"):
                    self.assertNotEqual(frozen[key],initial[key])
                self.assertTrue(all(torch.equal(p,start) for p,start in zip(net.router.parameters(),router_start)))
                row = update_rl(net,cfg,opts,2,"spce",device,4)
                self.assertEqual(set(row["raw_gradient_norm"]), {"router"})
                self.assertGreater(row["raw_gradient_norm"]["router"], 0.)
                self.assertEqual(frozen_module_hashes(net),frozen)
                self.assertTrue(any(not torch.equal(p,start) for p,start in zip(net.router.parameters(),router_start)))
                self.assertGreater(net.calls["router_replay_likelihoods"],0)
                generator = torch.Generator(device=device).manual_seed(71)
                def draw(*shape):
                    return torch.randn(shape, device=device, generator=generator, dtype=torch.float64)
                truth, obs, eps = draw(4,4), draw(4,h,1), draw(4,h,3)
                with torch.no_grad():
                    def run(sign=1, uniform=False):
                        return trajectory(net, truth, obs, sign*eps, cfg["deployment_sigma"], force_uniform=uniform)
                    learned, fixed = run(), run(uniform=True)
                    torch.testing.assert_close(learned["tokens"],run()["tokens"],rtol=0,atol=0)
                    self.assertFalse(torch.equal(learned["tokens"],run(-1)["tokens"]))
                    torch.testing.assert_close(fixed["tokens"],run(-1,True)["tokens"],rtol=0,atol=0)
                    self.assertTrue(all(torch.all(r["g"] == .25) for r in fixed["records"]))
                    self.assertTrue(all("design_logp" not in r for r in learned["records"]))

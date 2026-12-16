import os
import unittest

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, frozen_module_hashes, new, update
from tools.moe_sboed.v6.routing_schedule import completed_router_updates
from tools.moe_sboed.v6.shared_feature_cycle import CONFIG, CollaborativeSoft


class SharedFeatureCycleTest(unittest.TestCase):
    def test_policy_schedule_and_frozen_replay(self):
        torch.set_num_threads(1)
        cfg, base = configuration(CONFIG)
        parent, _ = configuration(CONFIG.with_name("collaborative_shared_features.yaml"))
        self.assertEqual((cfg["expert_router_cycle"], cfg["batch_size"], cfg["contrasts"]), ([7,2],2000,8000))
        self.assertEqual(completed_router_updates(cfg,20000),6000)
        device = os.environ.get("V6_TEST_DEVICE","cpu")
        cfg.update(batch_size=8, contrasts=8, credit_group=2, auxiliary_prefix_batch=8)
        for horizon in (15,30):
            with self.subTest(horizon=horizon):
                net, opts = new(cfg,base,horizon,False,device,CollaborativeSoft)
                original, _ = new(parent,base,horizon,False,device,CollaborativeSoft)
                self.assertEqual(frozen_module_hashes(net),frozen_module_hashes(original))
                for p,q in zip(net.router.parameters(),original.router.parameters()):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
                for step in (1,8,9,10,20000):
                    router_step = step in (8,9,20000)
                    frozen = frozen_module_hashes(net)
                    gate = [p.detach().clone() for p in net.router.parameters()]
                    row = update(net,cfg,opts,step,"spce",device,4)
                    self.assertEqual(row["phase"],"router" if router_step else "expert")
                    self.assertEqual(set(row["raw_gradient_norm"]), {"router"} if router_step else {"design","posterior"})
                    self.assertEqual(frozen == frozen_module_hashes(net), router_step)
                    self.assertEqual(any(not torch.equal(p,q) for p,q in zip(gate,net.router.parameters())),router_step)
                    if not router_step:
                        self.assertIn("auxiliary",row)
                        self.assertNotEqual(frozen["experts"],frozen_module_hashes(net)["experts"])
                with torch.no_grad():
                    draw = lambda *shape: torch.randn(shape,device=device,dtype=torch.float64)
                    truth, noise, eps = draw(4,4),draw(4,horizon,1),draw(4,horizon,3)
                    learned = trajectory(net,truth,noise,eps,cfg["deployment_sigma"])
                    fixed = trajectory(net,truth,noise,eps,cfg["deployment_sigma"],force_uniform=True)
                    self.assertTrue(all(torch.all(r["g"] == .25) for r in fixed["records"]))
                    self.assertFalse(torch.equal(learned["tokens"],fixed["tokens"]))

import unittest
import torch
from torch.nn import functional as F
from src.research.moe_sboed.v6.pure_history_sac import policy_types


class HeadPathTest(unittest.TestCase):
    def test_only_difference_is_direct_path(self):
        pairs = []
        for version in ('soft_history_sac_v1','pure_soft_history_sac_v1'):
            torch.manual_seed(101)
            policy, learner = policy_types(version)
            p = policy(30,False)
            ac = learner(p,'cpu')
            pairs.append([p.native,*ac._qfs,*ac._target_qfs])
        x = torch.randn(8,12,3)
        mask = torch.ones(8,12,1)
        action = torch.rand(8,2)
        for residual,pure in zip(*pairs):
            for k,v in residual.state_dict().items():
                self.assertTrue(torch.equal(v,pure.state_dict()[k]))
            ctx = []
            hook = residual.context.register_forward_hook(lambda m,i,o:ctx.append(o))
            yo,g,f,_ = residual.components(x,mask,action)
            hook.remove()
            yp,gp,fp,_ = pure.components(x,mask,action)
            torch.testing.assert_close(g,gp)
            torch.testing.assert_close(f,fp)
            torch.testing.assert_close(yp,pure.head((f*g[...,None]).sum(1)))
            torch.testing.assert_close(yo-yp,F.linear(ctx[0],residual.head.weight),atol=2e-6,rtol=1e-5)
            yp.sum().backward()
            self.assertTrue(all(e.features[0].weight.grad.abs().sum()>0 for e in pure.experts))

    def test_fixed_and_learned_gates(self):
        cls,_=policy_types('pure_soft_history_sac_v1')
        for uniform in (False,True):
            net=cls(30,uniform).native
            x=torch.randn(7,4,3)
            y,g,*_=net.components(x,torch.ones(7,4,1))
            y.square().sum().backward()
            if uniform:
                self.assertTrue((g==.25).all())
                self.assertIsNone(net.router[-1].weight.grad)
            else:
                self.assertGreater(net.router[-1].weight.grad.norm().item(),0)

import unittest
import numpy as np
import torch
from src.research.moe_sboed.v6.history_sac import Deployment,HistorySAC
from src.research.moe_sboed.v6.dense_history_sac import DenseDeployment,DenseHistorySAC


class DenseControlTest(unittest.TestCase):
    def test_control_matches_size_and_updates_all_networks(self):
        torch.manual_seed(101)
        np.random.seed(101)
        dense=DenseDeployment(30,False)
        alg=DenseHistorySAC(dense,'cpu')
        old=Deployment(30,False)
        ref=HistorySAC(old,'cpu')
        for n,r in zip([dense.native,*alg._qfs],[old.native,*ref._qfs]):
            self.assertFalse(hasattr(n,'router') or hasattr(n,'experts'))
            self.assertLess(abs(sum(p.numel() for p in n.parameters())/
                                sum(p.numel() for p in r.parameters())-1),.002)
        x=torch.randn(8,30,3);mask=torch.zeros(8,30,1);mask[:,:4]=1
        a=torch.rand(8,2);d=dict(observation=x,mask=mask,action=a,next_observation=x+1,
                                  next_mask=mask,reward=torch.randn(8,1),terminal=torch.zeros(8,1))
        alg.collect_stats=True
        alg.optimize_policy(d);alg._update_targets()
        for n in [dense.native,*alg._qfs]:
            self.assertGreater(n.path[0].weight.grad.norm().item(),0)
        self.assertTrue(all(alg.metrics[k][1]==0 for k in ('actor','critic1','critic2')))

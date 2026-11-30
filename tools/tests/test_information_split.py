import inspect
import unittest
import torch

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.information_split import (
    PredictivePartition, TwoExpertPolicy, information_terms, losses, rollout)


class InformationSplitTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(131)
        self.bench = LocationFinding({"location_finding": {"design_bounds": [-4, 4]}})
        self.policy = TwoExpertPolicy(3)
        self.particles = torch.randn(7, 41, 4, dtype=torch.double)
        self.noise = torch.randn(7, 3, dtype=torch.double)
        self.split, _ = PredictivePartition.fit(self.bench, self.particles.flatten(0, 1),
                                               torch.randn(8, 2, dtype=torch.double))

    def test_chain_rule_against_discrete_enumeration(self):
        p = torch.tensor([.1,.3,.25,.35],dtype=torch.double)
        q = torch.tensor([[.9,.1],[.8,.2],[.3,.7],[.45,.55]],dtype=torch.double)
        z = torch.tensor([[False,False,True,True]])
        ix = torch.arange(4).repeat_interleave(2)
        outcomes = torch.arange(2).repeat(4)
        b,w,t = information_terms(p.log()[None],z,q[:, outcomes].T.log()[None,None],ix[None])
        joint = (p[:,None]*q).flatten()
        marginal = p @ q
        def kl(rows, base, weight):
            return (weight[:,None]*rows*(rows/base).log()).sum()
        zg = torch.stack([(p[:2]@q[:2])/.4,(p[2:]@q[2:])/.6])
        expected_b = kl(zg,marginal,torch.tensor([.4,.6],dtype=p.dtype))
        expected_w = kl(q,zg.repeat_interleave(2,dim=0),p)
        for values,target in [(b,expected_b),(w,expected_w),(t,kl(q,marginal,p))]:
            torch.testing.assert_close(values.flatten()@joint,target)
        torch.testing.assert_close(b+w,t)

    def test_expert_gradients_are_specific(self):
        _, aux = losses(self.bench,self.policy,self.particles,self.noise,1,self.split,self.noise)
        for k,loss in enumerate(aux):
            self.policy.zero_grad(set_to_none=True)
            loss.backward(retain_graph=True)
            def magnitude(module):
                return sum(p.grad.abs().sum().item() for p in module.parameters() if p.grad is not None)
            self.assertGreater(magnitude(self.policy.experts[k]),1e-8)
            self.assertEqual(magnitude(self.policy.experts[1-k]),0)
            self.assertEqual(magnitude(self.policy.router),0)

    def test_router_receives_full_horizon_gradient(self):
        objective,_ = losses(self.bench,self.policy,self.particles,self.noise,1)
        objective.backward()
        self.assertGreater(self.policy.router[-1].weight.grad.abs().sum().item(),1e-8)

    def test_actions_feasible(self):
        actions,_,tokens,g = rollout(self.bench,self.policy,self.particles[:,0],self.noise)
        self.assertTrue((actions.abs() <= 4).all())
        _,own,_ = self.policy(tokens[:,:2],1)
        self.assertTrue((self.bench.feasible(own,[],3).abs() <= 4).all())
        torch.testing.assert_close(g.sum(-1),torch.ones_like(g[:,:,0]))

    def test_observation_only_deployment_and_exchangeability(self):
        self.assertEqual(tuple(inspect.signature(self.policy.forward).parameters),('observed_tokens','remaining'))
        history = torch.randn(1,2,3,dtype=torch.double).repeat(2,1,1)
        logits,_,_ = self.policy(history,1)
        torch.testing.assert_close(logits[0],logits[1])
        swapped = self.particles.reshape(7,41,2,2).flip(-2).reshape_as(self.particles)
        self.assertTrue(torch.equal(self.split.labels(self.bench,self.particles),self.split.labels(self.bench,swapped)))

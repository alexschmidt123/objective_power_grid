import inspect
import io
import unittest
import numpy as np
import torch

from src.research.benchmarks import LocationFinding
from src.research.engine import rollout, replay_likelihood, logmeanexp
from src.research.native_rl_reference import native_history
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.history_sac import Actor, Critic, Deployment, HistorySAC, backup, increments


class HistorySACTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        np.random.seed(101)
        self.h = 4
        self.x = torch.randn(8,4,3)
        self.m = torch.ones(8,4,1)
        self.m[:,3] = 0
        self.a = torch.rand(8,2)*2-1
        self.actor = Deployment(self.h,False)
        self.algo = HistorySAC(self.actor,'cpu')
        self.nets = [self.actor.native,*self.algo._qfs]
        self.bench = LocationFinding({'location_finding':{'design_bounds':[-4,4]}})
    def components(self,net,x=None,m=None):
        return net.components(self.x if x is None else x,self.m if m is None else m,self.a if net.critic else None)

    def test_all_four_participate(self):
        for net in self.nets:
            calls = []
            hooks=[e.features.register_forward_hook(lambda *args: calls.append(1)) for e in net.experts]
            _,g,_,_ = self.components(net)
            self.assertEqual(len(calls),4)
            self.assertTrue((g>0).all())
            for h in hooks: h.remove()

    def test_softmax(self):
        for n in self.nets:
            torch.testing.assert_close(self.components(n)[1].sum(1),torch.ones(8))

    def test_uniform_exact_and_initialization_matched(self):
        torch.manual_seed(101)
        p = Deployment(4,False)
        alg = HistorySAC(p,'cpu')
        torch.manual_seed(101)
        u = Deployment(4,True)
        ctrl = HistorySAC(u,'cpu')
        for n,s in zip([p.native,*alg._qfs],[u.native,*ctrl._qfs]):
            for k,v in n.state_dict().items():
                self.assertTrue(torch.equal(v,s.state_dict()[k]))
            self.assertTrue((self.components(s)[1]==.25).all())

    def test_independent_parameters(self):
        groups=[{p.data_ptr() for p in n.parameters()} for n in [*self.nets,*self.algo._target_qfs]]
        self.assertEqual(sum(map(len,groups)),len(set.union(*groups)))
        for n in self.nets:
            self.assertEqual(len({e.preference.weight.data_ptr() for e in n.experts}),4)
            self.assertFalse(torch.equal(n.experts[0].features[0].weight,n.experts[1].features[0].weight))

    def update(self):
        d=dict(observation=self.x,mask=self.m,next_observation=self.x+1,
               next_mask=torch.ones_like(self.m),action=self.a,reward=torch.randn(8,1),
               terminal=torch.zeros(8,1))
        self.algo.collect_stats=True
        self.algo.optimize_policy(d)
        self.algo._update_targets()

    def test_attention_gradients(self):
        self.update()
        for g in self.algo.metrics['critic_gradients']:
            self.assertTrue(all(v>0 for v in g['attention']))
        for e in self.actor.native.experts:
            self.assertGreater(e.preference.weight.grad.norm().item(),0)

    def test_router_gradients(self):
        self.update()
        self.assertTrue(all(g['router']>0 for g in self.algo.metrics['critic_gradients']))
        self.assertGreater(self.actor.native.router[-1].weight.grad.norm().item(),0)

    def test_history_dependence(self):
        x=self.x.clone()
        x[:,0,2]+=2
        for n in self.nets:
            self.assertFalse(torch.allclose(self.components(n,x)[0],self.components(n)[0]))

    def test_padding(self):
        x=self.x.clone()
        x[:,3]=float('nan')
        for n in self.nets:
            torch.testing.assert_close(self.components(n,x)[0],self.components(n)[0])

    def test_empty(self):
        for n in self.nets:
            zero=self.components(n,m=self.m*0)
            short=self.components(n,self.x[:,:0],self.m[:,:0])
            torch.testing.assert_close(zero[0],short[0])
            self.assertEqual(zero[3].abs().sum().item(),0)

    def test_telescope(self):
        r=rollout(self.bench,self.actor,4,12,773,128)
        ll,_,_=replay_likelihood(self.bench,r['particles'],r['actions'],r['observations'])
        # rollout stores contrasts separately from the positive.
        truth_ll,_,_=replay_likelihood(self.bench,r['truth'][:,None],r['actions'],r['observations'])
        value=truth_ll[:,0]-logmeanexp(torch.cat((truth_ll,ll),1))
        rewards=increments(r['info'])
        torch.testing.assert_close(rewards.sum(1),value)
        self.assertTrue((rewards<0).any())

    def test_terminal(self):
        r=torch.tensor([.3,.7])
        torch.testing.assert_close(backup(r,torch.tensor([1.,0.]),torch.tensor([float('nan'),2.])),
                                   torch.tensor([.3,2.7]))

    def test_feasible(self):
        r=rollout(self.bench,self.actor,4,8,19,0)
        self.assertTrue((torch.stack(r['actions']).abs()<=4).all())

    def test_observed_only(self):
        self.assertEqual(list(inspect.signature(self.actor.native.forward).parameters),['observations','mask'])

    def test_standalone(self):
        self.assertFalse(any(isinstance(m,Critic) for m in self.actor.modules()))
        dist,_=self.actor.native(self.x,self.m)
        self.assertEqual(tuple(dist.sample().shape),(8,2))

    def test_score_reload(self):
        cloud=self.bench.sample((64,),torch.Generator().manual_seed(12))
        def scores(p):
            r=rollout(self.bench,p,4,8,19,0)
            return contrast_scores(self.bench,r,cloud,16,'cpu')[0]
        expected=scores(self.actor)
        buf=io.BytesIO()
        torch.save(self.actor.state_dict(),buf)
        buf.seek(0)
        other=Deployment(4,False)
        other.load_state_dict(torch.load(buf,weights_only=True))
        torch.testing.assert_close(scores(other),expected,atol=0,rtol=0)

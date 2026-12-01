import inspect
import io
import unittest
from unittest.mock import patch

import torch

from src.research.moe_sboed.v6.information_router import InformationRouter, LocationModel
from src.research.moe_sboed.v6.information_training import (
    trajectory, prefix_scores, increments, router_loss, gradients, expert_credit, posterior_loss)


class InformationRoutingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(101)
        self.b = LocationModel({'location_finding':{'design_bounds':[-4,4]}})
        self.n = InformationRouter(self.b,3,False).double()
        self.truth = torch.randn(5,4,dtype=torch.double)
        self.y = torch.randn(5,3,1,dtype=torch.double)
        self.v = torch.randn(5,3,3,dtype=torch.double)
        self.neg = torch.randn(5,12,4,dtype=torch.double)

    def roll(self, net=None, **kw):
        return trajectory(net or self.n,self.truth,self.y,self.v,.25,**kw)

    def test_new_initializations_and_deployment(self):
        with patch('torch.load',side_effect=AssertionError('pretrained read')):
            torch.manual_seed(101)
            uniform=InformationRouter(self.b,3,True).double()
        for k,v in self.n.state_dict().items():
            torch.testing.assert_close(v,uniform.state_dict()[k],atol=0,rtol=0)
        self.assertTrue(set(inspect.signature(self.n.step).parameters).isdisjoint(
            {'truth','theta','noise','contrasts','reward'}))
        p=self.roll()
        for t,(r,u) in enumerate(zip(p['records'],self.roll(uniform)['records'])):
            self.assertTrue((r['g']>0).all())
            torch.testing.assert_close(r['g'].sum(-1),torch.ones_like(r['g'][:,0]))
            self.assertTrue((u['g']==.25).all())
            self.assertTrue((p['actions'][t].abs()<4).all())
            self.assertEqual(len(r['responses']),4)
            if t in (1,2):
                for q in r['commands'].split(self.n.query_sizes,-1):
                    self.assertGreater(q.std(0).max().item(),0)
        self.assertTrue((p['records'][-1]['responses'][-1]==0).all())
        self.assertGreater(p['records'][0]['responses'][-1].abs().max().item(),0)
        buf=io.BytesIO()
        torch.save(self.n.state_dict(),buf)
        buf.seek(0)
        uniform.uniform=False
        uniform.load_state_dict(torch.load(buf,weights_only=True))
        self.assertTrue(torch.equal(self.roll(uniform)['actions'][-1],p['actions'][-1]))

    def test_estimators_credits_and_group_gradients(self):
        for mode in ('spce','variational_ba'):
            self.n.zero_grad(set_to_none=True)
            p=self.roll()
            s=prefix_scores(self.n,p,mode,self.neg)
            torch.testing.assert_close(increments(s).sum(1),s[:,-1])
            if mode=='spce':
                from src.research.moe_sboed.v6.objective import cumulative_likelihood
                ll=cumulative_likelihood(self.b.benchmark,torch.cat((self.truth[:,None],self.neg),1),
                                         torch.stack(p['actions'],1),torch.stack(p['observations'],1))
                torch.testing.assert_close(s[:,-1],ll[:,0]-ll.logsumexp(-1)+torch.tensor(13.).double().log())
            c=expert_credit(p['records'],s[:,-1])
            for j in range(4):
                basis=torch.eye(4,dtype=self.truth.dtype)[j]
                def evaluated(sign):
                    pp=self.roll(override=(0,lambda g:g+sign*1e-5*(basis-g)))
                    return prefix_scores(self.n,pp,mode,self.neg)[:,-1]
                numeric=(evaluated(1)-evaluated(-1))/2e-5
                torch.testing.assert_close(numeric,c[:,0,j],atol=2e-6,rtol=3e-5)
            gradients(self.n,self.truth,self.y,self.v,.25,mode,self.neg)
            for module in [self.n.belief,self.n.router,self.n.command,self.n.fusion,self.n.encoder,
                           self.n.provisional,*self.n.experts]:
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters()))
                self.assertGreater(sum(float(p.grad.norm()) for p in module.parameters()),0)

    def test_history_derivatives_and_score_estimator(self):
        with torch.no_grad():
            self.n.router[-1].weight.normal_(0,.1)
        path=self.roll()
        signal=path['observations'][0]
        posterior_grad=torch.autograd.grad(path['belief_states'][:,-1].sum(),signal,retain_graph=True)[0]
        route_grad=torch.autograd.grad(path['records'][1]['v'].sum(),signal,retain_graph=True)[0]
        self.assertTrue(posterior_grad.abs().sum()>0 and route_grad.abs().sum()>0)
        s=prefix_scores(self.n,path,'variational_ba')
        loss=router_loss(self.n,path['records'],s,.25)
        actual=torch.autograd.grad(loss,self.n.router[-1].bias,retain_graph=True)[0]
        ret=s[:,-1:]-torch.cat((torch.zeros_like(s[:,:1]),s[:,:-1]),1)
        adv=ret-(ret.sum(0)-ret)/(len(ret)-1)
        expect=-(adv[:,:,None]*self.v/.25).sum(1).mean(0)
        torch.testing.assert_close(actual,expect)
        grad=torch.autograd.grad(loss,signal,allow_unused=True)[0]
        self.assertIsNone(grad)
        grad=torch.autograd.grad(posterior_loss(self.n,path),signal,allow_unused=True)[0]
        self.assertIsNone(grad)

    def test_vectorized_update_matches_microbatches(self):
        import copy
        for mode in ('spce','variational_ba'):
            a,b=copy.deepcopy(self.n),copy.deepcopy(self.n)
            args=(self.truth[:4],self.y[:4],self.v[:4])
            gradients(a,*args,.3,mode,self.neg[:4],peer_group=2)
            for i in (0,2):
                gradients(b,*(v[i:i+2] for v in args),.3,mode,self.neg[i:i+2],scale=.5)
            for x,y in zip(a.parameters(),b.parameters()):
                torch.testing.assert_close(x.grad,y.grad,atol=1e-10,rtol=1e-8)

    def test_adapter_dimensions_and_directional_derivative(self):
        theta=self.truth[:,None]; action=self.y[:,0,None].expand(-1,-1,2)
        direction=torch.randn_like(theta)
        exact=self.b.directional(theta,action,direction)
        eps=1e-6
        delta=(self.b.mean(theta+eps*direction,action)-self.b.mean(theta-eps*direction,action))/(2*eps)
        torch.testing.assert_close(exact,delta)
        class Other(LocationModel):
            latent_dim,design_dim,obs_dim,sigma=7,3,2,.5
            def __init__(self): pass
            def prior(self,shape,generator): return torch.randn(*shape,7,generator=generator,dtype=torch.double)
            def mean(self,x,a): return x[...,:2]+a[...,:2]
            def directional(self,x,a,v): return v[...,:2].expand_as(self.mean(x,a))
            def feasible(self,a,h): return a.tanh()
            def token(self,a,y): return torch.cat((a,y),-1)
        n=InformationRouter(Other(),2,False).double()
        x,_=n.step(n.initial(3),[],0)
        self.assertEqual(x.shape,(3,3))
        state=n.observe(n.initial(3),torch.randn(3,5,dtype=torch.double))
        self.assertEqual(n.step(state,[x],1)[0].shape,(3,3))

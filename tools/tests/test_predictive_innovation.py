"""Exact two-step credit, complete adaptive replay, and normal optimizer entry points."""
import math
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from src.research.moe_sboed.v6.channel_coordination import posterior_branch_credit
from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.moe_sboed.v6.predictive_innovation import PredictiveInnovationPolicy
from tools.moe_sboed.v6.information_experts import configuration, new, update


def two_step_quadrature(informative, centered, entropy=False):
    # Equiprobable hypotheses and antithetic choices. Both follow-up actions
    # depend on the first observed value in their own route coordinates.
    z, w = np.polynomial.hermite.hermgauss(52)
    z = torch.from_numpy(z)*math.sqrt(2)
    w = torch.from_numpy(w)/math.sqrt(math.pi)
    e, f = torch.meshgrid(z, z, indexing='ij')
    e, f = e.flatten(), f.flatten()
    prob = (w[:,None]*w).flatten()/4
    theta = z.new_tensor([-1.,1.])
    def params(sign):
        return sign*.8, .65 + (.23*sign if informative else 0)
    def follow(sign, y):
        shift, _ = params(sign)
        return sign*.6 + .4*y.tanh(), .7 + .25*(y-shift).tanh()
    def likelihood(sign, y, v):
        c, slope = params(sign)
        k, a = follow(sign, y)
        return -.5*((y[:,None]-c-slope*theta).square() +
                    (v[:,None]-k[:,None]-a[:,None]*theta).square())
    expected = estimated = square = 0.
    for sign in (1,-1):
        for j,target in enumerate(theta):
            c, a = params(sign)
            y = c + a*target + e
            k, b = follow(sign, y)
            v = k + b*target + f
            ll = likelihood(sign,y,v)
            expected += (prob*sign*(ll[:,j]-ll.logsumexp(-1)+math.log(2))).sum()
            pair=[]
            for alt in (1,-1):
                alt_c,_ = params(alt)
                routed_y = y-c+alt_c if centered else y
                alt_k,_ = follow(alt,routed_y)
                routed_v = v-k+alt_k if centered else v
                pair.append(likelihood(alt,routed_y,routed_v))
            credit = posterior_branch_credit(ll.new_zeros(ll.shape),torch.stack(pair,1),remaining_entropy=entropy)
            estimated += (prob*credit).sum()
            square += (prob*credit.square()).sum()
    return float(expected),float(estimated),float(square)


class PredictiveInnovationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg,self.base = configuration(Path('configs/moe_sboed/v6/predictive_innovation.yaml'))
        self.cfg.update(batch_size=8,contrasts=8,credit_group=2,auxiliary_prefix_batch=8)
        self.device = os.environ.get('V6_TEST_DEVICE','cpu')

    def model(self,h,uniform=False):
        return new(self.cfg,self.base,h,uniform,self.device,PredictiveInnovationPolicy)

    def test_information_neutral_shift_and_informative_change(self):
        raw = two_step_quadrature(False,False)
        centered = two_step_quadrature(False,True)
        self.assertLess(abs(centered[0]),1e-12)
        self.assertLess(centered[2],1e-25)
        self.assertGreater(raw[2],.001)
        for transform in (True,False):
            for entropy in (True,False):
                truth,estimate,_ = two_step_quadrature(True,transform,entropy)
                self.assertGreater(truth,.01)
                self.assertAlmostEqual(estimate,truth,places=6)

    def test_suffix_replay_against_scalar_reference(self):
        net,_ = self.model(6)
        gen=torch.Generator(device=self.device).manual_seed(7238)
        def noise(*shape):
            return torch.randn(*shape,dtype=net.basis.dtype,device=self.device,generator=gen)
        th=noise(3,4)
        eps=noise(3,6,3)
        neg=noise(3,7,4)
        stages=[0,2,5]
        with torch.no_grad():
            p=trajectory(net,th,noise(3,6,1),eps,.3)
            for mode in ('spce','variational_ba'):
                particles = torch.cat((th[:,None],neg),1) if mode=='spce' else th[:,None]
                expected=[]
                for i,start in enumerate(stages):
                    sl=slice(i,i+1)
                    factual,alt=net.initial(1),net.initial(1)
                    ah=[]
                    prefix=torch.zeros_like(particles[sl,:,0])
                    pos,minus=prefix.clone(),prefix.clone()
                    for t in range(6):
                        x=p['actions'][t][sl]; y=p['observations'][t][sl]
                        ll=net.model.log_channel(particles[sl],x[:,None],y[:,None])
                        if t<start:
                            ax,ay=x,y
                            prefix+=ll
                        else:
                            ax,_=net.step(alt,ah,t,eps[sl,t]*(-1 if t==start else 1),.3)
                            def center(st,action):
                                nodes,lw=net.belief.integration(st[1],t)
                                return (lw.exp()[:,:,None]*net.model.mean(nodes,action[:,None])).sum(1)
                            ay=y+(center(alt,ax)-center(factual,x))
                            pos+=ll
                            minus+=net.model.log_channel(particles[sl],ax[:,None],ay[:,None])
                        ah.append(ax)
                        factual=net.observe(factual,net.model.token(x,y))
                        alt=net.observe(alt,net.model.token(ax,ay))
                    pair=torch.stack((pos,minus),1)
                    if mode=='spce':
                        expected.append(posterior_branch_credit(prefix,pair))
                    else:
                        base=(net.belief.log_density(p['belief_states'][sl,start-1],th[sl]) if start else net.model.log_prior(th[sl]))
                        q=torch.stack([net.belief.log_density(st[1],th[sl])-base for st in (factual,alt)],1)
                        weighted=q*pair.squeeze(-1).softmax(1)
                        expected.append(weighted[:,0]-weighted[:,1])
                got=grouped_credit(net,p,eps,.3,stages,mode,neg if mode=='spce' else None)
                torch.testing.assert_close(got,torch.cat(expected),atol=1e-9,rtol=1e-9)

    def test_training_and_uniform_control(self):
        for h in (15,30):
            for mode in ('spce','variational_ba'):
                model,opt=self.model(h)
                control,control_opt=self.model(h,True)
                for p,q in zip(model.parameters(),control.parameters()):
                    torch.testing.assert_close(p,q,rtol=0,atol=0)
                for policy,opts in ((model,opt),(control,control_opt)):
                    router=[p.detach().clone() for p in policy.router.parameters()]
                    result=update(policy,self.cfg,opts,1,mode,self.device,4)
                    self.assertTrue(math.isfinite(result['spce_or_ba']))
                    self.assertTrue(all(p.isfinite().all() for p in policy.parameters()))
                    self.assertEqual(all(torch.equal(p,q) for p,q in zip(router,policy.router.parameters())),policy.uniform)
                    self.assertEqual(policy.calls['router_center_model_queries']==0,policy.uniform)
                    self.assertGreater(policy.calls['auxiliary_prefixes'],0)

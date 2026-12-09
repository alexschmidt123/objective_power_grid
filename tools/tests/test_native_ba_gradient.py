"""Check the implemented BA replay score against an independent adaptive Gaussian problem."""
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.research.moe_sboed.v6.native_collaborative import RoutedNative


class GaussianReplayGradient(unittest.TestCase):
    def test_mean_gradient_at_each_stage(self):
        torch.set_num_threads(1)
        n, sigma = 32768, .3
        rng = torch.Generator().manual_seed(821903)
        def normal(*shape):
            return torch.randn(shape, generator=rng, dtype=torch.float64)
        theta, eps, obs_noise = normal(n,1), normal(n,2,1), normal(n,2,1)
        mu = torch.tensor([.1,-.15],dtype=torch.float64).expand(n,2).clone().requires_grad_()
        def design(v, previous_design, observation):
            return .8 + .4*(v + .7*previous_design + .5*observation).tanh()
        def form(t, ds, ys):
            # Same information as the production collector (stage and observed prefix).
            x=ds.new_zeros(len(ds),4)
            x[:,t]=1.
            if t:
                x[:,2:]=torch.cat((ds[:,0],ys[:,0]),-1)
            return x
        d0=design(mu[:,0:1]+sigma*eps[:,0],0.,0.)
        y0=d0*theta+.5*obs_noise[:,0]
        d1=design(mu[:,1:2]+sigma*eps[:,1],d0,y0)
        y1=d1*theta+.5*obs_noise[:,1]
        ds=torch.stack((d0,d1),1); ys=torch.stack((y0,y1),1)
        # Exact posterior variance for the realized adaptive linear designs.
        eig=.5*torch.log1p(4*ds.square().sum(1))
        pathwise, = torch.autograd.grad(eig.sum(),mu)
        ds,ys=ds.detach(),ys.detach()
        def posterior(stage,ds_hist,ys_hist,params):
            d,y=ds_hist[:,:stage+1],ys_hist[:,:stage+1]
            precision=1.+4*d.square().sum(1)
            mean=4*(d*y).sum(1)/precision
            return torch.distributions.Normal(mean,precision.rsqrt()).log_prob(params).squeeze(-1)
        def logprior(th):
            return torch.distributions.Normal(0.,1.).log_prob(th).squeeze(-1)
        q0=posterior(0,ds,ys,theta); q1=posterior(1,ds,ys,theta)
        def action(x,e):
            m=(x[:,:2]*mu.detach()[0]).sum(-1,keepdim=True)
            return design(m+sigma*e,x[:,2:3],x[:,3:4])
        a=SimpleNamespace(n_stage=2,ds_hist=ds,ys_hist=ys,params=theta,
                          rewards_hist=torch.stack([q0-logprior(theta),q1-q0,torch.zeros_like(q0)],1),
                          prior=SimpleNamespace(log_poi_prior=logprior,deterministic=lambda th,d:(th*d,.5)),
                          post_approx=SimpleNamespace(log_poi_post=posterior),
                          actor_net=SimpleNamespace(action=action,encoder=nn.Identity(),router=nn.Identity()),
                          form_actor_input=form,replay_likelihoods=0,replay_posterior_rows=0,
                          cfg={'stage_peer_credit': True})
        for t in (0,1):
            stages=torch.full((n,),t,dtype=torch.long)
            credit,_=RoutedNative.routing_credit(a,eps,torch.zeros_like(ds),stages)
            score=eps[:,t,0]*credit/sigma
            residual=score-pathwise[:,t]
            se=residual.std().item()/n**.5
            self.assertGreater(pathwise[:,t].mean().item(),.05)
            self.assertLess(abs(residual.mean().item()),5*se)
            print(f'stage {t+1}: replay {score.mean():.5f}, exact-objective derivative '
                  f'{pathwise[:,t].mean():.5f}, paired MCSE {se:.5f}')

import os
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.research.moe_sboed.v6.native_collaborative import prefix_input, route_critic_pair
from tools.moe_sboed.v6.native_collaborative import build, digest, mixture_components, settings, train


class NativeBAMechanismTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = torch.device(os.environ.get('V6_TEST_DEVICE', 'cpu'))
        self.cfg, _, _ = settings()
        self.cfg.update(task_initialized_routing=True, normalized_expert_fusion=True,
                        normalized_ba_density=True, updates=1, initial_replay=16,
                        new_trajectories=12, replay_batch=12, replay_capacity=28,
                        posterior_updates=1, critic_updates=1, auxiliary_prefix_batch=8)

    def test_density_and_tail_learning_signal(self):
        with self.device:
            a, _ = build(self.cfg, 5, False)
            post = a.post_approx
            gmm = post.poi_post_nets[4][0]
            x = torch.zeros(3, 15)
            theta = torch.tensor([[0.,0.,0.,0.], [8.,-8.,9.,7.], [10.,12.,-15.,8.]])
            w,m,s = mixture_components(gmm,x)
            ref = torch.distributions.MixtureSameFamily(torch.distributions.Categorical(logits=w),
                    torch.distributions.Independent(torch.distributions.Normal(m,s),1))
            lp = post.log_poi_post(stage=4, inputs=x, params=theta)
            torch.testing.assert_close(lp,ref.log_prob(theta))
            self.assertLess(lp[-1].item(),-100)
            self.assertGreater(gmm(x,theta)[-1].item(),-63)
            grad, = torch.autograd.grad(lp[-1],gmm.mu_net[-1].bias)
            self.assertTrue(grad.isfinite().all() and grad.abs().max()>0)

    def test_fusion_and_actual_collector_credit(self):
        with self.device:
            uniform, ul = build(self.cfg, 5, True)
            cfg=dict(self.cfg, stage_peer_credit=True, critic_route_control=True)
            a, logger=build(cfg,5,False)
            actor=a.actor_net
            self.assertEqual(digest(actor),digest(uniform.actor_net))
            x=torch.randn(6,17)
            z=actor.encoder(x)
            f=actor.fusion_features(z)
            self.assertEqual(tuple(f.shape),(6,4,128))
            # Independent construction from the original private blocks of the head.
            raw=[F.linear(e(z),w) for e,w in zip(actor.experts,actor.decision[0].weight.chunk(4,1))]
            ref=torch.stack([F.layer_norm(r,(128,),eps=1e-5) for r in raw],1)
            torch.testing.assert_close(f,ref,atol=1e-5,rtol=2e-5)
            eps=torch.randn(6,3)
            state=actor.routing_state(x,z,f); mu=actor.mean(state)
            gate=((mu+actor.sigma*eps)@actor.basis.T).softmax(-1)
            def manual(g):
                hidden=(ref*g.unsqueeze(-1)).sum(1)+actor.decision[0].bias
                return -4+8*actor.decision[2](hidden.relu()).sigmoid()
            torch.testing.assert_close(actor.action(x,eps),manual(gate))
            torch.testing.assert_close(uniform.actor_net.action(x,eps),manual(torch.full_like(gate,.25)))
            noise=torch.zeros(6,2)
            v,slope=route_critic_pair(actor,a.critic_net,x,f,mu,eps,noise)
            def q_at(k):
                return torch.cat([a.critic_net(torch.cat((x,actor.action(x,sign*eps+k/actor.sigma)),-1))
                                  for sign in (1,-1)],-1)
            torch.testing.assert_close(v,q_at(0))
            inc=torch.zeros_like(eps,requires_grad=True)
            exact,=torch.autograd.grad(q_at(inc).sum()*.5,inc)
            torch.testing.assert_close(slope,exact,atol=2e-6,rtol=3e-4)
            self.check_collector(a, logger, cfg)
            train(uniform,ul,self.cfg)
            self.assertEqual((a.route_steps,uniform.route_steps),(1,0))

    def test_archived_collector_credit(self):
        with self.device:
            cfg=dict(self.cfg, normalized_expert_fusion=False, normalized_ba_density=False,
                     stage_peer_credit=True, critic_route_control=True)
            a,logger=build(cfg,5,False)
            self.check_collector(a,logger,cfg)

    def check_collector(self, a, logger, cfg):
        actor=a.actor_net
        actual_credit=a.routing_credit
        original=[p.detach().clone() for p in actor.router.parameters()]
        def audit(eps,noise,stages,**kw):
            ds,ys=a.ds_hist,a.ys_hist
            terminal=a.post_approx.log_poi_post(stage=4,ds_hist=ds,ys_hist=ys,params=a.params)
            terminal-=a.prior.log_poi_prior(a.params)
            torch.testing.assert_close(a.rewards_hist.sum(-1),terminal,atol=2e-5,rtol=2e-5)
            for t in range(5):
                x=a.form_actor_input(t,ds[:,:t],ys[:,:t])
                torch.testing.assert_close(prefix_input(ds,ys,torch.full_like(stages,t)),x)
                torch.testing.assert_close((actor.action(x,eps[:,t])+noise[:,t]).clamp(-4,4),ds[:,t])
            return actual_credit(eps,noise,stages,**kw)
        with patch.object(a,'routing_credit',side_effect=audit) as called:
            train(a,logger,cfg)
        self.assertEqual(called.call_count,1)
        # First Adam step must descend the exact recorded negative score objective.
        dp_dot_grad=sum(((p.detach()-before)*p.grad).sum() for p,before in zip(actor.router.parameters(),original))
        self.assertLess(dp_dot_grad.item(),0.)

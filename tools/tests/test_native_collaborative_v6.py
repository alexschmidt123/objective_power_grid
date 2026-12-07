import os
import unittest

import torch

from src.research.moe_sboed.v6.native_collaborative import prefix_input
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train, validate, rollout, deployment_noise


class NativeCollaborativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.device=os.environ.get('V6_TEST_DEVICE','cpu')

    def test_horizons_and_independent_initialization(self):
        with torch.device(self.device):
            cfg,_,_=settings()
            cfg.update(updates=2,initial_replay=12,replay_batch=8,new_trajectories=6,
                       replay_capacity=32,critic_updates=1,posterior_updates=1,credit_group=2,
                       auxiliary_prefix_batch=8,validation_cases=6)
            for h in (15,30):
                initial=None
                for uniform in (False,True):
                    with self.subTest(h=h,uniform=uniform):
                        a,logger=build(cfg,h,uniform)
                        current=[digest(a.actor_net),digest(a.critic_net)]+[digest(n[0]) for n in a.post_approx.poi_post_nets.values()]
                        if initial is None:
                            initial=current
                        self.assertEqual(initial,current)
                        self.assertEqual(len(set(digest(e) for e in a.actor_net.experts)),4)
                        self.assertEqual(a.update,0)
                        self.assertTrue(all(not opt.state for oo in a.post_approx.poi_post_optimizers.values() for opt in oo))
                        theta=a.prior.rvs(6)
                        eps=deployment_noise(198101,0,6,h,self.device)
                        ds,ys=rollout(a,theta,torch.randn(6,h,1),eps)
                        stage=torch.arange(6)%h
                        states=prefix_input(ds,ys,stage)
                        for i,t in enumerate(stage.tolist()):
                            x=a.form_actor_input(t,ds[i:i+1,:t],ys[i:i+1,:t])
                            torch.testing.assert_close(states[i:i+1],x)
                        if uniform:
                            x=states
                            feat=torch.stack([e(a.actor_net.encoder(x)) for e in a.actor_net.experts],1)
                            expected=-4+8*a.actor_net.decision((.25*feat).flatten(1)).sigmoid()
                            torch.testing.assert_close(a.actor_net.action(x,None),expected)
                        train(a,logger,cfg)
                        self.assertEqual(a.update,2)
                        self.assertEqual(a.route_steps,0 if uniform else 2)
                        self.assertEqual(a.replay_likelihoods>0,not uniform)
                        self.assertEqual(a.tasks.query_count,2*8*(h-1)*16)
                        self.assertEqual((a.actor_net.router.weight!=0).any().item(),not uniform)
                        self.assertTrue(all(torch.isfinite(p).all() for p in a.actor_net.parameters()))
                        result=validate(a,cfg)
                        for name in ('on_policy','common'):
                            self.assertTrue(torch.isfinite(torch.tensor(result[name]['gain'])).all())


    def test_shared_expert_critic(self):
        with torch.device(self.device):
            cfg, _, _ = settings()
            cfg.update(shared_expert_critic=True, updates=2, initial_replay=12, replay_batch=8,
                       new_trajectories=6, replay_capacity=32, critic_updates=1,
                       posterior_updates=1, credit_group=2, auxiliary_prefix_batch=8)
            for horizon in (15, 30):
                first = None
                for uniform in (False, True):
                    a, logger = build(cfg, horizon, uniform)
                    actor, critic = a.actor_net, a.critic_net
                    initial = digest(critic)
                    if first is None:
                        first = initial
                    self.assertEqual(first, initial)
                    self.assertEqual(digest(a.critic_target_net), initial)
                    self.assertIs(a.critic_target_net.read_slots.__self__, a.actor_target_net)
                    self.assertFalse(set(actor.parameters()) & set(critic.parameters()))
                    x = torch.randn(6, a.critic_input_dimn, requires_grad=True)
                    state = actor.stream.get_state().clone()
                    q = critic(x)
                    self.assertEqual(q.shape, (6, 1))
                    torch.testing.assert_close(q, critic(x))
                    self.assertTrue(torch.equal(state, actor.stream.get_state()))
                    q.sum().backward()
                    self.assertTrue(all(p.grad is None for p in actor.parameters()))
                    self.assertGreater(x.grad[:, -a.n_design:].abs().sum().item(), 0)
                    self.assertEqual(x.grad[:, :-a.n_design].count_nonzero().item(), 0)
                    train(a, logger, cfg)
                    self.assertNotEqual(digest(critic), initial)
                    self.assertNotEqual(digest(a.critic_target_net), initial)
                    self.assertEqual(a.route_steps, 0 if uniform else 2)

    def test_credit_matches_scalar_branch_with_shared_exploration(self):
        with torch.device(self.device), torch.no_grad():
            cfg,_,_=settings()
            h=4
            a,_=build(cfg,h,False)
            n=3
            th=a.prior.rvs(n)
            eps=torch.randn(n,h,3)
            noise=torch.randn(n,h,2)*2
            noise[0,0]=torch.tensor([8.,-8.])
            y=torch.randn(n,h,1)
            ds=th.new_zeros(n,h,2)
            a.actor_net.router.weight.normal_(std=.04)
            for t in range(h):
                x=a.form_actor_input(t,ds[:,:t],y[:,:t])
                ds[:,t]=(a.actor_net.action(x,eps[:,t])+noise[:,t]).clamp(-4,4)
            prior=a.prior.log_poi_prior(th)
            logq=[prior]+[a.post_approx.log_poi_post(stage=t,ds_hist=ds[:,:t+1],
                        ys_hist=y[:,:t+1],params=th) for t in range(h)]
            a.rewards_hist=torch.nn.functional.pad(torch.stack(logq,1).diff(dim=1),(0,1))
            a.params,a.ds_hist,a.ys_hist=th,ds,y
            stages=torch.tensor([0,1,h-1])
            credit,_=a.routing_credit(eps,noise,stages)
            for i,s in enumerate(stages.tolist()):
                values=[]
                ll=[]
                for sign in (1,-1):
                    d=ds[i:i+1].clone()
                    total=0.
                    for t in range(s,h):
                        x=a.form_actor_input(t,d[:,:t],y[i:i+1,:t])
                        e=eps[i:i+1,t]*(sign if t==s else 1)
                        d[:,t]=(a.actor_net.action(x,e)+noise[i:i+1,t]).clamp(-4,4)
                        mu,sd=a.prior.deterministic(th[i:i+1],d[:,t])
                        total+=torch.distributions.Normal(mu.double(),sd.double()).log_prob(y[i:i+1,t]).sum()
                    ll.append(total)
                    values.append(a.post_approx.log_poi_post(stage=h-1,ds_hist=d,
                                    ys_hist=y[i:i+1],params=th[i:i+1])[0]-logq[s][i])
                weights=torch.stack(ll).softmax(0)
                torch.testing.assert_close(credit[i],(weights[0]*values[0]-weights[1]*values[1]).float(),
                                           atol=2e-5,rtol=2e-5)

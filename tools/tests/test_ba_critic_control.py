import os
import unittest

import numpy as np
import torch

from src.research.moe_sboed.v6.native_collaborative import route_critic_pair
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class CriticControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_expected_score_correction_vanishes(self):
        # Integrate the Gaussian innovation and enumerate both possible outcomes.
        # A deliberately inaccurate control predicts a quadratic return.
        nodes, masses = np.polynomial.hermite.hermgauss(20)
        mean, sigma = .4, .3
        e = np.sqrt(2)*nodes
        v = np.stack((mean+sigma*e,mean-sigma*e),-1)
        q = v**2+2*v
        dq = (2*v+2).mean(-1)
        py = 1/(1+np.exp(-v))
        removed = np.zeros_like(e)
        for likelihood in (py,1-py):
            w = likelihood/likelihood.sum(-1,keepdims=True)
            removed += likelihood.mean(-1) * e/sigma * (w[:,0]*q[:,0]-w[:,1]*q[:,1])
        self.assertAlmostEqual(float(masses @ (dq-removed)/np.sqrt(np.pi)),0.,places=12)

    def test_native_pair_values_and_router_only_gradient(self):
        device=os.environ.get('V6_TEST_DEVICE','cpu')
        with torch.device(device):
            cfg,_,_=settings()
            cfg.update(task_initialized_routing=True,stage_peer_credit=True,critic_route_control=True,
                       updates=2,initial_replay=20,replay_batch=12,new_trajectories=13,
                       replay_capacity=40,critic_updates=1,posterior_updates=1,auxiliary_prefix_batch=8)
            a,logger=build(cfg,5,False)
            actor=a.actor_net
            x=torch.randn(4,17)
            enc=actor.encoder(x)
            feat=torch.stack([net(enc) for net in actor.experts],-2)
            mu=actor.mean(actor.routing_state(x,enc,feat))
            eps=torch.randn(4,3)
            noise=torch.randn(4,2)*.3
            noise[0]=8
            values,slope=route_critic_pair(actor,a.critic_net,x,feat,mu,eps,noise)
            def reference(shift):
                actions=[(actor.action(x,sign*eps+shift/actor.sigma)+noise).clamp(-4,4) for sign in (1,-1)]
                return torch.cat([a.critic_net(torch.cat((x,d),-1)) for d in actions],-1)
            with torch.no_grad():
                torch.testing.assert_close(values,reference(0.))
                for k in range(3):
                    step=torch.zeros_like(eps)
                    step[:,k]=.002
                    fd=(reference(step)-reference(-step)).mean(-1)/.004
                    torch.testing.assert_close(slope[:,k],fd,atol=2e-5,rtol=.05)
                self.assertEqual(slope[0].abs().sum().item(),0.)
            self.assertTrue(all(p.grad is None for mod in (actor,a.critic_net) for p in mod.parameters()))
            before=digest(actor.router)
            train(a,logger,cfg)
            self.assertNotEqual(before,digest(actor.router))
            self.assertEqual(a.route_steps,2)
            self.assertEqual(a.route_critic_rows,52)
            self.assertTrue(a.control_second_moments.isfinite().all())

import math
import unittest
from collections import Counter
from unittest.mock import patch

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from src.research.moe_sboed.v7.strategies import Continuation, strategy_values
from tools.moe_sboed.v6.information_experts import configuration
from tools.moe_sboed.v6.staged_training import development
from tools.moe_sboed.v7.train import (CONFIG, build, deployment_noise, information_returns,
                                      sign_given_choice, update)


class StrategyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_dispatch_keeps_versions_and_methods_separate(self):
        from src.research.project_scope import guard
        for method in ('moe-sboed', 'moe-sboed-uniform'):
            self.assertTrue(guard(['--moe-sboed-v7','--config',str(CONFIG),'--method',method]))
        for wrong in (['--config',str(CONFIG),'--method','dad'],
                      ['--config','configs/moe_sboed/v6/collaborative_soft.yaml','--method','moe-sboed']):
            with self.assertRaises(ValueError):
                guard(['--moe-sboed-v7',*wrong])

    def test_screening_versus_precise_measurements(self):
        # Twelve equally likely hypotheses split into two groups of six. The
        # screen reports the group. Each precise instrument reports the member
        # within its own group and returns independent uniform noise elsewhere.
        w = torch.full((1, 12), 1/12, dtype=torch.double)
        channel = w.new_zeros(1, 3, 12, 6)
        for j in range(12):
            group, member = divmod(j, 6)
            channel[0, 0, j, group] = 1.
            channel[0, 1+group, j, member] = 1.
            channel[0, 2-group, j] = 1/6
        cont = Continuation(6).double()
        draws = w.new_full((4, 2), .5)
        scores, _ = strategy_values(w, channel, 2, 2, cont, draws, Counter())
        greedy, batch, short, full = scores[0]
        torch.testing.assert_close(greedy, w.new_tensor([math.log(2), math.log(6)/2, math.log(6)/2]))
        self.assertAlmostEqual(batch[0].item(), math.log(2)+.5*math.log(6))
        self.assertAlmostEqual(short[0].item(), math.log(12))
        self.assertLess(batch[0], batch[1])
        self.assertGreater(short[0], short[1])
        torch.testing.assert_close(full, short)
        last, _ = strategy_values(w, channel, 1, 2, cont, draws, Counter())
        torch.testing.assert_close(last, greedy.expand(1, 4, -1))

    def test_three_step_full_rollout_matches_independent_enumeration(self):
        # Three independent fair bits. Each experiment reveals one bit. Compare
        # the production full-rollout routine to enumeration of real leaf masses
        # under a continuation forced to repeat experiment zero at step two.
        import itertools
        bits = list(itertools.product((0, 1), repeat=3))
        w = torch.full((1,8), 1/8, dtype=torch.double)
        channel = torch.nn.functional.one_hot(torch.tensor(bits).T, 2).double()[None]
        class RepeatFirst(torch.nn.Module):
            def forward(self, f):
                scores = torch.zeros_like(f[...,0])
                scores[...,0] = 1.
                return scores
        draws = ((torch.arange(8, dtype=torch.double)+.5)/8)[:,None].expand(-1,3)
        scores, _ = strategy_values(w,channel,3,3,RepeatFirst(),draws,Counter())
        for a in range(3):
            leaves = Counter()
            for theta in bits:
                # Optimal final measurement reveals any remaining unobserved bit.
                final = next(j for j in range(3) if j not in (a,0))
                leaves[(theta[a],theta[0],theta[final])] += 1
            expected = -sum((n/8)*math.log(n/8) for n in leaves.values())
            self.assertAlmostEqual(scores[0,3,a].item(), expected)
        self.assertGreater(scores[0,3,1], scores[0,3,0])
        self.assertTrue(torch.allclose(scores[0,1], scores[0,2]))

    def test_conditional_route_credit_matches_exact_latent_sign_score(self):
        weights = torch.tensor([.25,.75], dtype=torch.double)
        # The two first candidates have different observation channels and each
        # completed suffix includes a second experiment chosen from the first reading.
        first = weights.new_tensor([[.2,.75],[.7,.33]])
        next_prob = weights.new_tensor([[[.5,.7],[.8,.1]],[[.24,.58],[.32,.85]]])
        cfg,base = configuration(CONFIG)
        policy,_ = build(cfg,base,2,False,'cpu')
        mu = weights.new_tensor([[.15,-.2,.1]])
        noise = weights.new_tensor([[.8,-.6,.2]])
        prefs = weights.new_tensor([[.7,.3],[.2,.8],[.15,.85],[.5,.5]])
        plus = ((mu+.4*noise)@policy.basis.T).softmax(-1)[0] @ prefs
        minus = ((mu-.4*noise)@policy.basis.T).softmax(-1)[0] @ prefs
        expected = conditioned = 0.
        for action in range(2):
            sign = sign_given_choice(mu,noise,.4,policy.basis,prefs[:,action][None]).item()
            for y in range(2):
                for z in range(2):
                    p = first[action] if y else 1-first[action]
                    q = next_prob[action,y] if z else 1-next_prob[action,y]
                    joint = weights*p*q
                    log_gain = (joint/joint.sum()/weights).log()
                    expected += .5*(plus[action]-minus[action])*float((joint*log_gain).sum())
                    conditioned += .5*(plus[action]+minus[action])*float((joint*log_gain).sum())*sign
        self.assertGreater(abs(expected),1e-5)
        torch.testing.assert_close(expected,conditioned,rtol=1e-12,atol=1e-14)
        self.assertAlmostEqual(sign_given_choice(mu,noise,.4,policy.basis,weights.new_full((1,4),.5)).item(),0.)

    def test_training_modes_horizons_and_independence(self):
        cfg, base = configuration(CONFIG)
        small = dict(cfg, candidates=3, scenarios=2, batch_size=4, credit_group=1,
                     contrasts=7, posterior_width=12, validation_cases=4)
        for horizon in (15,30):
            for uniform in (False, True):
                for mode in ('spce','variational_ba'):
                    with self.subTest(horizon=horizon,uniform=uniform,mode=mode):
                        with patch('torch.load', side_effect=AssertionError('inherited parameters')):
                            net, opts = build(small,base,horizon,uniform,'cpu')
                        initial = {k:p.detach().clone() for k,p in net.named_parameters()}
                        row = update(net,small,opts,1,mode,'cpu',4)
                        self.assertTrue(all(math.isfinite(v) for v in row['raw_gradient_norm'].values()))
                        self.assertEqual('router' in row['raw_gradient_norm'], not uniform)
                        self.assertGreater(net.calls['rollout_observations'],0)
                        self.assertTrue(any(not torch.equal(initial[k],p) for k,p in net.named_parameters()
                                            if k.startswith('continuation.')))
                        self.assertEqual(any(not torch.equal(initial[k],p) for k,p in net.named_parameters()
                                             if k.startswith('router.')),not uniform)
                        if mode=='variational_ba':
                            val = development(net,small,mode,policy_noise=deployment_noise)
                            self.assertTrue({'on_policy','common'} <= val.keys())

    def test_factual_particle_credit_and_frozen_terminal_score(self):
        from src.research.moe_sboed.v6.information_training import prefix_scores
        cfg,base=configuration(CONFIG)
        net,_=build(cfg,base,3,False,'cpu')
        rng=torch.Generator().manual_seed(19)
        theta=net.model.prior((4,),rng)
        neg=net.model.prior((4,7),rng)
        noise=torch.randn(4,3,1,dtype=torch.double,generator=rng)
        path=trajectory(net,theta,noise,deployment_noise(101,0,4,3,'cpu'),.15)
        stages=torch.tensor([0,1,2,0])
        with torch.no_grad():
            terminal,gain=information_returns(net,path,'spce',neg,stages)
            torch.testing.assert_close(terminal,prefix_scores(net,path,'spce',neg)[:,-1])
            particles=torch.cat((theta[:,None],neg),1)
            for i,t in enumerate(stages.tolist()):
                prior=torch.ones(8,dtype=torch.double)/8
                for j,(x,y) in enumerate(zip(path['actions'],path['observations'])):
                    if j==t:
                        initial=prior
                    likelihood=net.model.log_channel(particles[i],x[i],y[i]).exp()
                    prior=prior*likelihood
                    prior=prior/prior.sum()
                torch.testing.assert_close(gain[i],(prior*(prior/initial).log()).sum())

    def test_same_initialization_case_rng_and_candidate_controls(self):
        cfg,base = configuration(CONFIG)
        a,_ = build(cfg,base,3,False,'cpu')
        b,_ = build(cfg,base,3,True,'cpu')
        for k,v in a.state_dict().items():
            torch.testing.assert_close(v,b.state_dict()[k],atol=0,rtol=0)
        eps = deployment_noise(101,1,3,3,'cpu')
        torch.testing.assert_close(eps, deployment_noise(101,0,5,3,'cpu')[1:4])
        truth = torch.zeros(3,4,dtype=torch.double)
        obs = torch.zeros(3,3,1,dtype=torch.double)
        p = trajectory(b,truth,obs,eps,.15)
        for x,r in zip(p['actions'],p['records']):
            self.assertTrue((x.abs() <= 4).all())
            self.assertTrue((r['g']==.25).all())
        # Derivative of expected reward under the exact categorical distribution.
        rewards = torch.arange(cfg['candidates'],dtype=torch.double)
        choices, values, _ = a.plan(a.initial(3)[1],0,eps[:,0,4:])
        prob = (values / (a.log_temperature.tanh()*math.log(2)).exp()).softmax(-1).mean(1)
        exact = torch.autograd.grad((prob*rewards).sum(),a.log_temperature,retain_graph=True)[0]
        score = torch.autograd.grad((prob.detach()*rewards*prob.log()).sum(),a.log_temperature)[0]
        torch.testing.assert_close(exact,score)
        r = p['records'][0]
        i = r['selected']
        torch.testing.assert_close(p['actions'][0],choices[torch.arange(3),i])
        torch.testing.assert_close(r['action_logprob'],prob[torch.arange(3),i].log())

import itertools
import math
import unittest
from pathlib import Path

import torch
import yaml

from src.research.moe_sboed.v6.channel_coordination import posterior_branch_credit
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.staged_training import new, setup, update


class TestCoordination(unittest.TestCase):
    def test_exact_two_stage_posterior_experiment(self):
        # Two hypotheses, two soft-route interventions, future design depends on first outcome.
        prior = torch.tensor([.3,.7],dtype=torch.float64)
        true_difference = expected_credit = 0.
        raw_second = rb_second = 0.
        outcomes = []
        for first,second in itertools.product((0,1),repeat=2):
            likelihood = []
            for sign in (0,1):
                p1 = prior.new_tensor([.17,.68]) if sign else prior.new_tensor([.35,.45])
                p2 = prior.new_tensor([[.1,.85],[.45,.6]])[first ^ sign]
                likelihood.append((p1 if first else 1-p1)*(p2 if second else 1-p2))
            table = torch.stack(likelihood)
            joint = prior[None,:]*table/2
            posterior = joint/joint.sum(1,keepdim=True)
            label_gain = (posterior/prior).log()*prior.new_tensor([[1.],[-1.]])
            true_difference += float((joint*label_gain).sum())
            raw_second += float((joint*label_gain.square()).sum())
            credit, sign_mean = posterior_branch_credit(prior.log()[None],table.log()[None],return_sign_mean=True)
            torch.testing.assert_close(sign_mean[0],(joint[0].sum()-joint[1].sum())/joint.sum())
            outcomes.append((joint.sum().item(),credit.item(),sign_mean.item()))
            credit = credit.item()
            expected_credit += joint.sum().item()*credit
            rb_second += joint.sum().item()*credit**2
        self.assertAlmostEqual(true_difference,expected_credit,places=13)
        self.assertLess(rb_second,raw_second)
        self.assertAlmostEqual(sum(p*d for p,c,d in outcomes),0.,places=14)
        # Exact expectations under the predictive mixture; any fixed baseline is unbiased.
        b_star = sum(p*c*d for p,c,d in outcomes) / sum(p*d*d for p,c,d in outcomes)
        for b in (0., .7, -1., b_star):
            self.assertAlmostEqual(sum(p*(c-b*d) for p,c,d in outcomes), true_difference, places=13)
        self.assertLess(sum(p*(c-b_star*d)**2 for p,c,d in outcomes),rb_second)
        self.assertGreater(abs(true_difference),1e-4)
        identical = torch.zeros(3,2,4,dtype=torch.float64)
        torch.testing.assert_close(posterior_branch_credit(identical[:,0],identical),torch.zeros_like(identical[:,0,0]))

    def test_training_path_and_independence(self):
        c=yaml.safe_load(Path('configs/moe_sboed/v6/channel_coordination.yaml').read_text())
        base=yaml.safe_load(Path(c['training_lock']).read_text())
        c.update(posterior_only=1,provisional=1,expert_preparation=1,joint=2,contrasts=7)
        torch.set_num_threads(1)
        for mode in ('spce','variational_ba'):
            for uniform in (False,True):
                net,opts=new(c,base,3,uniform,'cpu')
                initial=[p.detach().clone() for p in net.router.parameters()]
                for u in range(1,6):
                    row=update(net,c,mode,u,opts,'cpu',batch=8,micro=4)
                    self.assertTrue(all(math.isfinite(x) for x in row['raw_norm'].values()))
                self.assertEqual(any(not torch.equal(a,b) for a,b in zip(initial,net.router.parameters())),not uniform)
                self.assertEqual(net.calls['router_replay_likelihoods']>0,not uniform)
                # With all expert outputs fixed there is no residual or history-to-design path.
                for e in net.experts:
                    for p in e.parameters(): p.data.zero_()
                setup(net,'joint')
                path=trajectory(net,torch.randn(5,4,dtype=torch.double),torch.randn(5,3,1,dtype=torch.double),
                                torch.randn(5,3,3,dtype=torch.double),.15)
                x=torch.stack(path['actions'])
                torch.testing.assert_close(x,x[:1,:1].expand_as(x))


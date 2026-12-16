import itertools
import os
import unittest

import torch

from src.research.moe_sboed.v6.channel_coordination import crossfit_entropy_credit, posterior_branch_credit
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class CrossfitCreditTests(unittest.TestCase):
    def test_two_episode_expectation(self):
        # Enumerate both independent outcomes. Same-episode fitted coefficients
        # generally bias this expectation, even when the two endpoints are unbiased.
        prior = torch.tensor([.17, .32, .51], dtype=torch.double)
        p = prior.new_tensor([[.35, .73, .81], [.58, .15, .4]])
        after = prior.new_tensor([[[.21, .54, .78], [.4, .85, .2]],
                                  [[.39, .19, .67], [.9, .32, .1]]])
        branches, masses, target = [], [], 0.
        for first, second in itertools.product(range(2), repeat=2):
            q = after[:, first]
            ll = (p if first else 1-p) * (q if second else 1-q)
            branches.append(ll.log())
            joint = ll * prior / 2
            masses.append(joint.sum().item())
            posterior = joint / joint.sum(-1, keepdim=True)
            target += (joint * (posterior / prior).log() * prior.new_tensor([[1], [-1]])).sum().item()
        actual = 0.
        for a,b in itertools.product(range(4), repeat=2):
            result = posterior_branch_credit(prior.log().expand(2,-1),torch.stack((branches[a],branches[b])),
                                             entropy_peer_group=2,score_norm2=prior.new_ones(2))
            actual += masses[a]*masses[b]*result.mean().item()
        self.assertAlmostEqual(actual, target, places=13)

    def test_peer_weighting_and_zero_control(self):
        raw = torch.tensor([2., 4., -1., 2., 1.],dtype=torch.double)
        ctrl = torch.tensor([1., 2., 1., 2., 0.],dtype=torch.double)
        weights = torch.tensor([1., 3., 3., 1., 2.],dtype=torch.double)
        # First half uses (3*(-1)+1*2*2)/(3+4) = 1/7. Second half uses clipped 2.
        expected = raw - ctrl * raw.new_tensor([1/7,1/7,1,1,1])
        torch.testing.assert_close(crossfit_entropy_credit(raw,raw-ctrl,weights,5),expected)
        torch.testing.assert_close(crossfit_entropy_credit(raw,raw,weights,5),raw)
        ll = raw.new_tensor([[[0., -torch.inf], [-2., -torch.inf]]]).expand(2,-1,-1)
        self.assertTrue(posterior_branch_credit(raw.new_zeros(2,2),ll,entropy_peer_group=2,
                                                score_norm2=raw.new_ones(2)).isfinite().all())

    def test_production_update(self):
        torch.set_num_threads(1)
        device = os.environ.get('V6_TEST_DEVICE','cpu')
        cfg, base = configuration(CONFIG.with_name('collaborative_shared_features_crossfit_credit.yaml'))
        ref, _ = configuration(CONFIG.with_name('collaborative_shared_features.yaml'))
        self.assertEqual(cfg, dict(ref,crossfit_entropy_credit=True))
        for horizon in (15,30):
            for fixed in (True,False):
                nets, logs = [], []
                for config in (cfg,ref):
                    small = dict(config,batch_size=12,credit_group=4,contrasts=16,auxiliary_prefix_batch=8)
                    net,opts = new(small,base,horizon,fixed,device,CollaborativeSoft)
                    logs.append(update(net,small,opts,1,'spce',device,4))
                    nets.append(net)
                self.assertEqual(nets[0].calls,nets[1].calls)
                self.assertEqual(logs[0]['spce_or_ba'],logs[1]['spce_or_ba'])
                changes=[k for k,v in nets[0].state_dict().items() if not torch.equal(v,nets[1].state_dict()[k])]
                self.assertEqual(bool(changes),not fixed)
                self.assertTrue(all(k.startswith('router.') for k in changes))

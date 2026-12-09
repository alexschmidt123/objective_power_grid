import itertools
import os
import unittest
from unittest.mock import patch

import torch

from src.research.moe_sboed.v6 import native_collaborative as native
from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class StagePeerCreditTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_exact_signed_expectation(self):
        # Enumerate the two adaptive suffix outcomes for each of two independent
        # episodes, given the common prefix. The antithetic sign is integrated.
        likelihood = torch.tensor([[.8, .2], [.3, .7]], dtype=torch.float64)
        rewards = torch.tensor([[3., 6.], [2., 4.]], dtype=torch.float64)
        expected = .5 * ((likelihood * rewards).sum(1) * torch.tensor([1., -1.])).sum()
        actual = 0.
        for obs in itertools.product(range(2),repeat=2):
            ll = likelihood[:, list(obs)].T
            weights = ll / ll.sum(-1, keepdim=True)
            gains = rewards[:, list(obs)].T
            c, _ = native.peer_centered_credit(weights, gains, torch.tensor([0, 0]), 1)
            actual += ll.mean(1).prod() * c.mean()
        torch.testing.assert_close(actual, expected)

    def test_stage_offsets_and_singletons(self):
        w = torch.tensor([[.8,.2],[.1,.9],[.6,.4]],dtype=torch.float64)
        gains = torch.tensor([[7.,7.],[7.,7.],[4.,5.]],dtype=torch.float64)
        c,raw = native.peer_centered_credit(w,gains,torch.tensor([0,0,1]),2)
        torch.testing.assert_close(c[:2], torch.zeros_like(c[:2]))
        torch.testing.assert_close(c[2],raw[2])
        self.assertGreater(raw[:2].abs().sum().item(),0)

    def test_training_entry_point_and_work(self):
        device=os.environ.get('V6_TEST_DEVICE','cpu')
        cfg,_,_=settings()
        cfg.update(task_initialized_routing=True, updates=2, initial_replay=20, replay_batch=12,
                   new_trajectories=13, replay_capacity=40, critic_updates=1, posterior_updates=1,
                   auxiliary_prefix_batch=8, credit_group=3)
        with torch.device(device):
            h=5
            original,_=build(cfg,h,False)
            algo,logger=build(dict(cfg,stage_peer_credit=True),h,False)
            self.assertEqual(digest(original.actor_net),digest(algo.actor_net))
            self.assertEqual(digest(algo.actor_target_net),digest(algo.actor_net))
            with patch.object(algo,'routing_credit',wraps=algo.routing_credit) as calls:
                train(algo,logger,algo.cfg)
            expected_rows=0
            for args,_ in calls.call_args_list:
                stages=args[2]
                n=torch.bincount(stages,minlength=h)
                self.assertEqual((int(n.min()),int(n.max())),(2,3))
                expected_rows+=int((h-stages).sum())
            self.assertEqual(algo.route_steps,2)
            self.assertEqual(algo.replay_likelihoods,2*expected_rows)
            self.assertEqual(algo.replay_posterior_rows,2*13)
            self.assertNotEqual(digest(original.actor_net.router),digest(algo.actor_net.router))
            self.assertTrue(torch.isfinite(algo.credit_second_moments).all())

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from tools.moe_sboed.v6 import native_collaborative as driver


class UndiscountedDesign(unittest.TestCase):
    def test_runner_matches_the_pair_and_preserves_expert_targets(self):
        cfg, base, native = driver.settings()
        self.assertEqual(cfg['discount'], .9)
        torch.set_num_threads(1)
        for uniform in (False, True):
            args = SimpleNamespace(undiscounted_design=True, task_initialized_routing=True,
                                   stage_peer_credit=not uniform, critic_route_control=not uniform,
                                   shared_expert_critic=False, posterior_validation_mode='report-only',
                                   uniform=uniform, horizon=5, experiments=None)
            args.receipt = unittest.mock.MagicMock()
            # Capture the actual configuration arriving at model construction.
            cfg.update(updates=2, initial_replay=20, new_trajectories=13, replay_batch=12,
                       replay_capacity=40, critic_updates=1, posterior_updates=1,
                       auxiliary_prefix_batch=8)
            with patch.object(driver, 'settings', return_value=(cfg.copy(), base, native)), \
                 patch.object(driver, 'allocate_run'), patch.object(driver, 'build', side_effect=StopIteration) as build:
                with self.assertRaises(StopIteration):
                    driver.run(args)
                new, h, uniform_arg = build.call_args.args
            self.assertEqual((new['discount'],new['auxiliary_discount'],uniform_arg), (1.,.9,uniform))
            with torch.device(os.environ.get('V6_TEST_DEVICE', 'cpu')):
                algorithm, logger = driver.build(new, h, uniform_arg)
                driver.train(algorithm, logger, new)
                self.assertEqual(algorithm.discount, 1.)
                self.assertEqual(algorithm.route_steps, 0 if uniform else 2)
                inp=(torch.zeros(1,h,2),torch.zeros(1,h,1),torch.zeros(1,4),
                     torch.zeros(1,dtype=torch.long),torch.zeros(1,h+1))
                inp[-1][:,-1]=1
                future = algorithm.tasks.targets(*inp)[-1]
                torch.testing.assert_close(future, torch.full_like(future,.9**(h-1)/10))

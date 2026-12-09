import os
import unittest

import torch

from tools.moe_sboed.v6.native_collaborative import build, digest, settings, train


class UniformExpertStart(unittest.TestCase):
    def test_fresh_runs_match_until_routing_starts(self):
        with torch.device(os.environ.get('V6_TEST_DEVICE', 'cpu')):
            torch.set_num_threads(1)
            cfg, _, _ = settings()
            cfg.update(updates=3, uniform_start_updates=2, guided_updates=2, discount=1.,
                       auxiliary_discount=.9, task_initialized_routing=True,
                       initial_replay=20, replay_batch=12, new_trajectories=13,
                       replay_capacity=45, critic_updates=1, posterior_updates=1,
                       auxiliary_prefix_batch=8)
            results = []
            for uniform in (False, True):
                run_cfg=dict(cfg, stage_peer_credit=not uniform, critic_route_control=not uniform)
                alg, logger = build(run_cfg, 5, uniform)
                actor=alg.actor_net
                initial_router=digest(actor.router)
                logs=[]
                def observe():
                    logs.append(dict(step=alg.update, routes=alg.route_steps,
                                     replay=alg.replay_likelihoods, probes=actor.probe_decodes,
                                     mode=(actor.uniform,alg.actor_target_net.uniform),
                                     router=digest(actor.router), expert=digest(actor.experts),
                                     head=digest(actor.decision), history=digest(actor.encoder),
                                     critic=digest(alg.critic_net),
                                     posterior=digest(alg.post_approx.poi_post_nets[4][0]),
                                     designs=alg.ds_hist.detach().cpu().clone(),
                                     observations=alg.ys_hist.detach().cpu().clone()))
                logger.journal_callback=observe
                train(alg,logger,run_cfg)
                self.assertEqual([v['step'] for v in logs],[1,2,3])
                for row in logs[:2]:
                    self.assertEqual((row['routes'],row['replay'],row['probes']), (0,0,0))
                    self.assertEqual(row['router'], initial_router)
                    self.assertEqual(row['mode'], (True, True))
                self.assertEqual(logs[-1]['routes'],0 if uniform else 1)
                self.assertEqual(logs[-1]['mode'],(uniform,uniform))
                self.assertEqual(actor.uniform,uniform)
                self.assertEqual(actor.sigma,cfg['deployment_sigma'])
                if not uniform:
                    self.assertNotEqual(logs[-1]['router'],initial_router)
                    self.assertGreater(logs[-1]['replay'],0)
                results.append(logs)
            for a,b in zip(results[0][:2],results[1][:2]):
                for field in ('expert','head','history','critic','posterior'):
                    self.assertEqual(a[field], b[field],field)
                for field in ('designs','observations'):
                    torch.testing.assert_close(a[field],b[field],atol=0,rtol=0)

import copy
import os
import unittest
from unittest.mock import patch

import torch

from tools.moe_sboed.v6 import information_experts as driver
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft


class UniformDesignEpisodes(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        cfg,self.base = driver.configuration(CONFIG.with_name('collaborative_shared_features_uniform_design.yaml'))
        previous,_ = driver.configuration(CONFIG.with_name('collaborative_shared_features_crossfit_credit.yaml'))
        self.assertEqual(cfg,dict(previous,uniform_design_episodes=True))
        self.cfg = dict(cfg,batch_size=12,credit_group=2,contrasts=16,auxiliary_prefix_batch=12)

    def build(self, horizon, fixed=False):
        return driver.new(self.cfg,self.base,horizon,fixed,self.device,CollaborativeSoft)

    def test_assignments_replay_and_gradients(self):
        for h in (15,30):
            net,opts = self.build(h)
            for step in (1,2):
                assignments, replay_rows, scores = [], [], []
                reference_router = copy.deepcopy(net.router).requires_grad_(True)
                trajectory, grouped_credit, terminal = driver.trajectory, driver.grouped_credit, driver.terminal_design_score
                def collect(*args,**kwargs):
                    path = trajectory(*args,**kwargs)
                    fixed = kwargs['force_uniform']
                    for rec in path['records']:
                        if fixed:
                            self.assertTrue((rec['g']==.25).all())
                        else:
                            self.assertTrue((rec['g']>0).all())
                            self.assertFalse((rec['g']==.25).all())
                    assignments.extend([fixed]*len(path['truth']))
                    return path
                def credit(model,path,*args,**kwargs):
                    replay_rows.extend(path['truth'].unbind())
                    self.assertFalse((path['records'][0]['g']==.25).all())
                    values = grouped_credit(model,path,*args,**kwargs)
                    eps, sigma, stages = args[:3]
                    rows = torch.arange(len(stages),device=eps.device)
                    ts = torch.tensor(stages,device=eps.device)
                    inputs = torch.stack([r['inputs'].detach() for r in path['records']],1)[rows,ts]
                    direction = eps[rows,ts] * values[:,None] * (h/sigma)
                    (-(reference_router(inputs)*direction.detach()).sum()/6).backward()
                    return values
                def score(*args):
                    s = terminal(*args)
                    scores.extend(s.detach().tolist())
                    return s
                with patch.object(driver,'trajectory',collect), patch.object(driver,'grouped_credit',credit), \
                     patch.object(driver,'terminal_design_score',score):
                    row = driver.update(net,self.cfg,opts,step,'spce',self.device,4)
                first = step==1
                self.assertEqual(assignments,[first]*6+[not first]*6)
                self.assertEqual((len(replay_rows),row['learned_route_episodes'],row['uniform_route_episodes']),(6,6,6))
                self.assertAlmostEqual(row['spce_or_ba'],sum(scores)/12,places=10)
                self.assertGreater(row['raw_gradient_norm']['router'],0)
                torch.nn.utils.clip_grad_norm_(reference_router.parameters(),self.cfg['group_gradient_cap'])
                for actual,expected in zip(net.router.parameters(),reference_router.parameters()):
                    torch.testing.assert_close(actual.grad,expected.grad)
                self.assertTrue(all(p.isfinite().all() for p in net.parameters()))
            # Subsequent deployment is stochastic for all 12 episodes.
            state = net.initial(12)
            _, rec = net.step(state,[],0,torch.ones(12,3).to(state[0]),.15)
            self.assertFalse((rec['g']==.25).all())

    def test_uniform_control_and_logical_batch_invariance(self):
        for fixed in (True,False):
            a,oa=self.build(15,fixed)
            b,ob=self.build(15,fixed)
            ref=dict(self.cfg,uniform_design_episodes=False) if fixed else self.cfg
            ra=driver.update(a,self.cfg,oa,1,'spce',self.device,4)
            rb=driver.update(b,ref,ob,1,'spce',self.device,4 if fixed else 12)
            self.assertAlmostEqual(ra['spce_or_ba'],rb['spce_or_ba'],places=10)
            for key,val in a.state_dict().items():
                if fixed:
                    self.assertTrue(torch.equal(val,b.state_dict()[key]),key)
                else:
                    torch.testing.assert_close(val,b.state_dict()[key],atol=2e-8,rtol=2e-7)
            self.assertEqual(dict(a.calls),dict(b.calls))

import unittest

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, streams, terminal_design_score, update


class BlendedRouterTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        new_cfg, self.base = configuration(CONFIG.with_name('collaborative_soft_t30_blended_router_8k.yaml'))
        old_cfg, _ = configuration(CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'))
        self.assertEqual(new_cfg, dict(old_cfg, router_gradient='equal_replay_pathwise'))
        self.cfg = dict(new_cfg, batch_size=8, contrasts=8, credit_group=2,
                        auxiliary_prefix_batch=12, group_gradient_cap=1e8)
        self.old = self.cfg.copy()
        del self.old['router_gradient']

    def build(self, cfg, uniform=False):
        net, opts = new(cfg, self.base, 4, uniform, 'cpu', CollaborativeSoft)
        # Exercise nonzero derivatives through future history-dependent route means.
        with torch.no_grad():
            net.router[-1].weight.copy_(torch.randn_like(net.router[-1].weight)*0.03)
        return net, opts

    def direct_loss(self, net):
        cfg = self.cfg
        gen = streams('cpu', cfg['seed'] + 100003)
        total = 0.
        for _ in range(cfg['batch_size']//cfg['credit_group']):
            n=cfg['credit_group']
            theta=net.model.prior((n,),gen[0])
            noise=torch.randn(n,net.horizon,1,generator=gen[1],dtype=torch.double)
            eps=torch.randn(n,net.horizon,3,generator=gen[2],dtype=torch.double)
            neg=net.model.prior((n,cfg['contrasts']),gen[3])
            path=trajectory(net,theta,noise,eps,cfg['router_sigma_start'])
            total=total-terminal_design_score(net,path,'spce',neg).sum()/cfg['batch_size']
        return total

    def test_router_is_equal_blend_and_other_updates_match(self):
        original,oo=self.build(self.old)
        blended,ob=self.build(self.cfg)
        reference,_=self.build(self.cfg)
        reference.router.requires_grad_(True)
        direct=torch.autograd.grad(self.direct_loss(reference),tuple(reference.router.parameters()))
        row_orig=update(original,self.old,oo,1,'spce','cpu',4)
        row=update(blended,self.cfg,ob,1,'spce','cpu',4)
        for p,b,g in zip(original.router.parameters(),blended.router.parameters(),direct):
            torch.testing.assert_close(b.grad,0.5*(p.grad+g),rtol=1e-8,atol=1e-10)
        for name,p in original.named_parameters():
            if not name.startswith('router.'):
                other=dict(blended.named_parameters())[name]
                torch.testing.assert_close(other,p,rtol=1e-9,atol=1e-11)
        self.assertEqual(row['spce_or_ba'],row_orig['spce_or_ba'])
        self.assertEqual(original.calls,blended.calls)
        self.assertGreater(row['router_components']['pathwise_norm'],0)
        self.assertGreater(row['router_components']['replay_norm'],0)

    def test_pathwise_matches_common_random_number_finite_difference(self):
        net,_=self.build(self.cfg)
        net.router.requires_grad_(True)
        bias=net.router[-1].bias
        actual=torch.autograd.grad(self.direct_loss(net),bias)[0][0]
        h=1e-5
        with torch.no_grad():
            bias[0]+=h
            plus=self.direct_loss(net)
            bias[0]-=2*h
            minus=self.direct_loss(net)
        torch.testing.assert_close(actual,(plus-minus)/(2*h),rtol=2e-4,atol=1e-7)

    def test_microbatch_and_uniform_control(self):
        for uniform in (True,False):
            a,oa=self.build(self.cfg,uniform)
            b,ob=self.build(self.old if uniform else self.cfg,uniform)
            for step in (1,2):
                row=update(a,self.cfg,oa,step,'spce','cpu',2)
                update(b,self.old if uniform else self.cfg,ob,step,'spce','cpu',8)
                self.assertEqual('router_components' in row,not uniform)
            for k,p in a.state_dict().items():
                torch.testing.assert_close(p,b.state_dict()[k],rtol=1e-8,atol=1e-10)

import unittest
import torch

from src.research.moe_sboed.v6.prospective_discrimination import gaussian_information
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class ProspectiveDiscriminationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg, self.base = configuration(CONFIG.with_name('collaborative_soft_t30_design_discrimination_8k.yaml'))
        self.small = dict(self.cfg, batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=12)

    def net(self, uniform=False):
        return new(self.small, self.base, 4, uniform, 'cpu', CollaborativeSoft)

    def test_information_and_derivative_against_integrated_mixture(self):
        net, _ = self.net()
        means = torch.tensor([[-0.23, 0.39]], dtype=torch.double, requires_grad=True)
        weights = means.new_tensor([[0.3, 0.7]])
        def gain(x):
            return gaussian_information(x, weights.log(), 0.5, net.aux_noise_nodes, net.aux_noise_weights)
        y = torch.linspace(-6, 6, 12001, dtype=torch.double)
        density = torch.distributions.Normal(means.T, 0.5).log_prob(y)
        evidence = (weights.T.log() + density).logsumexp(0)
        reference = (weights * torch.trapezoid(density.exp() * (density-evidence), y)).sum()
        estimate = gain(means).sum()
        self.assertAlmostEqual(estimate.item(), reference.item(), places=5)
        torch.testing.assert_close(torch.autograd.grad(estimate, means)[0],
                                   torch.autograd.grad(reference, means)[0], rtol=0.002, atol=2e-5)
        torch.testing.assert_close(gain(means*0), means.new_zeros(1), atol=1e-14, rtol=0)

    def test_private_gradient_and_pre_observation_belief(self):
        net, _ = self.net()
        theta = torch.randn(4,4,dtype=torch.double)
        path = trajectory(net, theta, torch.randn(4,4,1,dtype=torch.double),
                          torch.randn(4,4,3,dtype=torch.double), .3)
        rows, stages = torch.arange(4), torch.tensor([0,1,2,3])
        loss = net.auxiliary_losses(path, rows, stages, .9)[1]
        loss.backward()
        for name,p in net.named_parameters():
            if name.startswith('experts.1.'):
                self.assertTrue(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0, name)
            else:
                self.assertTrue(p.grad is None or torch.count_nonzero(p.grad)==0, name)
        k0, k = len(net.belief.prior_nodes), net.belief.components * 2 * net.belief.dim
        self.assertEqual(net.calls['auxiliary_design_predictions'], k0+3*k)
        self.assertEqual(net.calls['auxiliary_mixture_likelihoods'], 9*(k0*k0+3*k*k))
        self.assertEqual(net.calls['auxiliary_hypothesis_likelihoods'], 0)
        hidden = path['belief_states'].detach().clone()
        for row,t in zip(rows,stages):
            hidden[row,t:] += 50
        changed = dict(path, truth=theta+3, belief_states=hidden)
        torch.testing.assert_close(net.auxiliary_losses(changed,rows,stages,.9)[1],loss,atol=0,rtol=0)

    def test_matched_initialization_and_full_update(self):
        original, _ = configuration(CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'))
        self.assertEqual(dict(original, discrimination_noise_order=9), self.cfg)
        a,oa = self.net()
        b,ob = self.net(True)
        parent,_ = new(original,self.base,4,False,'cpu',CollaborativeSoft)
        for name,p in a.named_parameters():
            torch.testing.assert_close(p, dict(b.named_parameters())[name], atol=0,rtol=0)
            torch.testing.assert_close(p, dict(parent.named_parameters())[name], atol=0,rtol=0)
        for net,opts in ((a,oa),(b,ob)):
            row = update(net,self.small,opts,1,'spce','cpu',4)
            self.assertEqual('router' in row['raw_gradient_norm'],not net.uniform)
            self.assertLess(row['auxiliary']['losses'][1],0)
            self.assertEqual(net.calls['auxiliary_prefixes'],12)
            self.assertTrue(all(p.isfinite().all() for p in net.parameters()))

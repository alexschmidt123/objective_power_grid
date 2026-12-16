import os
from collections import Counter

import torch

from tools.moe_sboed.v6.candidate_query_gate import CandidateQueryActor, CONFIG
from tools.moe_sboed.v6.information_experts import configuration, new
from tools.tests import test_frozen_expert_gate


class CandidateTest(test_frozen_expert_gate.FrozenExpertGateTest):
    actor = CandidateQueryActor
    config = CONFIG

    def test_candidate_reads_and_likelihood_identities(self):
        cfg, base = configuration(self.config)
        device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        net, _ = new(cfg, base, 15, False, device, self.actor)
        nodes = torch.randn(2, 7, 4, device=device, dtype=torch.float64, requires_grad=True)
        logw = torch.randn_like(nodes[..., 0]).log_softmax(-1)
        w = logw.exp()
        calls = Counter()
        reads = net.queries(nodes, logw, [], True, calls)
        self.assertEqual(tuple(v.shape[-1] for v in reads), net.queries.widths)
        self.assertEqual(calls['expert_candidate_predictive_means'], 2*4*7)
        self.assertEqual(calls['expert_opportunity_scenario_likelihoods'], 2*4*2*7)
        reverse = net.queries(nodes.flip((1,)), logw.flip((1,)), [], True, Counter())
        for actual, expected in zip(reads, reverse):
            torch.testing.assert_close(actual, expected)
        disc = reads[1].sinh().unflatten(1, (4,-1))
        candidates = net.model.query_design(disc[..., :2], []).detach()
        self.assertTrue(torch.all(candidates.abs() <= 4))
        loc = nodes.detach().requires_grad_(True)
        means = net.model.predictions(loc, candidates, [])
        difference = means.unsqueeze(-1) - means.unsqueeze(-2)
        kl = difference.square() / (2 * net.model.sigma**2)
        expected = (kl * w[:,None,:,None] * w[:,None,None,:]).sum((-1,-2))
        torch.testing.assert_close(disc[..., 3], expected)
        fisher = reads[2].sinh().unflatten(1,(4,-1))[...,2:]
        for k in range(4):
            grad, = torch.autograd.grad(means[:,k].sum(), loc, retain_graph=True)
            matrix = grad.transpose(1,2) @ (w.unsqueeze(-1) * grad) / net.model.sigma**2
            idx = torch.triu_indices(4,4,device=device)
            torch.testing.assert_close(fisher[:,k], matrix[:,idx[0],idx[1]])
        opportunity = reads[3].sinh().unflatten(1, (4,-1))
        utilities = opportunity[...,2:10].unflatten(-1,(2,4))
        self.assertGreater((utilities[:,:,0] - utilities[:,:,1]).abs().max().item(),0)
        stopped = Counter()
        terminal = net.queries(nodes, logw, [], False, stopped)
        self.assertTrue(torch.all(terminal[-1] == 0))
        self.assertEqual(stopped['expert_opportunity_scenario_likelihoods'], 0)
        for response in reads:
            gradient, = torch.autograd.grad(response.square().sum(), nodes, retain_graph=True)
            self.assertTrue(torch.isfinite(gradient).all() and gradient.abs().sum()>0)

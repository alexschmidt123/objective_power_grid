import itertools
import os
import unittest
from pathlib import Path

import numpy as np
import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.moe_sboed.v6.prospective_tasks import (
    affinity, explained_variance, prospective_losses, source_summaries, two_step_utility, updated_beliefs,
)
from tools.moe_sboed.v6.collaborative_soft import TaskUpdate
from tools.moe_sboed.v6.information_experts import configuration, new, update


class ProspectiveTasks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.device = os.environ.get('V6_TEST_DEVICE', 'cpu')
        self.cfg, self.base = configuration(Path('configs/moe_sboed/v6/collaborative_prospective_tasks.yaml'))
        self.cfg.update(batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=8)

    def model(self, horizon=15, uniform=False):
        return new(self.cfg, self.base, horizon, uniform, self.device, CollaborativeSoft)

    def test_observable_design_tradeoff_in_controlled_belief(self):
        net, _ = self.model()
        # First source straddles a cell boundary; the second varies inside one cell.
        nodes = net.basis.new_tensor([[a,-.5,b,1.1] for a,b in itertools.product([-.03,.03],[1.1,2.5])])[None]
        labels = source_summaries(nodes)
        swapped = source_summaries(nodes.roll(2,-1))
        for actual, expected in zip(swapped, labels):
            torch.testing.assert_close(actual, expected)
        logw = nodes.new_full((1,4),.25).log()
        scores = []
        for x in ([[-.04,-.5]], [[1.15,1.1]]):
            means = net.model.mean(nodes,nodes.new_tensor(x)[:, None]).squeeze(-1)
            scores.append([explained_variance(means,logw,target,net.model.sigma).item() for target in labels])
        self.assertGreater(scores[0][0],scores[1][0])
        self.assertLess(scores[0][1],scores[1][1])

    def test_observed_history_reverses_information_ranking(self):
        net, _ = self.model()
        nodes = net.basis.new_tensor([[a,-.5,b,1.1] for a,b in itertools.product([-.03,.03],[1.1,2.5])])
        designs = nodes.new_tensor([[-.04,-.5],[1.15,1.1]])
        mu = net.model.mean(nodes[None], designs[:,None]).squeeze(-1)
        z, mass = np.polynomial.hermite.hermgauss(41)
        z = nodes.new_tensor(z)*2**.5
        mass = nodes.new_tensor(mass)/np.pi**.5
        gains = []
        for observed in mu:
            # Update only from the completed measurement and its observed value.
            logw = (-.5*((observed[0]-observed)/net.model.sigma).square()).log_softmax(0)
            y = mu[:,:,None] + net.model.sigma*z
            ll = -.5*((y.unsqueeze(-1)-mu[:,None,None,:])/net.model.sigma).square()
            logp = (ll+logw).logsumexp(-1)
            conditional_ig = ((-.5*z.square()-logp)*mass*logw.exp()[None,:,None]).sum((1,2))
            gains.append(conditional_ig)
        self.assertGreater((gains[0][1]-gains[0][0]).item(),.6)
        self.assertGreater((gains[1][0]-gains[1][1]).item(),.6)

    def test_adaptive_followup_beats_each_fixed_followup_in_fixture(self):
        # First measurement splits four hypotheses into two groups. Different
        # follow-ups distinguish the remaining pair in each group.
        net, _ = self.model()
        mu = net.basis.new_tensor([[-1.,-1.,1.,1.]]).requires_grad_()
        future = mu.new_tensor([[[-2.,2.,0.,0.],[0.,0.,-2.,2.]]])
        logw = mu.new_full(mu.shape,.25).log()
        menu = affinity(future,.5)
        actual = two_step_utility(mu,menu,logw,.5)
        fixed = torch.stack([two_step_utility(mu,menu[:,j:j+1],logw,.5) for j in range(2)])
        self.assertGreater(actual.item(), fixed.max().item()+.1)
        self.assertTrue(torch.autograd.gradcheck(lambda v: two_step_utility(v,menu,logw,.5), (mu,)))
        # Identical predictive likelihoods leave both posterior and opportunity unchanged.
        lp, mass = updated_beliefs(mu*0, logw, .5)
        torch.testing.assert_close(lp, logw[:,None].expand_as(lp))
        torch.testing.assert_close(mass.sum(1), mu.new_ones(1))

    def test_private_credit_reaches_only_own_expert_and_shared_head(self):
        net, _ = self.model()
        ref = net.basis
        rng = torch.Generator(device=self.device).manual_seed(712419)
        def draw(*shape):
            return torch.randn(*shape, generator=rng, dtype=ref.dtype, device=ref.device)
        with torch.no_grad():
            path = trajectory(net,draw(5,4),draw(5,15,1),draw(5,15,3),.15)
        rows = torch.arange(5,device=ref.device)
        stages = rows*3
        encoded = torch.stack([r['encoded'] for r in path['records']],1)[rows,stages]
        features = [expert(encoded) for expert in net.experts]
        losses = prospective_losses(net,features,path,rows,stages)
        for j, loss in enumerate(losses):
            gradients = torch.autograd.grad(loss,[*features,net.head[-1].weight],retain_graph=True)
            self.assertTrue(all(g.isfinite().all() for g in gradients))
            self.assertGreater(gradients[-1].norm().item(),0)
            self.assertEqual([k for k,g in enumerate(gradients[:4]) if g.norm()>0],[j])
        params = TaskUpdate(net,self.cfg,1).parameters
        self.assertTrue({id(p) for p in net.head.parameters()}.issubset(id(p) for p in params))
        self.assertEqual(net.calls['auxiliary_probe_decodes'],20)
        self.assertEqual(net.calls['auxiliary_predictive_means'],4*(8+4*64))
        self.assertEqual(net.calls['auxiliary_belief_update_likelihoods'],9*(8**2+4*64**2))
        # Neither sampled truth nor the observations after the decision supply private targets.
        changed = dict(path, truth=path['truth']*100, belief_states=path['belief_states'].clone())
        for i,t in enumerate(stages):
            changed['belief_states'][i,t:] = 1e4
        torch.testing.assert_close(prospective_losses(net,features,changed,rows,stages), losses)
        last = prospective_losses(net, features, path, rows, stages.new_full(stages.shape,14))
        self.assertEqual(last[-1].item(),0.)

    def test_both_estimators_horizons_and_routing_controls(self):
        for h, mode in itertools.product((15,30),('spce','variational_ba')):
            learned, learn_opt = self.model(h)
            control, uniform_opt = self.model(h,True)
            for x,y in zip(learned.parameters(),control.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            for model, opts in ((learned,learn_opt),(control,uniform_opt)):
                before = [p.detach().clone() for p in model.router.parameters()]
                log = update(model,self.cfg,opts,1,mode,self.device,4)
                self.assertTrue(torch.tensor(log['auxiliary']['losses']).isfinite().all())
                self.assertGreater(log['auxiliary']['unscaled_gradient_norm'],0.)
                self.assertTrue(all(p.isfinite().all() for p in model.parameters()))
                self.assertEqual(all(torch.equal(p,q) for p,q in zip(before,model.router.parameters())),model.uniform)
                if model.uniform:
                    state = model.initial(1)
                    _,record = model.step(state,[],0)
                    torch.testing.assert_close(record['g'],record['g'].new_full((1,4),.25),atol=0,rtol=0)

import unittest
import torch

from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.moe_sboed.v6.channel_coordination import compare_routes
from tools.moe_sboed.v6.collaborative_soft import CONFIG, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new, update


class CollaborativeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg, self.base = configuration(CONFIG)
        self.cfg.update(batch_size=8, credit_group=2, contrasts=8, auxiliary_prefix_batch=12)

    def build(self, horizon=4, uniform=False):
        return new(self.cfg, self.base, horizon, uniform, 'cpu', CollaborativeSoft)

    def path(self, net, n=6):
        theta = torch.randn(n,4,dtype=torch.double)
        noise = torch.randn(n,net.horizon,1,dtype=torch.double)
        eps = torch.randn(n,net.horizon,3,dtype=torch.double)
        return trajectory(net,theta,noise,eps,.3), eps

    def test_initialization_and_weighted_slots(self):
        net, _ = self.build()
        fixed, opts = self.build(uniform=True)
        self.assertNotIn('router', opts)
        for key, value in net.state_dict().items():
            self.assertTrue(torch.equal(value, fixed.state_dict()[key]), key)
        self.assertTrue(all(not torch.equal(e[0].weight, f[0].weight)
                            for j,e in enumerate(net.experts) for f in net.experts[:j]))
        captured = []
        hook = net.head.register_forward_pre_hook(lambda module, args: captured.append(args[0]))
        path, _ = self.path(net)
        hook.remove()
        for rec, fused in zip(path['records'], captured):
            torch.testing.assert_close(fused,(rec['g'][...,None]*rec['features']).flatten(1))
            self.assertEqual(fused.shape[-1],256)
            self.assertTrue((rec['g']>0).all())
        _, row = fixed.step(fixed.initial(3),[],0)
        self.assertTrue((row['g']==.25).all())

    def test_supervision_formulas_and_private_gradients(self):
        net,_ = self.build()
        path,_ = self.path(net)
        rows=torch.arange(4)
        stages=torch.arange(4)
        coarse,dis,fine,planning = net.task_targets(path,rows,stages,.9)
        targets = (coarse,dis,fine,planning)
        self.assertTrue(all(not x.requires_grad for x in targets))
        torch.testing.assert_close(coarse.sum(1),torch.ones(4,dtype=torch.double))
        swapped=dict(path,truth=path['truth'].reshape(-1,2,2).flip(1).flatten(1))
        swapped_targets=net.task_targets(swapped,rows,stages,.9)
        torch.testing.assert_close(coarse,swapped_targets[0])
        torch.testing.assert_close(fine,swapped_targets[2])
        for row,t in zip(rows.tolist(),stages.tolist()):
            ll=net.hypotheses.new_zeros(16)
            for x,y in zip(path['actions'][:t],path['observations'][:t]):
                ll+=net.model.log_channel(net.hypotheses,x[row],y[row])
            torch.testing.assert_close(dis[row],((ll[::2]-ll[1::2])/max(t,1)/10).clamp(-5,5))
            values=net.belief.log_density(path['belief_states'][row],path['truth'][row])
            gains=values.diff(prepend=net.model.log_prior(path['truth'][row:row+1]))
            expected=sum(.9**(s-t)*gains[s] for s in range(t,net.horizon))/10
            torch.testing.assert_close(planning[row,0],expected)
        losses=net.auxiliary_losses(path,rows,stages,.9)
        for k in range(4):
            grads=torch.autograd.grad(losses[k],tuple(net.experts.parameters()),retain_graph=True)
            for j in range(4):
                self.assertEqual(any(g.abs().max()>0 for g in grads[4*j:4*j+4]), j==k)
        losses.sum().backward()
        for module in (net.encoder,net.belief,net.router,net.head):
            self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_score_credit_matches_scalar_suffix_replay(self):
        net,_ = self.build()
        path,eps=self.path(net)
        stages=[0,3,1,2,1,0]
        for mode in ('spce','variational_ba'):
            contrasts=torch.randn(6,8,4,dtype=torch.double) if mode=='spce' else None
            credit=grouped_credit(net,path,eps,.3,stages,mode,contrasts)
            by_stage=[compare_routes(net,path,eps,.3,t,mode,contrasts) for t in range(4)]
            torch.testing.assert_close(credit,torch.stack([by_stage[t][i] for i,t in enumerate(stages)]))
            self.assertGreater(credit.abs().max().item(),0.)

    def test_both_horizons_modes_and_microbatch_invariance(self):
        for h in (15,30):
            for mode in ('spce','variational_ba'):
                for uniform in (False,True):
                    with self.subTest(horizon=h,estimator=mode,uniform=uniform):
                        net,opts=self.build(h,uniform)
                        cfg=dict(self.cfg,uniform_updates=0,joint_updates=1)
                        row=update(net,cfg,opts,1,mode,'cpu',4)
                        self.assertEqual(net.calls['auxiliary_hypothesis_likelihoods'],12*(h-1)*16)
                        self.assertEqual(row['auxiliary']['prefixes'],12)
                        self.assertEqual('router' in row['raw_gradient_norm'],not uniform)
                        self.assertTrue(all(torch.isfinite(torch.tensor(g)) for g in row['raw_gradient_norm'].values()))
        a,oa=self.build()
        b,ob=self.build()
        update(a,self.cfg,oa,1,'spce','cpu',2)
        update(b,self.cfg,ob,1,'spce','cpu',8)
        for k,p in a.state_dict().items():
            torch.testing.assert_close(p,b.state_dict()[k],rtol=1e-8,atol=1e-10)

    def test_ba_posterior_coverage_isolation_and_accounting(self):
        from tools.moe_sboed.v6.information_experts import broad_posterior_history, episode_counts
        repair, _ = configuration(CONFIG.with_name('collaborative_soft_ba_coverage.yaml'))
        original, _ = configuration(CONFIG)
        for key in original.keys() - {'estimators'}:
            self.assertEqual(original[key], repair[key])
        self.assertEqual(episode_counts(repair,30,20000),
                         dict(design_episodes=40_000_000,posterior_only_episodes=4_000_000,
                              episodes=44_000_000,observations=1_320_000_000))
        cfg = dict(repair, batch_size=8, credit_group=2, auxiliary_prefix_batch=12, posterior_broad_batch=4)
        a, oa = self.build()
        b, ob = self.build()
        c, oc = self.build()
        x = broad_posterior_history(c, cfg, 1, 'cpu')
        y = broad_posterior_history(c, cfg, 2, 'cpu')
        self.assertFalse(torch.equal(x['truth'], y['truth']))
        self.assertFalse(x['tokens'].requires_grad)
        row = update(a, cfg, oa, 1, 'variational_ba', 'cpu', 4)
        update(b, self.cfg, ob, 1, 'variational_ba', 'cpu', 4)
        update(c, cfg, oc, 1, 'variational_ba', 'cpu', 8)
        self.assertEqual(a.calls['posterior_only_simulator_interactions'], 16)
        self.assertEqual(row['posterior_nll'], .5*(row['posterior_broad_nll']+row['posterior_on_policy_nll']))
        different_belief = False
        for name, param in a.named_parameters():
            old = dict(b.named_parameters())[name]
            if name.startswith('belief.'):
                different_belief |= not torch.equal(param, old)
            else:
                torch.testing.assert_close(param, old, rtol=0, atol=0)
            torch.testing.assert_close(param, dict(c.named_parameters())[name], rtol=1e-8, atol=1e-10)
        self.assertTrue(different_belief)
        with self.assertRaises(ValueError):
            update(a, cfg, oa, 2, 'spce', 'cpu', 8)

    def test_joint_contrast_schedule_counts_and_sampler(self):
        from tools.moe_sboed.v6.information_experts import direct_likelihood_count, training_contrasts
        new_cfg, _ = configuration(CONFIG.with_name('collaborative_soft_t30_joint8k.yaml'))
        old_cfg, _ = configuration(CONFIG)
        for key in old_cfg.keys() - {'estimators','study_horizons'}:
            self.assertEqual(new_cfg[key], old_cfg[key])
        self.assertEqual(training_contrasts(new_cfg, 14000), 2000)
        self.assertEqual(training_contrasts(new_cfg, 14001), 8000)
        self.assertEqual(direct_likelihood_count(new_cfg,30,20000), 4_561_200_000_000)
        self.assertEqual(direct_likelihood_count(old_cfg,30,20000), 2_401_200_000_000)
        cfg = dict(self.cfg, uniform_updates=1, joint_updates=1, joint_contrasts=16)
        for uniform in (True,False):
            net, opts = self.build(uniform=uniform)
            sizes = []
            sample = net.model.prior
            def capture(shape, generator):
                if len(shape) == 2:
                    sizes.append(shape[1])
                return sample(shape,generator)
            net.model.prior = capture
            for step,expected in ((1,8),(2,16)):
                sizes.clear()
                row = update(net,cfg,opts,step,'spce','cpu',4)
                self.assertEqual(sizes,[expected]*4)
                self.assertEqual(row['training_contrasts'],expected)
            replay = net.calls['router_replay_likelihoods']
            if uniform:
                self.assertEqual(replay,0)
            else:
                self.assertGreater(replay,0)
                self.assertEqual(replay%17,0)

    def test_single_phase_learns_router_on_first_update(self):
        from tools.moe_sboed.v6.information_experts import direct_likelihood_count, training_contrasts
        cfg, base = configuration(CONFIG.with_name('collaborative_soft_t30_single_phase_8k.yaml'))
        self.assertEqual((cfg['uniform_updates'], cfg['guided_updates'], cfg['joint_updates']), (0,0,20000))
        self.assertEqual(cfg['validation_updates'],[1000,6000,14000,20000])
        self.assertEqual(cfg['validation_spce_contrasts'],2000)
        self.assertEqual([training_contrasts(cfg,s) for s in (1,14000,20000)],[8000]*3)
        self.assertEqual(direct_likelihood_count(cfg,30,20000),9_601_200_000_000)
        small=dict(cfg,batch_size=8,contrasts=16,credit_group=2,auxiliary_prefix_batch=12)
        for uniform in (False,True):
            net,opts=new(small,base,4,uniform,'cpu',CollaborativeSoft)
            before=[p.detach().clone() for p in net.router.parameters()]
            row=update(net,small,opts,1,'spce','cpu',4)
            self.assertEqual(row['phase'],'joint')
            self.assertEqual(row['training_contrasts'],16)
            changed=any(not torch.equal(a,b) for a,b in zip(before,net.router.parameters()))
            self.assertEqual(changed, not uniform)
            self.assertEqual('router' in row['raw_gradient_norm'],not uniform)
            self.assertEqual(net.calls['router_replay_likelihoods']>0, not uniform)

    def test_soft_routing_probes_and_predictive_kl(self):
        cfg,base = configuration(CONFIG.with_name('collaborative_soft_t30_predictive_routing_8k.yaml'))
        parent,_ = configuration(CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'))
        self.assertEqual(dict(parent,predictive_routing=True),cfg)
        ref,_ = new(parent,base,3,False,'cpu',CollaborativeSoft)
        net,_ = new(cfg,base,3,False,'cpu',CollaborativeSoft)
        for key,p in ref.named_parameters():
            actual=dict(net.named_parameters())[key]
            if key=='router.0.weight':
                self.assertTrue((actual[:,p.shape[1]:]==0).all())
                actual=actual[:,:p.shape[1]]
            torch.testing.assert_close(p,actual,rtol=0,atol=0)
        x=torch.randn(2,4,64,dtype=torch.double,requires_grad=True)
        nodes=torch.randn(2,5,4,dtype=torch.double,requires_grad=True)
        w=torch.randn(2,5,1,dtype=torch.double).softmax(1)
        probe=net.predictive_probe_features(x,nodes,w,[]).reshape(2,4,3)
        designs=[]; kl=[]
        for g in net.probe_weights:
            self.assertTrue((g>0).all());self.assertAlmostEqual(float(g.sum()),1)
            a=net.model.feasible(net.head((x*g[None,:,None]).flatten(1)),[])
            mu=net.model.mean(nodes,a[:,None])
            pair=(mu[:,:,None]-mu[:,None,:]).square().sum(-1)/(2*net.model.sigma**2)
            kl.append((pair*w*w.transpose(1,2)).sum((1,2)))
            designs.append(a)
        for j in range(4):
            torch.testing.assert_close(probe[:,j,:2],(designs[j+1]-designs[0])/net.model.benchmark.action_scale)
            torch.testing.assert_close(probe[:,j,2],kl[j+1].log1p()-kl[0].log1p())
        grads=torch.autograd.grad(probe.square().sum(),(x,nodes))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().max()>0 for g in grads))
        self.assertEqual(net.calls['routing_probe_predictions'],50)

    def test_soft_routing_probe_training_and_uniform_control(self):
        cfg,base=configuration(CONFIG.with_name('collaborative_soft_t30_predictive_routing_8k.yaml'))
        cfg.update(batch_size=8,credit_group=2,contrasts=16,auxiliary_prefix_batch=12)
        for uniform in (False,True):
            net,opts=new(cfg,base,4,uniform,'cpu',CollaborativeSoft)
            ref,orig=new(dict(cfg,predictive_routing=False),base,4,uniform,'cpu',CollaborativeSoft)
            for step in (1,2,3):
                row=update(net,cfg,opts,step,'spce','cpu',4)
                other=update(ref,cfg,orig,step,'spce','cpu',4)
                self.assertEqual(row['training_contrasts'],16)
                if step==1 or uniform:
                    self.assertAlmostEqual(row['spce_or_ba'],other['spce_or_ba'],places=10)
            if uniform:
                self.assertEqual(net.calls['routing_probe_predictions'],0)
                for name,p in net.named_parameters():
                    if not name.startswith('router.'):
                        torch.testing.assert_close(p,dict(ref.named_parameters())[name],rtol=0,atol=0)
            else:
                factual=3*8*5*(8+3*64)
                self.assertEqual(net.calls['routing_probe_predictions']-net.calls['routing_probe_replay_predictions'],factual)
                self.assertGreater(net.calls['routing_probe_replay_predictions'],0)
                self.assertEqual(net.calls['router_replay_likelihoods'],ref.calls['router_replay_likelihoods'])
                self.assertGreater(net.router[0].weight[:,-12:].abs().max().item(),0.)

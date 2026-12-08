import math
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from src.research.moe_sboed.v6.channel_coordination import compare_routes
from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory,prefix_scores
from tools.moe_sboed.v6.information_experts import (
    configuration,new,update,group_stages,posterior_loss,terminal_design_score)
from tools.moe_sboed.v6.staged_deployment import route_noise


class InformationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.cfg,self.base=configuration()
        self.net,_=new(self.cfg,self.base,3,False,'cpu')

    def test_architecture_and_initialization(self):
        uniform,_=new(self.cfg,self.base,3,True,'cpu')
        net=self.net
        for a,b in zip(net.parameters(),uniform.parameters()):
            self.assertTrue(torch.equal(a,b))
            self.assertNotEqual(a.data_ptr(),b.data_ptr())
        self.assertEqual(len({e.project[0].weight.data_ptr() for e in net.experts}),4)
        for e in net.experts:
            self.assertEqual(e.norm.normalized_shape,(128,))
            self.assertFalse(e.norm.elementwise_affine)
            self.assertEqual(e.norm.eps,1e-5)
        self.assertIsInstance(net.head[1],nn.SiLU)
        self.assertEqual((net.head[0].in_features,net.head[0].out_features,net.head[-1].out_features),(128,32,2))
        noise=torch.randn(8,3,dtype=torch.double)
        state=net.initial(8)
        head_inputs=[]
        hook=net.head.register_forward_pre_hook(lambda module,args:head_inputs.append(args[0]))
        action,row=net.step(state,[],0,noise,.15)
        hook.remove()
        self.assertEqual(row['features'].shape,(8,4,128))
        self.assertTrue(all(v.shape[1]>3 for v in row['responses']))
        torch.testing.assert_close(head_inputs[0],(row['g'][...,None]*row['features']).sum(1))
        torch.testing.assert_close(action,net.model.feasible(net.head(head_inputs[0]),[]))
        torch.testing.assert_close(row['features'].mean(-1),torch.zeros(8,4,dtype=torch.double))
        self.assertTrue((row['g']>0).all())
        _,fixed=uniform.step(state,[],0)
        self.assertTrue(torch.all(fixed['g']==.25))
        torch.testing.assert_close(net.basis.T@net.basis,torch.eye(3,dtype=torch.double))
        torch.testing.assert_close(net.basis@net.basis.T,torch.eye(4,dtype=torch.double)-.25)
        torch.testing.assert_close(net.router(row['inputs']),torch.zeros_like(noise))

    def test_moments_queries_and_derivatives(self):
        net=self.net
        hidden=torch.randn(5,128,dtype=torch.double)
        nodes,lw=net.belief.integration(hidden,1)
        w,mu,sd=net.belief.parameters_at(hidden)
        pts=nodes.reshape(5,8,8,4)
        torch.testing.assert_close(pts.mean(2),mu)
        delta=pts-mu[:,:,None]
        torch.testing.assert_close(delta.transpose(-2,-1)@delta/8,torch.diag_embed(sd.square()))
        mean=(w.exp()[...,None]*mu).sum(1)
        torch.testing.assert_close((lw.exp()[...,None]*nodes).sum(1),mean)
        c=nodes-mean[:,None]
        m=mu-mean[:,None]
        target=(w.exp()[:,:,None,None]*(torch.diag_embed(sd.square())+m[...,None]*m[:,:,None])).sum(1)
        torch.testing.assert_close(c.transpose(1,2)@(lw.exp()[...,None]*c),target)
        prior,pw=net.belief.integration(hidden,0)
        torch.testing.assert_close(prior.transpose(1,2)@(pw.exp()[...,None]*prior),torch.eye(4,dtype=torch.double).expand(5,4,4))
        eps=torch.randn(5,3,dtype=torch.double)
        state=net.observe(net.initial(5),torch.randn(5,3,dtype=torch.double))
        def query(h,t):
            return net.step((state[0],h),[],t,eps,.15)[1]['responses']
        original=query(hidden,1)
        changed=query(hidden+.2,1)
        self.assertTrue(all(not torch.allclose(a,b) for a,b in zip(original,changed)))
        self.assertEqual(torch.count_nonzero(query(hidden,2)[3]).item(),0)
        # Central differences through the belief, normalized directions, Fisher matrix,
        # hypothetical observation updates and adaptive follow-up designs, before clipping.
        h=hidden.requires_grad_()
        direction=torch.randn_like(h)
        for j in (2,3):
            def value(x):
                return query(x,1)[j].asinh().sum()
            analytic=(torch.autograd.grad(value(h),h)[0]*direction).sum()
            step=1e-6
            exact=(value(h+step*direction)-value(h-step*direction))/(2*step)
            torch.testing.assert_close(analytic,exact,atol=2e-5,rtol=1e-5)

    def test_replay_and_snapshot_gradients(self):
        net=self.net
        th=torch.randn(5,4,dtype=torch.double)
        eps=route_noise(198101,0,5,3,'cpu')
        path=trajectory(net,th,torch.randn(5,3,1,dtype=torch.double),eps,.15)
        neg=torch.randn(5,7,4,dtype=torch.double)
        saved=net.step
        alt=[]
        def record(*args,**kwargs):
            x,info=saved(*args,**kwargs)
            alt.append(x)
            return x,info
        net.step=record
        c=compare_routes(net,path,eps,.15,0,'spce',neg)
        self.assertFalse(c.requires_grad)
        self.assertEqual(len(alt),3)
        self.assertTrue(all(not torch.allclose(x,y) for x,y in zip(alt,path['actions'])))
        self.assertEqual(net.calls['router_replay_likelihoods'],5*8*6)
        net.step=saved
        stages=[0,1,2,0,1]
        for mode in ('spce','variational_ba'):
            contrasts=neg if mode=='spce' else None
            by_group=grouped_credit(net,path,eps,.15,stages,mode,contrasts)
            expected=torch.stack([compare_routes(net,path,eps,.15,t,mode,contrasts)[i] for i,t in enumerate(stages)])
            torch.testing.assert_close(by_group,expected,rtol=1e-10,atol=1e-10)
        net.belief.requires_grad_(False)
        for mode in ('spce','variational_ba'):
            p=trajectory(net,th,torch.randn(5,3,1,dtype=torch.double),eps,.15)
            val=prefix_scores(net,p,mode,neg)[:,-1].mean()
            grad=torch.autograd.grad(val,[p['actions'][0],*[e.command.weight for e in net.experts]])
            self.assertTrue(all(torch.isfinite(g).all() and g.abs().max()>0 for g in grad))

    def test_physical_probe_coordinates_and_fisher_matrix(self):
        net=self.net
        v=torch.tensor([[-1., 1.],[-.8,.9]],dtype=torch.double,requires_grad=True)
        probe=net.model.query_design(v,[])
        torch.testing.assert_close(probe,4*v)
        torch.testing.assert_close(torch.autograd.grad(probe.sum(),v)[0],torch.full_like(v,4))
        nodes,lw=net.belief.integration(net.initial(2)[1],0)
        cmd=torch.cat((torch.full((2,4),.5,dtype=torch.double),v),-1)
        factors=net.model.score_factors(nodes,probe,None,[])
        fisher=factors.transpose(1,2)@(lw.exp()[...,None]*factors)
        eig,vec=torch.linalg.eigh(fisher)
        expected=(vec*(eig/(1+eig))[:,None,:])@vec.transpose(1,2)
        response=net.sensitivity(nodes,lw.exp(),cmd,[])
        ix=torch.triu_indices(4,4)
        torch.testing.assert_close(response[:,:10], expected[:,ix[0],ix[1]])
        torch.testing.assert_close(response[:,10:14], expected.diagonal(dim1=1,dim2=2))

    def test_query_responses_identify_the_evaluated_designs(self):
        net = self.net
        nodes, lw = net.belief.integration(net.initial(2)[1], 0)
        mu = torch.zeros(2, 4, dtype=nodes.dtype)
        sd = torch.ones_like(mu)
        commanded = []
        original = net.model.query_design
        def capture(command, history):
            x = original(command, history)
            commanded.append(x.flatten(1))
            return x
        net.model.query_design = capture
        response = net.discrimination(nodes, lw, mu, sd, torch.rand(2, 10).to(nodes), [])
        def expected(coords, utility):
            return (coords.reshape(2, -1, 2) * (utility/(1+utility)).reshape(2,-1,1)).flatten(1)
        torch.testing.assert_close(response[:, -6:], expected(commanded.pop(), response[:,18:21]))
        response = net.sensitivity(nodes, lw.exp(), torch.rand(2, 6).to(nodes), [])
        torch.testing.assert_close(response[:, -2:], expected(commanded.pop(), response[:,10:14].sum(1)))
        command = torch.rand(2, 8).to(nodes)
        response = net.opportunity(nodes, lw, mu, sd, command, [], 0)
        gains = response[:,:6].reshape(2,2,3) @ nodes.new_tensor([1/6,2/3,1/6])
        torch.testing.assert_close(response[:, 24:28], expected(commanded[0], gains))
        torch.testing.assert_close(response[:, 28:], expected(commanded[1], response[:,12:24]))
        # With no predictive dependence on theta, every added location signal vanishes.
        net.model.predictions = lambda nodes, x, history: x.new_zeros(len(x), x.shape[1], nodes.shape[1])
        net.model.score_factors = lambda nodes, x, axes, history: torch.zeros_like(nodes)
        flat = [net.discrimination(nodes,lw,mu,sd,torch.rand(2,10).to(nodes),[])[:,-6:],
                net.sensitivity(nodes,lw.exp(),torch.rand(2,6).to(nodes),[])[:,-2:],
                net.opportunity(nodes,lw,mu,sd,command,[],0)[:,24:]]
        for value in flat:
            torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-12, rtol=0)
        terminal = net.opportunity(nodes, lw, mu, sd, command, [], net.horizon-1)
        torch.testing.assert_close(terminal, torch.zeros_like(response))

    def test_balanced_stage_coverage(self):
        for horizon in (1, 3, 15, 30):
            for groups in (0, 1, 20, 67):
                for seed in (0, 57, 101):
                    stages = group_stages(seed, horizon, groups)
                    self.assertEqual(len(stages), groups)
                    counts = [stages.count(t) for t in range(horizon)]
                    self.assertLessEqual(max(counts)-min(counts), 1)
                    self.assertTrue(all(0 <= t < horizon for t in stages))

    def test_belief_accumulates_the_complete_static_history(self):
        net = self.net
        tokens = torch.randn(4,30,3,dtype=torch.double,requires_grad=True)
        sequence, _ = net.belief.encoder(tokens)
        state = net.initial(4)
        for t in range(30):
            state = net.observe(state,tokens[:,t])
            torch.testing.assert_close(sequence[:,t],state[1])
        shuffled,_ = net.belief.encoder(tokens[:,torch.randperm(30)])
        torch.testing.assert_close(sequence[:,-1],shuffled[:,-1],rtol=1e-12,atol=1e-12)
        self.assertTrue(torch.allclose(sequence[:,-1,-1].expm1(),tokens.new_full((4,),30)))
        theta = torch.randn(4,4,dtype=torch.double,requires_grad=True)
        terminal = net.belief.log_density(sequence[:,-1],theta).sum()
        sensitivity = torch.autograd.grad(terminal,tokens)[0].abs().sum(-1)
        self.assertTrue((sensitivity>0).all())
        fit = posterior_loss(net,dict(tokens=tokens,truth=theta))
        ll = net.belief.log_density(sequence,theta[:,None])
        weights = torch.arange(1,31,dtype=tokens.dtype)/465
        torch.testing.assert_close(fit,-(ll*weights).sum(1).mean())
        fit.backward()
        self.assertIsNone(tokens.grad)
        self.assertIsNone(theta.grad)

    def test_specialist_queries_at_initialization(self):
        net = self.net
        mu = torch.tensor([[1.,-1.,1.,-1.]],dtype=torch.double)
        context = mu.new_zeros(1,net.experts[0].command.in_features)
        commands = [e.query(context)[0] for e in net.experts]
        planned = net.anchored_commands(commands,mu)
        receipt = net.initialization_receipt
        # The recorded physical optima must actually reach the command biases.
        prior_mu = torch.zeros_like(mu)
        at_prior = net.anchored_commands(commands,prior_mu)
        candidates = mu.new_tensor(receipt['physical_query_candidates'])
        for cmd,ids in ((at_prior[1][:,4:],receipt['discrimination_ids']),
                        (at_prior[2][:,-2:],[receipt['fisher_id']]),
                        (at_prior[3],receipt['first_ids']+receipt['followup_ids'])):
            physical = net.model.query_design(cmd.reshape(1,-1,2),[])[0]
            torch.testing.assert_close(physical,candidates[ids],rtol=1e-6,atol=1e-6)
        self.assertFalse(torch.allclose(at_prior[1],planned[1]))
        self.assertTrue(all((q.abs()<=1).all() for q in planned))
        self.assertEqual(net.calls['initial_prediction_queries'],len(candidates)*8)
        self.assertEqual(net.calls['initial_fisher_node_queries'],len(candidates)*8)
        self.assertEqual(net.calls['initial_gaussian_likelihood_terms'],len(candidates)*8*9*8)
        # Joint covariance emphasizes the uncertain direction, even at initialization.
        eye = torch.eye(4,dtype=mu.dtype)
        nodes = torch.cat((2*eye,-2*eye))[None] * mu.new_tensor([4.,1.,1.,1.])
        weights = mu.new_full((1,8),1/8)
        sd = mu.new_tensor([[4.,1.,1.,1.]])
        center = torch.zeros_like(mu)
        parts = (mu.new_zeros(1,1),center[:,None],sd[:,None])
        response = net.geometry(nodes,weights,center,sd,parts,torch.ones_like(mu))
        direction = response[:,40:44]
        self.assertGreater(direction[0,0].item(),10*direction[0,1].item())

    def test_discrimination_sees_cross_probe_dependence_before_training(self):
        net = self.net
        nodes = torch.eye(4,dtype=torch.double)[None]
        lw = nodes.new_full((1,4),-math.log(4))
        mu = nodes.mean(1)
        sd = nodes.std(1,unbiased=False)
        command = nodes.new_zeros(1,10)
        a = nodes.new_tensor([-1,-1,1,1])
        b = nodes.new_tensor([-1,1,-1,1])
        def response(second):
            net.model.predictions = lambda n,x,h: torch.stack((a,second,b))[None]
            return net.discrimination(nodes,lw,mu,sd,command,[])
        duplicate = response(a)
        independent = response(b)
        reversed_probe = response(-a)
        coefficient = 1/(1+net.model.noise_variance([]))
        for packet,expected in ((duplicate,coefficient),(independent,0),(reversed_probe,-coefficient)):
            self.assertAlmostEqual(packet[0,-9].item(),expected,places=12)
            torch.testing.assert_close(packet[:,:-9],duplicate[:,:-9])
            torch.testing.assert_close(packet[:,-6:],duplicate[:,-6:])
        self.assertEqual(net.calls['discrimination_predictions'],36)
        gain = nodes.new_ones(1,128)
        self.assertFalse(torch.allclose(net.experts[1](duplicate,gain),
                                       net.experts[1](independent,gain)))

    def test_sensitivity_tracks_remaining_variance_for_equal_likelihood_slopes(self):
        net = self.net
        for d in (4,10):
            # Constant linear likelihood score, with unit Fisher in direction e_1.
            net.model.latent_dim = d
            net.rank = min(d,4)
            eye = torch.eye(d,dtype=torch.double)
            def factors(nodes,design,axes,history):
                g = eye[0].expand_as(nodes)
                return g if axes is None else g @ axes.transpose(-1,-2)
            net.model.score_factors = factors
            raw = eye[0] if d==4 else eye[:4].flatten()
            command = torch.cat((raw,eye.new_zeros(2)))[None]
            weights = eye.new_full((1,2*d),1/(2*d))
            def query(scale):
                nodes = (torch.cat((eye,-eye))*math.sqrt(d)*scale)[None]
                return net.sensitivity(nodes,weights,command,[])
            broad, tight, collapsed = [query(scale) for scale in (1.,.1,0.)]
            for packet,expected in ((broad,.5),(tight,.01/1.01),(collapsed,0)):
                self.assertAlmostEqual(packet[0,-3].item(),expected,places=10)
                torch.testing.assert_close(packet[:,:-3],broad[:,:-3])
        self.assertEqual(net.calls['fisher_node_queries'],3*(8+20))

    def test_linear_channel_prior_geometry_and_d_optimality(self):
        from src.research.moe_sboed.v6.prior_query_initialization import initialize_queries
        from types import SimpleNamespace
        n = torch.eye(2,dtype=torch.double)
        nodes = torch.cat((n,-n))*math.sqrt(2)*n.new_tensor([2,1])
        belief = SimpleNamespace(prior_nodes=nodes,prior_logw=n.new_full((4,),-math.log(4)))
        model = SimpleNamespace(design_dim=2,noise_variance=lambda h:1.,
            query_design=lambda x,h:x, predictions=lambda th,x,h:x@th.transpose(1,2),
            score_factors=lambda th,x,axes,h:x[:,None].expand_as(th))
        settings, rec, _ = initialize_queries(model,belief,2)
        torch.testing.assert_close(settings[0].abs(),n.new_tensor([.5,0]))
        x = n.new_tensor(rec['physical_query_candidates'])
        covariance = n.new_tensor([[4.,0],[0,1.]])
        expected = .5*torch.log1p(((x@covariance)*x).sum(-1))
        self.assertAlmostEqual(float(expected.max()),rec['best_fisher_proxy_nats'],places=12)
        self.assertEqual(float(expected[rec['fisher_id']]),float(expected.max()))
        chosen = rec['discrimination_ids']
        self.assertEqual(len(set(chosen)),3)
        from itertools import combinations
        def volume(ids):
            m = x[list(ids)]
            return .5*torch.linalg.slogdet(torch.eye(3,dtype=x.dtype)+m@covariance@m.T).logabsdet
        reference = max(volume([chosen[0],a,b]) for a,b in combinations(
            [i for i in range(len(x)) if i!=chosen[0]],2))
        torch.testing.assert_close(volume(chosen),reference)

    def test_conditional_followup_depends_on_observation(self):
        from src.research.moe_sboed.v6.prior_query_initialization import two_step_queries
        # Probe zero identifies the region. Each region has its own informative follow-up.
        pred = torch.tensor([[-1,-1,1,1],[-1,1,0,0],[0,0,-1,1],[0,0,0,0]],dtype=torch.double)
        weights = pred.new_full((4,),.25)
        _,_,immediate,value,_ = two_step_queries(pred,weights,.0025)
        self.assertAlmostEqual(float(immediate[3]),0.,places=12)
        self.assertAlmostEqual(float(immediate[0]),math.log(2),places=10)
        self.assertAlmostEqual(float(value[0]),2*math.log(2),places=10)
        # Using one follow-up chosen before seeing the first outcome gains only half a bit.
        self.assertGreater(float(value[0]),1.5*math.log(2)+.3)

    def test_terminal_score_and_saturated_derivative(self):
        net = self.net
        truth = torch.randn(4,4,dtype=torch.double)
        neg = torch.randn(4,7,4,dtype=torch.double)
        path = trajectory(net,truth,torch.randn(4,3,1,dtype=torch.double),
                          torch.randn(4,3,3,dtype=torch.double),.15)
        old = prefix_scores(net,path,'spce',neg)[:,-1]
        stable = terminal_design_score(net,path,'spce',neg)
        torch.testing.assert_close(stable,old)
        for param in (net.head[0].weight,net.experts[2].command.weight):
            g,h = [torch.autograd.grad(s.sum(),param,retain_graph=True)[0] for s in (old,stable)]
            torch.testing.assert_close(g,h,rtol=1e-8,atol=1e-10)
        # A two-likelihood example with true log likelihood 55, negative 0.
        x = torch.tensor([[55.]],dtype=torch.double,requires_grad=True)
        fake = SimpleNamespace(model=SimpleNamespace(mean=lambda theta,design: theta*design,
            benchmark=SimpleNamespace(log_likelihood=lambda y,mean:mean.squeeze(-1))))
        p = dict(truth=torch.ones_like(x),actions=[x],observations=[x.detach()])
        val = terminal_design_score(fake,p,'spce',torch.zeros(1,1,1,dtype=x.dtype))
        grad = torch.autograd.grad(val.sum(),x)[0]
        torch.testing.assert_close(grad,torch.sigmoid(-x.detach()),rtol=1e-12,atol=0)

    def test_training_schedules(self):
        c=self.cfg
        self.assertEqual((c['uniform_updates'],c['joint_updates'],c['batch_size'],c['contrasts'],c['max_allocation_seconds']),
                         (14000,6000,2000,2000,14400))
        self.assertGreater(len(set(group_stages(101,30,20))),1)
        c=dict(c,batch_size=8,contrasts=7,credit_group=2,uniform_updates=1,joint_updates=2)
        for mode in ('spce','variational_ba'):
            for uniform in (True,False):
                net,opts=new(c,self.base,3,uniform,'cpu')
                start=[p.clone() for p in net.router.parameters()]
                for u in (1,2):
                    r=update(net,c,opts,u,mode,'cpu',4)
                    self.assertTrue(all(math.isfinite(x) for x in r['raw_gradient_norm'].values()))
                    self.assertEqual('router' in r['raw_gradient_norm'],not uniform and u==2)
                    key = 'terminal_true_particle_mass_above_99pct_fraction'
                    self.assertEqual(key in r, mode == 'spce')
                    if mode == 'spce':
                        self.assertTrue(0 <= r[key] <= 1)
                self.assertEqual(any(not torch.equal(a,b) for a,b in zip(start,net.router.parameters())),not uniform)

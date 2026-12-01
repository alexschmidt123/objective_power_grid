import unittest
import torch
import yaml
from pathlib import Path
from tools.moe_sboed.v6.staged_training import new,update,phase_at,count_updates,development
from tools.moe_sboed.v6.staged_deployment import route_noise
from src.research.moe_sboed.v6.staged_information import CubatureBelief,offsets
from src.research.moe_sboed.v6.information_training import trajectory,prefix_scores

class StagedTests(unittest.TestCase):
    def setUp(self):
        self.c=yaml.safe_load(Path('configs/moe_sboed/v6/staged_information.yaml').read_text())
        self.b=yaml.safe_load(Path(self.c['training_lock']).read_text());torch.set_num_threads(2)
    def test_cubature(self):
        class Model:
            design_dim=2;obs_dim=1
            def prior_cubature(self):
                x=offsets(self.latent_dim);return x,x.new_full((len(x),),1/len(x))
        for dim in (1,4,9):
            model=Model();model.latent_dim=dim
            b=CubatureBelief(model,8,8).double();h=torch.randn(5,8,dtype=torch.double)
            l,m,s=b.parameters_at(h);w=l.exp();x,p=b.quadrature(h,2)
            loc=x.reshape(5,8,2*dim,dim);torch.testing.assert_close(loc.mean(2),m)
            diff=loc-m[:,:,None];torch.testing.assert_close(diff.transpose(-1,-2)@diff/(2*dim),torch.diag_embed(s.square()))
            mu=(w[:,:,None]*m).sum(1);center=m-mu[:,None]
            expected=(w[:,:,None,None]*(torch.diag_embed(s.square())+center.unsqueeze(-1)*center.unsqueeze(-2))).sum(1)
            xc=x-mu[:,None];torch.testing.assert_close((x*p[:,:,None]).sum(1),mu)
            torch.testing.assert_close(xc.transpose(1,2)@(p[:,:,None]*xc),expected)
            torch.testing.assert_close(b.eps.T@b.eps/(2*dim),torch.eye(dim,dtype=torch.double))
    def test_gradients_and_neutral_entry(self):
        c=self.c.copy();c.update(posterior_only=1,provisional=1,expert_preparation=2,joint=2,contrasts=16)
        for mode in ('spce','variational_ba'):
            for uniform in (True,False):
                m,opts=new(c,self.b,4,uniform,'cpu')
                for u in range(1,7):
                    row=update(m,c,mode,u,opts,'cpu',batch=10,micro=5)
                    self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in row['raw_norm'].values()))
                    if u==2:
                        th=torch.randn(5,4,dtype=torch.double);n=torch.randn(5,4,1,dtype=torch.double)
                        x=trajectory(m,th,n)['actions'];m.phase='expert'
                        y=trajectory(m,th,n)['actions'];torch.testing.assert_close(torch.stack(x),torch.stack(y))
                self.assertEqual('router' in row['raw_norm'],not uniform)
                if not uniform:self.assertGreater(row['raw_norm']['router'],0)
                for e in m.experts:self.assertGreater(sum(float(x.grad.norm()) for x in e.parameters() if x.grad is not None),0)
                result=development(m,dict(c,validation_cases=16),mode)
                self.assertEqual(len(result['common']['log_density']),4)
    def test_small_directions_reweight_and_fisher(self):
        m,_=new(self.c,self.b,3,False,'cpu')
        v=torch.zeros(1,4,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(m.direction,(v,)))
        q=torch.zeros(1,1,2,dtype=torch.double,requires_grad=True)
        th=torch.full((1,8,4),.001,dtype=torch.double,requires_grad=True)
        self.assertTrue(torch.autograd.gradcheck(m.model.jacobian,(th,q),rtol=.005))
        with torch.no_grad():m.command[-1].weight.zero_();m.command[-1].bias.zero_();m.fusion[-1].weight.normal_(0,.01)
        truth=torch.randn(4,4,dtype=torch.double);noise=torch.randn(4,3,1,dtype=torch.double)
        path=trajectory(m,truth,noise,route_noise(17,0,4,3,'cpu'),.15)
        scores=prefix_scores(m,path,'variational_ba')
        scores[:,-1].mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertTrue(all((x.abs()<=4).all() for x in path['actions']))
    def test_closed_loop_design_derivative(self):
        m,_=new(self.c,self.b,4,False,'cpu')
        m.belief.requires_grad_(False)
        m.router.requires_grad_(False)
        with torch.no_grad():
            m.fusion[-1].weight.normal_(0,.01)
        rng=torch.Generator().manual_seed(7704)
        truth=m.model.prior((6,),rng)
        eps=route_noise(553,0,6,4,'cpu')
        noise=torch.randn(6,4,1,generator=rng,dtype=torch.float64)
        particles=m.model.prior((6,32),rng)
        bias=m.provisional[-1].bias
        for mode in ('spce','variational_ba'):
            def value():
                p=trajectory(m,truth,noise,eps,.15)
                return prefix_scores(m,p,mode,particles)[:,-1].mean()
            analytic=torch.autograd.grad(value(),bias)[0][0]
            with torch.no_grad():
                original=bias[0].clone()
                delta=1e-6
                bias[0]=original+delta
                high=value()
                bias[0]=original-delta
                low=value()
                bias[0]=original
            torch.testing.assert_close(analytic,(high-low)/(2*delta),rtol=2e-4,atol=2e-6)
            self.assertTrue(all(p.grad is None for p in m.belief.parameters()))

    def test_concentrated_belief_and_log_weights(self):
        m,_=new(self.c,self.b,4,False,'cpu')
        with torch.no_grad():
            b=m.belief.density[-1].bias.view(8,9)
            b[:,0].fill_(-500)
            b[0,0]=500
            b[:,5:].fill_(-100)
            m.fusion[-1].weight.normal_(0,.01)
        truth=torch.randn(6,4,dtype=torch.double)
        noise=torch.randn(6,4,1,dtype=torch.double)
        p=trajectory(m,truth,noise,route_noise(41,0,6,4,'cpu'),.15)
        score=prefix_scores(m,p,'variational_ba')[:,-1].mean()
        score.backward()
        for param in m.parameters():
            if param.grad is not None:self.assertTrue(torch.isfinite(param.grad).all())
        lw,_,sd=m.belief.parameters_at(p['belief_states'])
        self.assertTrue((lw.min()<-900).item())
        self.assertGreaterEqual(float(sd.min()),.02)

    def test_noise_and_budget(self):
        e=route_noise(19,0,9,15,'cpu')
        torch.testing.assert_close(e[3:6],route_noise(19,3,3,15,'cpu'),rtol=0,atol=0)
        r=count_updates(self.c,30,'variational_ba',False,20000)
        self.assertEqual((r['fresh_training_episodes'],r['design_updates'],r['router_updates'],r['contrastive_likelihoods']),(40000000,19000,10000,0))
        self.assertEqual([phase_at(i,self.c)[0] for i in (1000,6000,10000,20000)],['posterior','provisional','expert','joint'])
if __name__=='__main__':unittest.main()

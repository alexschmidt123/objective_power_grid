"""Independent staged commander, cubature belief, four query packets and soft coordinator."""
import math
import torch
from torch import nn
from src.research.policies import mlp
from .information_router import Belief, weighted_mean, predictive_variance

def offsets(dim):
    eye=torch.eye(dim,dtype=torch.float64)*math.sqrt(dim)
    return torch.cat((eye,-eye))

class CubatureBelief(Belief):
    def __init__(self, model, width, components):
        nn.Module.__init__(self)
        d=self.dim=model.latent_dim
        self.components=components
        self.encoder=nn.GRU(model.design_dim+model.obs_dim,width,batch_first=True)
        self.density=nn.Sequential(nn.Linear(width,width),nn.Tanh(),nn.Linear(width,components*(1+2*d)))
        self.register_buffer('eps',offsets(d))
        # The location adapter has a standard normal prior. Other benchmark adapters
        # supply their own finite prior rule instead of assuming Gaussian physics.
        if hasattr(model,'prior_cubature'):
            points,weights=model.prior_cubature()
        else:
            from .information_router import LocationModel
            if not isinstance(model,LocationModel):raise ValueError('A prior cubature rule is required')
            points=offsets(d)
            weights=points.new_full((2*d,),1/(2*d))
        self.register_buffer('prior_nodes',points)
        self.register_buffer('prior_logw',weights.log())

    def integration(self,hidden,t):
        if t==0:return self.prior_nodes.expand(len(hidden),-1,-1),self.prior_logw.expand(len(hidden),-1)
        lw,mu,sd=self.parameters_at(hidden)
        pts=mu.unsqueeze(-2)+sd.unsqueeze(-2)*self.eps
        logmass=(lw.unsqueeze(-1)-math.log(len(self.eps))).expand_as(pts[...,0])
        return pts.flatten(1,2),logmass.flatten(1,2)

    def quadrature(self,hidden,stage):
        pts,lw=self.integration(hidden,stage)
        return pts,lw.exp()

class Packet(nn.Module):
    def __init__(self,hidden,legacy,response,width):
        super().__init__()
        self.legacy=mlp(hidden+legacy,width,width)
        self.response=mlp(response,width,width)

    def forward(self,z,x,r):
        return torch.cat((self.legacy(torch.cat((z,x.asinh()),-1)),self.response(r.asinh())),-1)

class StagedInformation(nn.Module):
    def __init__(self,model,horizon,uniform,cfg):
        super().__init__()
        self.model,self.horizon,self.uniform=model,horizon,uniform
        h,p,k=cfg['history_width'],cfg['posterior_width'],cfg['expert_width']
        a,d,o=model.design_dim,model.latent_dim,model.obs_dim
        self.width=h
        self.ridge=cfg['direction_scale']
        self.encoder=nn.Sequential(nn.Linear(a+o,256),nn.ReLU(),nn.Linear(256,h))
        self.context=nn.Sequential(nn.Linear(h+1,h),nn.Tanh())
        self.belief=CubatureBelief(model,p,cfg['components'])
        self.provisional=nn.Sequential(nn.Linear(h,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,a))
        self.query_sizes=(d,d+a,d+a,3*a)
        self.command=mlp(h+2*d+a,64,sum(self.query_sizes))
        self.experts=nn.ModuleList([Packet(h,2*d,3,k),Packet(h,3*o,12*o,k),
                                    Packet(h,d*(d+1)//2,2*o,k),Packet(h,6*o,9*o+3,k)])
        self.router=mlp(h+2*d+sum(self.query_sizes)+8*k+1,64,3)
        self.fusion=nn.Sequential(nn.Linear(h+a+8*k,128),nn.ReLU(),nn.Linear(128,a))
        nn.init.zeros_(self.router[-1].weight);nn.init.zeros_(self.router[-1].bias)
        nn.init.zeros_(self.fusion[-1].weight);nn.init.zeros_(self.fusion[-1].bias)
        self.router.requires_grad_(not uniform)
        self.phase='joint'

    def initial(self,batch):
        return (self.context[0].weight.new_zeros(batch,self.width),
                self.belief.density[0].weight.new_zeros(batch,self.belief.encoder.hidden_size))

    def observe(self,state,token):
        h,b=state
        _,bn=self.belief.encoder(token[:,None],b[None].contiguous())
        return h+self.encoder(token),bn[0]

    def direction(self,x):
        return x/(x.square().sum(-1,keepdim=True)+self.ridge**2).sqrt()

    def step(self,state,history,t,eps=None,sigma=0.,intervention=None,force_uniform=False):
        m=self.model; a,d=m.design_dim,m.latent_dim
        hist,bh=state
        rem=hist.new_full((len(hist),1),(self.horizon-t)/self.horizon)
        z=self.context(torch.cat((hist/math.sqrt(max(1,t)),rem),-1))
        base=self.provisional(z); action=m.feasible(base,history)
        if self.phase=='provisional':return action,{}
        nodes,lw=self.belief.integration(bh,t)
        w=lw.exp(); mu=weighted_mean(nodes,w); center=nodes-mu[:,None]
        var=weighted_mean(center.square(),w)
        sd=(var+1e-12).sqrt()
        zb=torch.cat((z,mu,sd),-1)
        cmds=self.command(torch.cat((zb,action),-1)).tanh()
        c1,c2,c3,c4=cmds.split(self.query_sizes,-1)
        geom=self.direction(c1)
        proj=(center*geom[:,None]).sum(-1)
        v=(w*proj.square()).sum(-1)
        # Skew is undefined for vanishing variance; ridge is a squared length
        # in prior-standardized units, before taking the third power.
        skew=(w*proj.pow(3)).sum(-1)/(v+self.ridge**2).pow(1.5)
        tilt=(center/(sd[:,None]+1e-8)*geom[:,None]).sum(-1)/math.sqrt(d)
        gw=(lw+tilt).softmax(-1)
        gx=torch.cat((weighted_mean(nodes,gw),predictive_variance(nodes,gw)),-1)
        gr=torch.stack(((mu*geom).sum(-1),v,skew),-1)
        hyp,shift=c2.split((d,a),-1)
        skew_h=((center/sd[:,None])*hyp[:,None]).sum(-1)/math.sqrt(d)
        plus,minus=(lw+skew_h).softmax(-1),(lw-skew_h).softmax(-1)
        def probes(direction):
            return torch.stack((action,m.feasible(base+direction,history),
                                m.feasible(base-direction,history)),1)
        pred=m.mean(nodes[:,None],probes(shift)[:,:,None])
        gp=weighted_mean(pred,plus[:,None])-weighted_mean(pred,minus[:,None])
        vp=predictive_variance(pred,plus[:,None]);vm=predictive_variance(pred,minus[:,None])
        dx=weighted_mean(pred,w[:,None]).flatten(1)
        dr=torch.cat((gp/m.sigma,vp/m.sigma**2,vm/m.sigma**2,
                      (vp+vm+gp.square())/(2*m.sigma**2)),-1).flatten(1)
        vec,dis=c3.split((d,a),-1)
        q=m.feasible(base+dis,history)[:,None]
        # The location adapter supplies an analytic vector Jacobian; generalized
        # adapters can use the directional primitive for each latent direction.
        if hasattr(m,'jacobian'):
            jac=m.jacobian(nodes,q)
        else:
            eye=torch.eye(d,device=z.device,dtype=z.dtype)
            jac=torch.stack([m.directional(nodes,q,u) for u in eye],-1)
        jac=jac/m.sigma
        fisher=torch.einsum('bn,bnod,bnof->bdf',w,jac,jac)
        tri=torch.triu_indices(d,d,device=z.device)
        sx=fisher[:,tri[0],tri[1]]
        directional=(jac*self.direction(vec*sd)[:,None,None]).sum(-1)
        sr=torch.cat((weighted_mean(directional,w),weighted_mean(directional.square(),w)),-1)
        f1,f2,f3=c4.split(a,-1)
        if t+1==self.horizon:
            fx=z.new_zeros(len(z),6*m.obs_dim);fr=z.new_zeros(len(z),9*m.obs_dim+3)
        else:
            first=m.mean(nodes[:,None],probes(f1)[:,:,None])
            fm=weighted_mean(first,w[:,None])
            fv=predictive_variance(first,w[:,None])
            fx=torch.cat((fm,fv),-1).flatten(1)
            if m.obs_dim!=1:raise ValueError('Prospective outcome cubature requires scalar observation for this adapter')
            dev=(fv+m.sigma**2).sqrt()
            shifts=z.new_tensor([-math.sqrt(3),0,math.sqrt(3)])
            obs=fm[:,:,None]+dev[:,:,None]*shifts[None,None,:,None]
            loglike=-.5*((obs[:,:,:,None]-first[:,:,None])/m.sigma).square().sum(-1)
            post=(lw[:,None,None]+loglike).log_softmax(-1)
            prob=post.exp()
            follow=torch.stack((action,m.feasible(base+f2,history),m.feasible(base+f3,history)),1)
            signals=m.mean(nodes[:,None],follow[:,:,None])
            mean=torch.einsum('bcsn,bpno->bcspo',prob,signals)
            var2=(prob[:,:,:,None,:,None]*(signals[:,None,None]-mean.unsqueeze(-2)).square()).sum(-2)
            scenario=z.new_tensor([1/6,2/3,1/6])
            opportunity=(torch.log1p(var2.clamp_min(0)/m.sigma**2)*scenario[None,None,:,None,None]).sum(2)
            gain=((prob*(post-lw[:,None,None])).sum(-1)*scenario).sum(2)
            fr=torch.cat((opportunity.flatten(1),gain),-1)*((self.horizon-t-1)/max(1,self.horizon-1))
        features=torch.stack([expert(z,x,r) for expert,x,r in zip(self.experts,(gx,dx,sx,fx),(gr,dr,sr,fr))],1)
        inputs=torch.cat((zb,cmds,features.flatten(1),rem),-1)
        logits=None
        if self.uniform or self.phase=='expert' or force_uniform:
            g=z.new_full((len(z),4),.25)
        else:
            if eps is None or sigma<=0:raise ValueError('Staged learned deployment requires explicit routing noise')
            logits=self.router(inputs)+sigma*eps
            g=torch.cat((logits,torch.zeros_like(logits[:,:1])),-1).softmax(-1)
        if intervention:g=intervention(g)
        slots=g.unsqueeze(-1)*features
        residual=self.fusion(torch.cat((z,action,slots.flatten(1)),-1))
        return m.feasible(base+residual,history),dict(inputs=inputs,g=g,v=logits,slots=slots,features=features)

    def design_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith(('belief.','router.'))]

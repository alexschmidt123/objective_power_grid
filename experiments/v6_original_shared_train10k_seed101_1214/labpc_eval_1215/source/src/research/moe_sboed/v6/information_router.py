"""Independent commander, belief queries and logistic-normal coordination."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.research.policies import mlp
from src.research.benchmarks import LocationFinding


class LocationModel:
    """Adapter for the original static location likelihood and design bounds."""
    def __init__(self, config):
        self.benchmark = LocationFinding(config)
        b = self.benchmark
        self.latent_dim, self.design_dim, self.obs_dim = b.param_dim, b.action_dim, b.obs_dim
        self.sigma = b.sigma

    def mean(self, theta, action):
        return self.benchmark.propagate(theta, None, action)[0]

    def feasible(self, logits, history):
        return self.benchmark.feasible(logits, history, None)

    def token(self, action, observation):
        return torch.cat((self.benchmark.encode_action(action), observation/self.benchmark.obs_scale), -1)

    def prior(self, shape, generator):
        with torch.device(generator.device):
            return self.benchmark.sample(shape, generator)

    def log_prior(self, theta):
        return self.benchmark.log_prior_z(theta)

    def directional(self, theta, action, direction):
        # Exact derivative of the original log-signal mean, including mixed
        # derivatives through candidate location, belief nodes and direction.
        delta = theta.unflatten(-1, (-1, 2)) - action.unsqueeze(-2)
        inv = (delta.square().sum(-1) + 1e-4).reciprocal()
        dot = (delta * direction.unflatten(-1, (-1, 2))).sum(-1)
        return (-2 * (dot * inv.square()).sum(-1) / (.1 + inv.sum(-1))).unsqueeze(-1)


class Belief(nn.Module):
    """Separate recurrent density encoder with a mixture of diagonal Gaussians."""
    def __init__(self, token_dim, dim, width, components, nodes, model):
        super().__init__()
        self.dim, self.components = dim, components
        self.encoder = nn.GRU(token_dim, width, batch_first=True)
        self.density = nn.Linear(width, components*(1+2*dim))
        rng = torch.Generator(device='cpu').manual_seed(70221)
        # Antithetic reparameterized nodes. These approximate predictive integrals.
        eps = torch.randn(nodes//2, dim, generator=rng, device='cpu', dtype=torch.float64)
        self.register_buffer('eps', torch.cat((eps,-eps)))
        self.register_buffer('prior_nodes', model.prior((nodes*components,), rng))

    def parameters_at(self, hidden):
        raw = self.density(hidden).unflatten(-1, (self.components, 1+2*self.dim))
        logit, mean, raw_scale = raw.split((1,self.dim,self.dim), -1)
        return logit.squeeze(-1).log_softmax(-1), mean, .02+F.softplus(raw_scale)

    def log_density(self, hidden, theta):
        logw, mean, scale = self.parameters_at(hidden)
        z = (theta.unsqueeze(-2)-mean)/scale
        logn = (-.5*z.square()-scale.log()-.5*math.log(2*math.pi)).sum(-1)
        return (logw+logn).logsumexp(-1)

    def quadrature(self, hidden, stage):
        if stage == 0:
            nodes = self.prior_nodes.expand(len(hidden), -1, -1)
            return nodes, hidden.new_full(nodes.shape[:2], 1/nodes.shape[1])
        logw, mean, scale = self.parameters_at(hidden)
        nodes = mean.unsqueeze(-2) + scale.unsqueeze(-2)*self.eps
        mass = (logw.exp().unsqueeze(-1)/len(self.eps)).expand_as(nodes[...,0])
        return nodes.flatten(1,2), mass.flatten(1,2)


def weighted_mean(x, w):
    return (x*w.unsqueeze(-1)).sum(-2)


def predictive_variance(x, w):
    return weighted_mean((x-weighted_mean(x,w).unsqueeze(-2)).square(), w)


class Expert(nn.Module):
    def __init__(self, width, response_dim):
        super().__init__()
        self.net = mlp(width+response_dim, 64, width)

    def forward(self, z, response):
        return self.net(torch.cat((z, response.asinh()), -1))


class InformationRouter(nn.Module):
    def __init__(self, model, horizon, uniform, width=32, components=4, nodes=4):
        super().__init__()
        self.model, self.horizon, self.uniform = model, horizon, uniform
        d, a, o = model.latent_dim, model.design_dim, model.obs_dim
        self.width = width
        self.encoder = nn.GRUCell(a+o, width)
        self.context = nn.Linear(width+1,width)
        self.belief = Belief(a+o, d, width, components, nodes, model)
        self.provisional = nn.Linear(width+2*d,a)
        self.query_sizes = (d, d+a, d+a, 3*a)
        self.command = mlp(width+2*d+a,64,sum(self.query_sizes))
        self.experts = nn.ModuleList(Expert(width,n) for n in (3,2*o,2*o,2*o))
        count = len(self.experts)
        self.fusion = mlp(width+a+count*width,64,a)
        router_inputs = width+2*d+sum(self.query_sizes)+count*width+1
        self.router = mlp(router_inputs,32,count-1)
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.router.requires_grad_(not uniform)

    def initial(self, batch):
        state = self.context.weight.new_zeros(batch,self.width)
        return state, torch.zeros_like(state)

    def observe(self, state, token):
        h, b = state
        _, bh = self.belief.encoder(token[:,None],b[None].contiguous())
        return self.encoder(token,h), bh[0]

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        model = self.model
        h, bh = state
        remaining = h.new_full((len(h),1),(self.horizon-t)/self.horizon)
        z = self.context(torch.cat((h,remaining),-1)).tanh()
        nodes, w = self.belief.quadrature(bh,t)
        mu = weighted_mean(nodes,w)
        centered = nodes - mu[:,None]
        sd = (weighted_mean(centered.square(),w)+1e-8).sqrt()
        zb = torch.cat((z,mu,sd),-1)
        base = self.provisional(zb)
        base_action = model.feasible(base,history)
        commands = self.command(torch.cat((zb,base_action),-1)).tanh()
        geom, discr, sens, future = commands.split(self.query_sizes,-1)
        a, d = model.design_dim, model.latent_dim
        project = (centered*F.normalize(geom,dim=-1)[:,None]).sum(-1)
        second = (w*project.square()).sum(-1)
        geometry = torch.stack(((mu*geom).sum(-1),second,
                     (w*project.pow(3)).sum(-1)/(second+1e-6).pow(1.5)), -1)
        tilt, shift = discr.split((d,a),-1)
        separation = ((centered/(sd[:,None]+1e-5))*tilt[:,None]).sum(-1)/math.sqrt(d)
        wp = (w.log()+separation).softmax(-1)
        wm = (w.log()-separation).softmax(-1)
        first = model.feasible(base+shift,history)
        pred = model.mean(nodes,first[:,None])
        gap = weighted_mean(pred,wp)-weighted_mean(pred,wm)
        # E[KL] of two independent tilted hypotheses for isotropic Gaussian noise.
        kl = (predictive_variance(pred,wp)+predictive_variance(pred,wm)+gap.square())/(2*model.sigma**2)
        discrimination = torch.cat((gap,kl),-1)
        direction, shift = sens.split((d,a),-1)
        dx = F.normalize(direction*sd,dim=-1)[:,None]
        derivative = model.directional(nodes,model.feasible(base+shift,history)[:,None],dx)/model.sigma
        sensitivity = torch.cat((weighted_mean(derivative,w),weighted_mean(derivative.square(),w)),-1)
        if t+1 == self.horizon:
            opportunity = h.new_zeros(len(h),2*model.obs_dim)
        else:
            one, two, three = future.split(a,-1)
            probe = model.mean(nodes,model.feasible(base+one,history)[:,None])
            mean = weighted_mean(probe,w)
            scale = (predictive_variance(probe,w)+model.sigma**2).sqrt()
            # Symmetric joint predictive scenarios; a low-order approximation.
            prospective = torch.stack((mean-scale,mean+scale),1)
            loglike = -.5*((prospective[:,:,None]-probe[:,None])/model.sigma).square().sum(-1)
            updated = (w.log()[:,None]+loglike).softmax(-1)
            next_actions = torch.stack([model.feasible(base+u,history) for u in (two,three)],1)
            next_means = model.mean(nodes[:,None],next_actions[:,:,None])
            expanded = next_means[:,None]
            masses = updated[:,:,None]
            utility = predictive_variance(expanded,masses)/model.sigma**2
            smooth = (utility.softmax(2)*utility).sum(2)
            opportunity = torch.cat((smooth.mean(1),smooth[:,1]-smooth[:,0]),-1)*remaining
        responses = (geometry,discrimination,sensitivity,opportunity)
        features = torch.stack([net(z,x) for net,x in zip(self.experts,responses)],1)
        inputs = torch.cat((zb,commands,features.flatten(1),remaining),-1)
        if self.uniform or force_uniform:
            v = None
            g = z.new_full(features.shape[:2],1/len(self.experts))
        else:
            v = self.router(inputs)
            if eps is not None:
                v = v + sigma*eps
            g = torch.cat((v,torch.zeros_like(v[:,:1])),-1).softmax(-1)
        if intervention is not None:
            g = intervention(g)
        slots = features*g.unsqueeze(-1)
        logits = base+self.fusion(torch.cat((z,base_action,slots.flatten(1)),-1))
        return model.feasible(logits,history), dict(g=g,v=v,inputs=inputs,features=features,
            slots=slots,commands=commands,responses=responses,logits=logits)

    def design_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith(('router.','belief.'))]

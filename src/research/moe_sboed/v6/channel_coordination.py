"""Soft expert coordination by comparing posterior experiments on a common outcome suffix."""
import math
from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from .information_router import LocationModel
from .observed_history import HistoryExpert
from .staged_information import CubatureBelief


class GaussianLocationChannel(LocationModel):
    """Only this benchmark adapter assumes additive scalar Gaussian observations."""
    def log_channel(self, theta, action, observation):
        return self.benchmark.log_likelihood(observation, self.mean(theta, action))

    def scenarios(self, nodes, log_weights, action):
        signal = self.mean(nodes, action[:, None])
        weights = log_weights.exp().unsqueeze(-1)
        center = (weights * signal).sum(1)
        sd = ((weights * (signal-center[:, None]).square()).sum(1) + self.sigma**2).sqrt()
        shifts = center.new_tensor([-math.sqrt(3), 0., math.sqrt(3)])
        return center[:, None] + sd[:, None]*shifts[None, :, None], center.new_tensor([1/6, 2/3, 1/6])

    def latent_score_projection(self, nodes, action, observation, direction):
        predicted = self.mean(nodes, action)
        mean_derivative = self.directional(nodes, action, direction)
        return ((observation-predicted)*mean_derivative).sum(dim=-1)/self.sigma**2


def discrete_kl(log_p, log_q):
    return (log_p.exp() * (log_p-log_q)).sum(-1)


def crossfit_entropy_credit(raw, entropy, score_norm2, group):
    """Fit the control coefficient on the opposite half of each same-stage group."""
    if group < 2 or raw.numel() % group:
        raise ValueError('Entropy control requires complete groups of at least two episodes')
    control = (raw - entropy).reshape(-1, group)
    weights = score_norm2.reshape_as(control)
    raw_groups = raw.reshape_as(control)
    def coefficient(columns):
        c = control[:, columns]
        wc = weights[:, columns] * c
        denom = (wc * c).sum(-1, keepdim=True)
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        return ((wc * raw_groups[:, columns]).sum(-1, keepdim=True) / safe_denom).clamp(0, 1)

    middle = group // 2
    left, right = slice(None, middle), slice(middle, None)
    entropy_groups = entropy.reshape_as(control)
    def blend(columns, peers):
        alpha = coefficient(peers)
        return (1 - alpha) * raw_groups[:, columns] + alpha * entropy_groups[:, columns]

    return torch.cat((blend(left, right), blend(right, left)), -1).reshape_as(raw)


def posterior_branch_credit(prefix, log_likelihoods, *, remaining_entropy=False,
                            entropy_peer_group=None, score_norm2=None):
    """Rao–Blackwellized signed remaining sPCE gain; dimensions B x 2 x (K+1)."""
    log_prior = prefix.log_softmax(-1)
    joint = log_prior[:, None] + log_likelihoods
    log_branch = joint.logsumexp(-1).log_softmax(1)
    log_post = joint.log_softmax(-1)
    if entropy_peer_group is not None:
        if remaining_entropy or score_norm2 is None:
            raise ValueError('Cross-fitted entropy credit needs score weights and the KL target')
        signed_mass = log_branch.exp() * log_branch.new_tensor([1., -1.])
        # An impossible hypothesis contributes zero even when its log density is -inf.
        ratio = torch.where(torch.isneginf(log_post), 0., log_post - log_prior[:, None])
        raw = (signed_mass * (log_post.exp() * ratio).sum(-1)).sum(-1)
        entropy = (signed_mass * -torch.special.entr(log_post.exp()).sum(-1)).sum(-1)
        return crossfit_entropy_credit(raw, entropy, score_norm2, entropy_peer_group)
    if remaining_entropy:
        # Subtract the latent-specific baseline -log w_l from realized gain.
        # Given the prefix and particle l this term is independent of route sign.
        # Conditioning on the suffix then leaves E[log w'_l] = -H(w') per branch.
        value = -torch.special.entr(log_post.exp()).sum(-1)
    else:
        value = discrete_kl(log_post, log_prior[:, None])
    weighted = log_branch.exp()*value
    return weighted[:, 0]-weighted[:, 1]


class ChannelPolicy(nn.Module):
    """Independent history readers; only their bounded, normalized packets generate designs."""
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__()
        self.model, self.horizon, self.uniform = model, horizon, uniform
        self.phase = 'joint'
        self.calls = Counter()
        width = cfg['reader_width']
        d, a = model.latent_dim, model.design_dim
        self.encoder = nn.Sequential(nn.Linear(a+model.obs_dim, 256), nn.ReLU(), nn.Linear(256, width))
        self.experts = nn.ModuleList(HistoryExpert(width) for _ in range(4))
        self.belief = CubatureBelief(model, cfg['posterior_width'], cfg['components'])
        f = width+1
        self.commands = nn.ModuleList(nn.Linear(f+2*d, size) for size in (d, d+a, d+a, 2*a))
        self.condition = nn.ModuleList(nn.Linear(3, f) for _ in range(4))
        for layer in self.condition:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.head = nn.Linear(f, a)
        self.router = nn.Sequential(nn.Linear(4*f+2*d+1, 64), nn.Tanh(), nn.Linear(64, 3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.router.requires_grad_(False)
        self.normalization = nn.LayerNorm(f, elementwise_affine=False)

    def initial(self, batch):
        base = self.head.weight
        return base.new_zeros(batch, 0, self.encoder[-1].out_features), base.new_zeros(batch, self.belief.encoder.hidden_size)

    def observe(self, state, token):
        memories, belief = state
        _, hidden = self.belief.encoder(token[:, None], belief[None].contiguous())
        return torch.cat((memories, self.encoder(token)[:, None]), dim=1), hidden[0]

    def configure(self, phase):
        self.phase = 'provisional' if phase=='posterior' else phase
        self.belief.requires_grad_(False)
        self.router.requires_grad_(False)
        for mod in (self.experts, self.encoder, self.head):
            mod.requires_grad_(phase in ('provisional','joint'))
        for mod in (self.commands, self.condition):
            mod.requires_grad_(phase in ('expert','joint'))

    def weights_after_observation(self, points, lw, design):
        obs, mass = self.model.scenarios(points, lw, design)
        terms = self.model.log_channel(points[:, None], design[:, None, None], obs[:, :, None])
        self.calls['expert_likelihoods'] += terms.numel()
        self.calls['predictive_scenario_nodes'] += lw.numel()
        return (lw[:, None]+terms).log_softmax(-1), mass, obs

    def responses(self, nodes, lw, reads, mu, sd, history, t):
        m = self.model
        cmds = [layer(torch.cat((f, mu, sd), -1)).tanh() for layer, f in zip(self.commands, reads.unbind(1))]
        d = m.latent_dim
        axis = F.normalize(cmds[0],dim=-1,eps=0.05)
        projection = ((nodes-mu[:, None])*axis[:, None]).sum(-1)
        w = lw.exp()
        variance = (w*projection.square()).sum(-1)
        geometry = torch.stack(((mu*axis).sum(-1), variance,
                                (w*projection.pow(3)).sum(-1)/(variance+0.05**2).pow(1.5)), -1)
        label_dir, probe = cmds[1].split((d,m.design_dim),-1)
        label = (((nodes-mu[:, None])/(sd[:, None]+0.05))*label_dir[:, None]).sum(-1).sigmoid()
        post, mass, _ = self.weights_after_observation(nodes,lw,m.feasible(probe,history))
        before = (w*label).sum(-1).clamp(1e-9,1-1e-9)
        after = (post.exp()*label[:, None]).sum(-1).clamp(1e-9,1-1e-9)
        div = after*(after/before[:, None]).log()+(1-after)*((1-after)/(1-before[:, None])).log()
        discrimination = torch.stack((before,(mass*div).sum(-1),(mass*(after-before[:, None]).square()).sum(-1)),-1)
        direction, probe = cmds[2].split((d,m.design_dim),-1)
        x = m.feasible(probe,history)
        outcomes,mass = m.scenarios(nodes,lw,x)
        score = m.latent_score_projection(nodes[:,None],x[:,None,None],outcomes[:,:,None],
                                          F.normalize(direction*sd,dim=-1,eps=0.05)[:,None,None])
        self.calls['latent_directional_scores'] += score.numel()
        self.calls['predictive_scenario_nodes'] += lw.numel()
        avg = (score*w[:,None]).sum(-1)
        sensitivity = torch.stack(((avg*mass).sum(-1), (avg.square()*mass).sum(-1),
                                   ((score.square()*w[:,None]).sum(-1)*mass).sum(-1)),dim=-1)
        future = torch.zeros_like(geometry)
        if t+1 < self.horizon:
            precursor, follow = (m.feasible(piece,history) for piece in cmds[3].chunk(2,-1))
            first,mass1,_ = self.weights_after_observation(nodes,lw,precursor)
            b,k,n = first.shape
            next_nodes = nodes[:,None].expand(-1,k,-1,-1).reshape(b*k,n,d)
            next_design = follow[:,None].expand(-1,k,-1).reshape(b*k,-1)
            second,mass2,_ = self.weights_after_observation(next_nodes,first.reshape(b*k,n),next_design)
            second_gain = (discrete_kl(second,first.reshape(b*k,1,n))*mass2).sum(-1).reshape(b,k)
            mean_gain = (second_gain*mass1).sum(-1)
            future = torch.stack(((discrete_kl(first,lw[:,None])*mass1).sum(-1),mean_gain,
                                  ((second_gain-mean_gain[:,None]).square()*mass1).sum(-1)),-1)
        return (geometry,discrimination,sensitivity,future)

    def step(self,state,history,t,eps=None,sigma=0.,intervention=None,force_uniform=False):
        tokens,bh = state
        rem = bh.new_full((len(bh),1),(self.horizon-t)/self.horizon)
        context = torch.cat((tokens.sum(1)/math.sqrt(max(t,1)),rem),-1)
        reads = torch.stack([reader(context,tokens) for reader in self.experts],1)
        features = self.normalization(reads)
        info = {}
        if self.phase != 'provisional':
            nodes,lw = self.belief.integration(bh,t)
            mu = (lw.exp()[:,:,None]*nodes).sum(1)
            sd = ((lw.exp()[:,:,None]*(nodes-mu[:,None]).square()).sum(1)+1e-12).sqrt()
            values = self.responses(nodes,lw,reads,mu,sd,history,t)
            gain = torch.stack([layer(v.asinh()).tanh() for layer,v in zip(self.condition,values)],1)
            features = self.normalization(features*(1+0.5*gain))
        if self.phase!='joint' or self.uniform or force_uniform:
            weights = bh.new_full((len(bh),4),0.25)
        else:
            if eps is None or sigma<=0: raise ValueError('Missing stochastic deployment noise')
            inputs = torch.cat((features.flatten(1),mu,sd,rem),-1)
            logits = self.router(inputs)+sigma*eps
            weights = F.pad(logits,(0,1)).softmax(-1)
            info = dict(inputs=inputs,v=logits)
        if intervention: weights = intervention(weights)
        return self.model.feasible(self.head((weights[:,:,None]*features).sum(1)),history),info

    def design_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith(('belief.','router.'))]


@torch.no_grad()
def compare_routes(net, path, eps, sigma, stage, mode, negatives):
    """Replay observed outcomes under the other soft route. Future actions are regenerated."""
    truth = path['truth']
    particles = truth[:,None] if negatives is None else torch.cat((truth[:,None],negatives),1)
    prefix = truth.new_zeros(particles.shape[:2])
    positive = torch.zeros_like(prefix)
    negative = torch.zeros_like(prefix)
    state = net.initial(len(truth))
    history = []
    for t,(x,y) in enumerate(zip(path['actions'],path['observations'])):
        x,y=x.detach(),y.detach()
        factual = net.model.log_channel(particles,x[:,None],y[:,None])
        net.calls['router_replay_likelihoods'] += factual.numel()
        if t < stage:
            prefix += factual
            other = x
        else:
            if t == stage:
                if t:
                    base = net.belief.log_density(state[1],truth) if mode=='variational_ba' else None
                else:
                    base = net.model.log_prior(truth) if mode=='variational_ba' else None
            innovation = -eps[:,t] if t==stage else eps[:,t]
            other,_ = net.step(state,history,t,innovation,sigma)
            alt = net.model.log_channel(particles,other[:,None],y[:,None])
            net.calls['router_replay_likelihoods'] += alt.numel()
            positive += factual
            negative += alt
        history.append(other)
        state = net.observe(state,net.model.token(other,y))
    likelihoods = torch.stack((positive,negative),dim=1)
    if mode=='spce':
        return posterior_branch_credit(prefix,likelihoods)
    branch = likelihoods.squeeze(-1).softmax(1)
    q1 = net.belief.log_density(path['belief_states'][:,-1],truth)-base
    q2 = net.belief.log_density(state[1],truth)-base
    return branch[:,0]*q1-branch[:,1]*q2


"""Fresh likelihood-aware experts for explicit-likelihood sequential design."""
import math
from collections import Counter

import torch
from torch import nn

from .channel_coordination import GaussianLocationChannel, discrete_kl
from .observed_history import HistoryExpert
from .staged_information import CubatureBelief


class LocationQueries(GaussianLocationChannel):
    """Static, scalar Gaussian adapter. Probes receive the available history."""
    exchangeable_history = True

    def initial_query_settings(self, belief, rank):
        from .prior_query_initialization import initialize_queries
        return initialize_queries(self, belief, rank)

    def query_anchor(self, latent_mean):
        """Normalized posterior centroid, invariant to relabeling the sources."""
        lo, hi = self.benchmark.design_bounds
        centroid = latent_mean.unflatten(-1, (-1, self.design_dim)).mean(-2)
        return ((2*centroid-lo-hi)/(hi-lo)).clamp(-1,1)

    def query_design(self, command, history):
        # Commander outputs are normalized physical coordinates, already in [-1,1].
        lo, hi = self.benchmark.design_bounds
        return (lo + hi) / 2 + (hi - lo) / 2 * command

    def predictions(self, nodes, designs, history):
        return self.mean(nodes[:, None], designs[:, :, None]).squeeze(-1)

    def noise_variance(self, history):
        return self.sigma**2

    def score_factors(self, nodes, design, directions, history):
        # Analytic derivative of the original location mean, divided by noise SD.
        delta = nodes.unflatten(-1, (-1, 2)) - design[..., None, None, :]
        inv = (delta.square().sum(-1) + 1e-4).reciprocal()
        grad = (-2 * delta * inv.square()[..., None] /
                (.1 + inv.sum(-1))[..., None, None]).flatten(-2) / self.sigma
        return grad if directions is None else grad @ directions.transpose(-1, -2)


def unit(x):
    return x / (x.square().sum(-1, keepdim=True) + .01).sqrt()


def upper(x):
    idx = torch.triu_indices(x.size(-1), x.size(-1), device=x.device)
    return x[..., idx[0], idx[1]]


def located_response(x, utility):
    """Expose a probe's position in proportion to its nonnegative information response."""
    weight = utility / (1 + utility)
    return (x * weight[..., None]).flatten(1)


class EvidenceEncoder(nn.Module):
    """Prefix sums of learned observation features for static, independent observations."""
    def __init__(self, token_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.token = nn.Sequential(nn.Linear(token_dim, hidden_size), nn.SiLU(),
                                   nn.Linear(hidden_size, hidden_size-1))

    def forward(self, tokens, hidden=None):
        batch, steps = tokens.shape[:2]
        previous = tokens.new_zeros(batch, self.hidden_size) if hidden is None else hidden[0]
        count = previous[:, -1:].expm1()
        counts = count + torch.arange(1, steps+1, device=tokens.device, dtype=tokens.dtype)
        sums = self.token(tokens).cumsum(1) + (previous[:, :-1]*count.clamp_min(1).sqrt())[:, None]
        states = torch.cat((sums / counts.sqrt()[...,None], counts.log1p()[...,None]), -1)
        return states, states[:, -1].unsqueeze(0)


class BoundedQuery(nn.Module):
    def __init__(self, context_dim, command_dim, gain_dim):
        super().__init__()
        self.command = nn.Linear(context_dim, command_dim)
        self.condition = nn.Sequential(nn.Linear(context_dim + command_dim, 32), nn.SiLU(),
                                      nn.Linear(32, command_dim + gain_dim))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)
        self.gain_dim = gain_dim

    def query(self, context):
        base = self.command(context).tanh()
        delta, gain = self.condition(torch.cat((context, base), -1)).split((base.size(-1), self.gain_dim), -1)
        return base + .25 * delta.tanh() * (1 - base.abs()), 1 + .5 * gain.tanh()


class Expert(BoundedQuery):
    def __init__(self, context_dim, command_dim, response_dim):
        super().__init__(context_dim, command_dim, 128)
        self.project = nn.Sequential(nn.Linear(response_dim, 128), nn.SiLU(),
                                     nn.Linear(128, 128), nn.SiLU())
        self.norm = nn.LayerNorm(128, eps=1e-5, elementwise_affine=False)

    def forward(self, response, gain):
        return self.norm(self.project(response.asinh()) * gain)


class InformationExperts(nn.Module):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__()
        self.model, self.horizon, self.uniform = model, horizon, uniform
        self.phase = 'joint'
        self.calls = Counter()
        d, a, w = model.latent_dim, model.design_dim, cfg['reader_width']
        self.encoder = nn.Sequential(nn.Linear(a + model.obs_dim, 256), nn.ReLU(), nn.Linear(256, w))
        self.readers = nn.ModuleList(HistoryExpert(w) for _ in range(4))
        self.belief = CubatureBelief(model, cfg['posterior_width'], cfg['components'])
        if getattr(model, 'exchangeable_history', False):
            self.belief.encoder = EvidenceEncoder(a + model.obs_dim, cfg['posterior_width'])
        r = self.rank = d if d <= 8 else 4
        ctx = w + 1 + 2*d
        # E1 also encodes the unordered weighted Gaussian component set.
        self.component = nn.Sequential(nn.Linear(2*d + 1, 32), nn.SiLU())
        covariance_width = d*(d+1)//2 if d <= 8 else d
        cmd = (d, d + 3*a, d + a if r == d else r*d + a, 4*a)
        widths = (32 + 4*d + covariance_width + 1, 24 + 2*d + 3*a,
                  r*(r+1)//2 + r + 2 + d + a, 24 + 14*a)
        self.build_experts(ctx, cmd, widths)
        self.follow = nn.Linear(d + 1, a, bias=False)
        self.initialize_information_queries(d, a)
        self.head = nn.Sequential(nn.Linear(128,32), nn.SiLU(), nn.Linear(32,a))
        self.router = nn.Sequential(nn.Linear(512 + ctx,64), nn.SiLU(), nn.Linear(64,3))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        basis = torch.tensor([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]], dtype=torch.float64)
        self.register_buffer('basis', basis / basis.norm(dim=0))
        self.router.requires_grad_(False)

    def build_experts(self, ctx, commands, widths):
        self.experts = nn.ModuleList(Expert(ctx, c, n) for c, n in zip(commands, widths))

    @property
    def query_modules(self):
        return self.experts

    def encode_responses(self, responses, gains, context, summary):
        return torch.stack([e(v, g) for e, v, g in zip(self.experts, responses, gains)], 1)

    def fuse(self, features, gates):
        return (features * gates[..., None]).sum(1)

    @torch.no_grad()
    def initialize_information_queries(self, d, a):
        self.initialization_receipt = {}
        if hasattr(self.model, 'initial_query_settings'):
            settings, self.initialization_receipt, costs = self.model.initial_query_settings(self.belief, self.rank)
            self.calls.update(costs)
        else:
            settings = self.default_query_settings(d, a)
        for expert, setting in zip(self.query_modules, settings):
            expert.command.weight.zero_()
            expert.command.bias.copy_(setting.atanh())
        # The scenario-dependent posterior-centroid shift operates at initialization.
        # The linear term learns an additional correction.
        self.follow.weight.zero_()

    def default_query_settings(self, d, a):
        # A quarter of the normalized half-box is one prior SD in the location task.
        # Use the model anchor at runtime. These are only relative query offsets.
        axis = self.follow.weight.new_zeros(a)
        axis[0] = .25
        transverse = axis.roll(1)
        mixed = torch.ones_like(axis) * (.25 / math.sqrt(a))
        directions = []
        for _ in range(3):
            direction = torch.randn(d, device=axis.device, dtype=axis.dtype)
            directions.append(.5 * direction / direction.norm().clamp_min(1e-8))
        fisher_axes = directions[2]
        if self.rank != d:
            axes = torch.empty(self.rank, d, device=axis.device, dtype=axis.dtype)
            nn.init.orthogonal_(axes)
            fisher_axes = .5 * axes.flatten()
        return (directions[0],
                    torch.cat((directions[1], torch.zeros_like(axis), axis, -axis)),
                    torch.cat((fisher_axes, mixed)),
                    torch.cat((transverse, -transverse, axis, -axis)))

    def anchored_commands(self, commands, mu):
        if not hasattr(self.model, 'query_anchor'):
            return commands
        anchor = self.model.query_anchor(mu)
        a = self.model.design_dim
        result = [commands[0]]
        for command, n in zip(commands[1:], (3,1,4)):
            prefix, probes = command.split((command.shape[-1]-n*a,n*a), -1)
            relative = probes.reshape(len(mu),n,a)
            centered = relative + (1-relative.abs())*anchor[:,None]
            result.append(torch.cat((prefix,centered.flatten(1)),-1))
        return result

    def initial(self, batch):
        ref = self.head[0].weight
        return ref.new_zeros(batch,0,self.encoder[-1].out_features), ref.new_zeros(batch,self.belief.encoder.hidden_size)

    def observe(self, state, token):
        tokens, hidden = state
        _, h = self.belief.encoder(token[:,None], hidden[None].contiguous())
        return torch.cat((tokens, self.encoder(token)[:,None]),1), h[0]

    def geometry(self, nodes, weights, mu, sd, components, cmd):
        logprob, centers, scales = components
        centered = nodes - mu[:,None]
        probe = unit(cmd)
        projection = (centered * probe[:,None]).sum(-1)
        covariance_direction = (weights[...,None] * centered * projection[...,None]).sum(1)
        direction = unit(covariance_direction + .01*probe)
        coord = (centered * direction[:,None]).sum(-1)
        attention = (logprob + (((centers - mu[:,None]) / sd[:,None]) * direction[:,None]).sum(-1)).softmax(-1)
        embed = self.component(torch.cat((centers, scales.log(), logprob.exp()[...,None]), -1))
        cross = (weights[...,None] * centered * coord[...,None]).sum(1)
        covariance = upper(centered.transpose(1,2) @ (weights[...,None] * centered)) if mu.size(1)<=8 else sd.square()
        return torch.cat(((attention[...,None]*embed).sum(1), mu, sd, direction, cross, covariance,
                          (weights*coord.square()).sum(1,keepdim=True)), -1)

    def discrimination(self, nodes, lw, mu, sd, cmd, history):
        d = self.model.latent_dim
        direction, probes = cmd.split((d,3*self.model.design_dim), -1)
        x = self.model.query_design(probes.reshape(len(cmd),3,-1), history)
        pred = self.model.predictions(nodes, x, history)
        self.calls['discrimination_predictions'] += pred.numel()
        tilt = (((nodes-mu[:,None])/sd[:,None]) * unit(direction)[:,None]).sum(-1)
        wp, wm = (lw+tilt).softmax(-1), (lw-tilt).softmax(-1)
        pieces = []
        for w in (lw.exp(),wp,wm):
            mean = (pred*w[:,None]).sum(-1)
            var = ((pred-mean[...,None]).square()*w[:,None]).sum(-1)
            pieces.extend((mean,var))
        # Gaussian pairwise KL averaged over iid cubature draws = Var(mean)/noise variance.
        noise = self.model.noise_variance(history)
        separation = pieces[1]/noise
        # Correlation of hypothetical observations with independent observation noise.
        # Reuse predictions at the same cubature nodes across all three probes.
        standardized = (pred-pieces[0][...,None]) / (pieces[1]+noise).sqrt()[...,None]
        overlap = (standardized * lw.exp()[:,None]) @ standardized.transpose(1,2)
        pairs = torch.triu_indices(3,3,offset=1,device=pred.device)
        pieces.extend((separation,
                       (wp[...,None]*nodes).sum(1), (wm[...,None]*nodes).sum(1),
                       overlap[:,pairs[0],pairs[1]],
                       located_response(x, separation)))
        return torch.cat(pieces,-1)

    def sensitivity(self, nodes, weights, cmd, history):
        d, a = self.model.latent_dim, self.model.design_dim
        raw, probe = cmd.split((cmd.size(-1)-a,a),-1)
        full = self.rank == d
        axes = None if full else unit(raw.reshape(len(cmd),self.rank,d))
        direction = unit(raw) if full else axes[:,0]
        x = self.model.query_design(probe,history)
        factors = self.model.score_factors(nodes,x,axes,history)
        self.calls['fisher_node_queries'] += factors.size(0)*factors.size(1)
        fisher = factors.transpose(1,2) @ (weights[...,None]*factors)
        # Fractional reduction of a unit reference covariance in the queried coordinates.
        # The eigenvalue map f -> f/(1+f) is one-to-one for every finite PSD Fisher.
        identity = torch.eye(self.rank, dtype=fisher.dtype, device=fisher.device)
        inverse = torch.linalg.inv_ex(identity + fisher)[0]
        bounded = identity - (inverse + inverse.transpose(1,2)) * .5
        coord = direction if full else torch.nn.functional.one_hot(
            torch.zeros(len(cmd),dtype=torch.long,device=cmd.device),self.rank).to(cmd)
        variance_reduction = (bounded @ coord[...,None]).squeeze(-1)
        # Compare directional Fisher sensitivity to the remaining posterior spread
        # along the same physical direction. The projected case reuses its first row.
        projection = (nodes * direction[:,None]).sum(-1)
        centered = projection - (projection*weights).sum(-1,keepdim=True)
        spread = (weights*centered.square()).sum(-1,keepdim=True)
        score = (factors * coord[:,None]).sum(-1)
        directional_fisher = (weights*score.square()).sum(-1,keepdim=True)
        product = spread * directional_fisher
        norm_fourth = direction.square().sum(-1,keepdim=True).square()
        remaining_sensitivity = product / (norm_fourth + product + 1e-12)
        return torch.cat((upper(bounded),bounded.diagonal(dim1=-2,dim2=-1),
                          (variance_reduction*coord).sum(-1,keepdim=True),direction,
                          remaining_sensitivity,
                          located_response(x, bounded.diagonal(dim1=-2,dim2=-1).sum(-1))),-1)

    def opportunity(self, nodes, lw, mu, sd, cmd, history, t):
        if t+1 == self.horizon:
            return cmd.new_zeros(len(cmd),24 + 14*self.model.design_dim)
        b, a = len(cmd), self.model.design_dim
        first, follow = cmd.reshape(b,4,a).split(2,1)
        x = self.model.query_design(first,history)
        pred = self.model.predictions(nodes,x,history)
        w = lw.exp()[:,None]
        mean = (pred*w).sum(-1)
        var = ((pred-mean[...,None]).square()*w).sum(-1)
        noise = self.model.noise_variance(history)
        offsets = cmd.new_tensor([-math.sqrt(3),0,math.sqrt(3)])
        y = mean[...,None] + (var+noise).sqrt()[...,None]*offsets
        ll = -.5*(y[...,None]-pred[:,:,None]).square()/noise
        post = (lw[:,None,None] + ll).log_softmax(-1)
        gain = discrete_kl(post,lw[:,None,None])
        new_mean = post.exp() @ nodes[:,None]
        delta = (new_mean-mu[:,None,None])/sd[:,None,None]
        shift = self.follow(torch.cat((delta, (y-mean[...,None])[...,None]),-1))
        if hasattr(self.model, 'query_anchor'):
            shift = shift + self.model.query_anchor(new_mean) - self.model.query_anchor(mu)[:,None,None]
        shift = shift.tanh()
        # Each of two initial probes, three possible observations and two adaptive
        # follow-ups has its own response. No discrete latent-node selection.
        base = follow[:,None,None]
        future_command = base + (1-base.abs())*shift[:,:,:,None]
        branch_history = (history,x,y)
        future = self.model.query_design(future_command, branch_history)
        p2 = self.model.predictions(nodes,future.reshape(b,12,a),branch_history).reshape(b,2,3,2,-1)
        probabilities = post.exp()[:,:,:,None]
        m2 = (p2*probabilities).sum(-1,keepdim=True)
        v2 = ((p2-m2).square()*probabilities).sum(-1)
        # Gaussian entropy upper bound used as a conditional utility proxy.
        proxy = .5*torch.log1p(v2/noise)
        self.calls['opportunity_predictions'] += pred.numel()+p2.numel()
        self.calls['opportunity_likelihoods'] += ll.numel()
        scenario_weights = cmd.new_tensor([1/6, 2/3, 1/6])
        first_utility = (gain * scenario_weights).sum(-1)
        return torch.cat((gain.flatten(1),y.flatten(1),proxy.flatten(1),
                          located_response(x, first_utility),located_response(future, proxy)), -1)

    def step(self,state,history,t,eps=None,sigma=0.,intervention=None,force_uniform=False):
        tokens,bh = state
        rem = bh.new_full((len(bh),1),(self.horizon-t)/self.horizon)
        context = torch.cat((tokens.sum(1)/math.sqrt(max(t,1)),rem),-1)
        nodes,lw = self.belief.integration(bh,t)
        w = lw.exp()
        mu = (w[...,None]*nodes).sum(1)
        sd = ((w[...,None]*(nodes-mu[:,None]).square()).sum(1)+1e-10).sqrt()
        components = self.belief.parameters_at(bh) if t else (mu.new_zeros(len(mu),1),mu[:,None],sd[:,None])
        summary = torch.cat((mu,sd),-1)
        queries = [expert.query(torch.cat((reader(context,tokens),summary),-1))
                   for reader,expert in zip(self.readers,self.query_modules)]
        cmd,gains = zip(*queries)
        cmd = self.anchored_commands(cmd, mu)
        responses = (self.geometry(nodes,w,mu,sd,components,cmd[0]),
                     self.discrimination(nodes,lw,mu,sd,cmd[1],history),
                     self.sensitivity(nodes,w,cmd[2],history),
                     self.opportunity(nodes,lw,mu,sd,cmd[3],history,t))
        features = self.encode_responses(responses, gains, context, summary)
        inputs = torch.cat((features.flatten(1),context,summary),-1)
        gates = bh.new_full((len(bh),4),.25)
        if self.phase=='joint' and not self.uniform and not force_uniform:
            if eps is None or sigma<=0:
                raise ValueError('Stochastic routing requires explicit innovations and positive SD')
            gates = ((self.router(inputs)+sigma*eps) @ self.basis.T).softmax(-1)
        if intervention is not None:
            gates = intervention(gates)
        action = self.model.feasible(self.head(self.fuse(features, gates)),history)
        return action,dict(inputs=inputs,g=gates,features=features,responses=responses)

    def design_parameters(self):
        return [p for n,p in self.named_parameters() if not n.startswith(('belief.','router.'))]


@torch.no_grad()
def grouped_credit(net,path,eps,sigma,stages,mode,negatives,*,remaining_entropy=False,entropy_peer_group=None,factual_log_sums=None):
    """Vectorize independent stage choices. Evaluate alternate actions only on active suffixes."""
    from .channel_coordination import posterior_branch_credit
    theta=path['truth']
    particles=theta[:,None] if negatives is None else torch.cat((theta[:,None],negatives),1)
    if factual_log_sums is None:
        prefix = theta.new_zeros(particles.shape[:2])
        positive = torch.zeros_like(prefix)
    else:
        prefix, positive = factual_log_sums
        if mode != 'spce' or prefix.shape != particles.shape[:2] or positive.shape != prefix.shape:
            raise ValueError('Expected full sPCE prefix and suffix log likelihoods for each particle')
    negative=torch.zeros_like(prefix)
    state=net.initial(len(theta))
    history=[]
    # Choose indices on CPU before the rollout, without device synchronization in the loop.
    stage=torch.tensor(stages)
    device=theta.device
    for t,(x,y) in enumerate(zip(path['actions'],path['observations'])):
        if factual_log_sums is None:
            factual = net.model.log_channel(particles, x[:,None], y[:,None])
            net.calls['router_replay_likelihoods'] += factual.numel()
            before = (stage>t).to(device)[:,None]
            prefix += before*factual
            positive += (~before)*factual
        active=(stage<=t).nonzero().flatten()
        index=active.to(device)
        other=x
        replay_y=y
        if len(active):
            sign=torch.where(stage[active]==t,-1,1).to(device)[:,None]
            adaptive,_=net.step(tuple(s[index] for s in state),[p[index] for p in history],
                                t,eps[index,t]*sign,sigma)
            other=x.index_copy(0,index,adaptive)
            active_y = y[index]
            if hasattr(net, 'replay_observation'):
                factual_hidden = path['belief_states'][index,t-1] if t else state[1][index]
                active_y = net.replay_observation(active_y, factual_hidden, x[index],
                                                  state[1][index], adaptive, t)
                replay_y = y.index_copy(0,index,active_y)
            ll=net.model.log_channel(particles[index],adaptive[:,None],active_y[:,None])
            negative[index]+=ll
            net.calls['router_replay_likelihoods']+=ll.numel()
        history.append(other)
        state=net.observe(state,net.model.token(other,replay_y))
    pair=torch.stack((positive,negative),1)
    if entropy_peer_group is not None:
        if mode != 'spce':
            raise ValueError('Cross-fitted entropy credit requires sPCE')
        rows = torch.arange(len(theta), device=device)
        score_norm2 = eps[rows, stage.to(device)].square().sum(-1)
        return posterior_branch_credit(prefix, pair, remaining_entropy=remaining_entropy,
                                       entropy_peer_group=entropy_peer_group, score_norm2=score_norm2)
    if mode=='spce':
        return posterior_branch_credit(prefix,pair,remaining_entropy=remaining_entropy)
    if remaining_entropy:
        raise ValueError('Remaining particle entropy requires the finite sPCE contrast set')
    stage=stage.to(device)
    rows=torch.arange(len(theta),device=device)
    base=torch.where(stage==0,net.model.log_prior(theta),
                     net.belief.log_density(path['belief_states'][rows,(stage-1).clamp_min(0)],theta))
    weights=pair.squeeze(-1).softmax(1)
    factual_gain=net.belief.log_density(path['belief_states'][:,-1],theta)-base
    alt_gain=net.belief.log_density(state[1],theta)-base
    return weights[:,0]*factual_gain-weights[:,1]*alt_gain

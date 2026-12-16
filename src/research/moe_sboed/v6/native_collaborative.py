"""Collaborative feature actor and on-policy BA routing credit for native vsOED."""
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .task_initialized_routing import (EffectRouter, RelativeFeatureRouter, design_shifts,
                                       initialize_experts, shared_feature_head, sum_expert_slots)
from src.research.vendor.vsoed.pg_vsoed import PGvsOED
from tools.moe_sboed.v6.information_experts import group_stages


class NativeCollaborativeActor(nn.Module):
    def __init__(self, horizon, uniform, cfg):
        super().__init__()
        self.horizon = horizon
        self.uniform = uniform
        self.register_buffer("active_expert_mask", None, persistent=False)
        self.normalized_fusion = cfg.get("normalized_expert_fusion", False)
        self.encoder = nn.Sequential(nn.Linear(horizon + 3*(horizon-1), 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU())
        self.shared_features = cfg.get('shared_feature_coordination', False)
        if self.shared_features and not cfg.get('task_initialized_routing'):
            raise ValueError('Shared feature coordination requires task-initialized routing')
        width = 128 if self.shared_features else 64
        self.experts = nn.ModuleList()
        for seed in cfg['expert_seeds']:
            with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
                torch.manual_seed(seed)
                self.experts.append(nn.Sequential(nn.Linear(128, 128), nn.ReLU(),
                                                  nn.Linear(128, width), nn.ReLU()))
                if self.shared_features:
                    self.experts[-1].append(nn.LayerNorm(width, elementwise_affine=False, eps=1e-5))
        if self.shared_features and self.normalized_fusion:
            raise ValueError("These two fusion architectures are mutually exclusive")
        self.router = nn.Linear(128, 4)
        self.decision = (shared_feature_head() if self.shared_features else
                         nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)))
        self.task_heads = nn.ModuleList(nn.Linear(width,n) for n in (16,8,5,1))
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.router.requires_grad_(False)
        basis = torch.tensor([[1.,1.,1.],[-1.,1.,1.],[0.,-2.,1.],[0.,0.,-3.]])
        self.register_buffer('basis', basis / basis.norm(dim=0))
        self.calibration = None
        self.probe_decodes = 0
        if cfg.get('task_initialized_routing', False):
            self.router = (RelativeFeatureRouter(129, self.basis) if self.shared_features
                           else EffectRouter(129, self.basis))
            self.router.requires_grad_(False)
            self.calibration = initialize_experts(self.encoder, self.experts, horizon, cfg['hypothesis_seed'])
            self.register_buffer('remaining', torch.arange(horizon, 0, -1).to(self.basis) / horizon)
        self.sigma = cfg['router_sigma_start']
        self.stream = None
        self.record = None

    def mean(self, encoded):
        if isinstance(self.router, (EffectRouter, RelativeFeatureRouter)):
            return self.router(encoded)
        return (10 * torch.tanh(self.router(encoded) / 10)) @ self.basis

    def fusion_features(self, encoded):
        raw = torch.stack([expert(encoded) for expert in self.experts], -2)
        if not self.normalized_fusion:
            return raw
        # Each column block is the original decoder's private expert projection.
        # Normalize before applying the gate so its magnitude survives normalization.
        weight = self.decision[0].weight.unflatten(1, (len(self.experts), raw.size(-1)))
        projected = torch.einsum("...ek,hek->...eh", raw, weight)
        return F.layer_norm(projected, (projected.size(-1),), eps=1e-5)

    def decode_slots(self, slots):
        if self.shared_features:
            return self.decision(sum_expert_slots(slots))
        if not self.normalized_fusion:
            return self.decision(slots)
        hidden = slots.unflatten(-1, (len(self.experts), -1)).sum(-2)
        return self.decision[2](F.relu(hidden + self.decision[0].bias))

    def routing_state(self, x, encoded, features):
        if not isinstance(self.router, (EffectRouter, RelativeFeatureRouter)):
            return encoded
        shifts = design_shifts(features, self.decode_slots, lambda z: -4 + 8*z.sigmoid())
        self.probe_decodes += 5 * (x.numel() // x.size(-1))
        rem = (x[..., :self.horizon] @ self.remaining).unsqueeze(-1)
        if self.shared_features:
            return torch.cat((encoded, rem, features.flatten(-2), shifts), -1)
        return torch.cat((encoded, rem, shifts), -1)

    def set_active_experts(self, indices):
        """Set an inference-only subset, using zero-based expert indices."""
        if self.training:
            raise RuntimeError("Expert masks require evaluation mode")
        count = len(self.experts)
        indices = tuple(indices)
        if (not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < count for i in indices)):
            raise ValueError("Expected a nonempty subset of distinct expert indices")
        mask = torch.zeros(count, device=self.basis.device, dtype=torch.bool)
        mask[list(indices)] = True
        self.active_expert_mask = None if len(indices) == count else mask

    def gate_weights(self, x, encoded, features, eps=None, force_uniform=False):
        mask = self.active_expert_mask
        if mask is not None and self.training:
            raise RuntimeError("Expert masks require evaluation mode")
        if self.uniform or force_uniform:
            gates = torch.full_like(features[...,0], .25)
            if mask is not None:
                gates = mask.to(features) / mask.sum()
        else:
            logits = self.mean(self.routing_state(x, encoded, features))
            if eps is not None:
                logits = logits + self.sigma * eps
            expert_logits = logits @ self.basis.T
            if mask is not None:
                expert_logits = expert_logits.masked_fill(~mask, -torch.inf)
            gates = expert_logits.softmax(-1)
        return gates

    def weighted_slots(self, x, eps=None):
        encoded = self.encoder(x)
        features = self.fusion_features(encoded)
        gates = self.gate_weights(x, encoded, features, eps)
        return (gates.unsqueeze(-1)*features).flatten(-2)

    def action(self, x, eps):
        return -4 + 8*self.decode_slots(self.weighted_slots(x, eps)).sigmoid()

    def forward(self, x):
        eps = None
        if not self.uniform:
            eps = torch.randn((*x.shape[:-1],3),device=x.device,dtype=x.dtype,generator=self.stream)
            if self.record is not None:
                self.record.append(eps)
        return self.action(x, eps)


class SharedExpertCritic(nn.Module):
    """Action-value head on the actor's four slots, following feature fusion in ScaleMoE.

    History uses the router at zero innovation. The supplied physical design already
    contains the realized routing and exploration effects. Replay therefore evaluates
    Q(history, design) without drawing or inferring a latent behavior-policy route.
    """

    def __init__(self, actor, design_dim):
        super().__init__()
        # A bound read method keeps shared actor weights out of critic optimizers
        # and Polyak updates. Target critics receive the target actor's read method.
        self.read_slots = actor.weighted_slots
        self.design_dim = design_dim
        slot_dim = (len(actor.experts)*actor.decision[0].out_features if actor.normalized_fusion
                    else actor.decision[0].in_features)
        if actor.shared_features:
            slot_dim = len(actor.experts) * actor.decision[0].in_features
        self.value = nn.Sequential(nn.Linear(slot_dim + design_dim, 128), nn.ReLU(),
                                   nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, inputs):
        history = inputs[..., :-self.design_dim]
        design = inputs[..., -self.design_dim:]
        with torch.no_grad():
            slots = self.read_slots(history)
        return self.value(torch.cat((slots, design), dim=-1))


def prefix_input(ds, ys, stages):
    batch, horizon = ds.shape[:2]
    steps = torch.arange(horizon-1,device=ds.device)[None]
    mask = (steps < stages[:,None]).unsqueeze(-1)
    return torch.cat([F.one_hot(stages,horizon).to(ds),
                      (ds[:,:-1]*mask).reshape(batch,-1),
                      (ys[:,:-1]*mask).reshape(batch,-1)],-1)


class NativeTasks:
    """The four private parent targets, evaluated on this run's own replay."""
    def __init__(self, algorithm, cfg):
        self.a = algorithm
        self.cfg = cfg
        self.generator = np.random.default_rng(cfg['auxiliary_seed'])
        self.hypotheses = np.random.default_rng(cfg['hypothesis_seed']).standard_normal((16,2,2))
        self.query_count = 0

    @torch.no_grad()
    def targets(self, ds, ys, theta, stages, rewards):
        sources = theta.reshape(-1,2,2)
        bins = torch.bucketize(sources.contiguous(),theta.new_tensor([-1.,0.,1.]))
        coarse = F.one_hot(bins[:,:,0]*4+bins[:,:,1],16).to(theta).mean(1)
        center = sources.mean(1)*math.sqrt(2)
        dx,dy = (sources[:,0]-sources[:,1]).unbind(-1)
        fine = torch.cat([center,torch.stack(((dx.square()-2)/math.sqrt(8),dx*dy/2,
                                              (dy.square()-2)/math.sqrt(8)),-1)],-1)
        hyp = torch.as_tensor(self.hypotheses,device=theta.device,dtype=theta.dtype)
        dist = (hyp[None,None]-ds[:,:-1,None,None]).square().sum(-1)
        mu = (.1+(dist+1e-4).reciprocal().sum(-1)).log()
        ll = -2*(ys[:,:-1,0,None]-mu).square()
        steps = torch.arange(ds.size(1),device=theta.device)
        prefix = (ll*(steps[None,:-1]<stages[:,None]).unsqueeze(-1)).sum(1)
        dis = ((prefix[:,::2]-prefix[:,1::2])/stages.clamp_min(1)[:,None]/10).clamp(-5,5)
        lag = steps[None]-stages[:,None]
        increments = rewards[:,:-1].clone()
        increments[:,-1] += rewards[:,-1]
        future_discount = self.cfg.get("auxiliary_discount", self.a.discount)
        future = (increments*(lag>=0)*future_discount**lag.clamp_min(0)).sum(1,keepdim=True)/10
        self.query_count += ll.numel()
        return coarse,dis,fine,future

    def add_gradient(self, *_):
        a, cfg = self.a,self.cfg
        actor = a.actor_net
        count = cfg['auxiliary_prefix_batch']
        device = a.params.device
        idx = torch.as_tensor(self.generator.integers(len(a.params),size=count),device=device)
        stages = torch.as_tensor(self.generator.integers(a.n_stage,size=count),device=device)
        ds,ys = a.ds_hist[idx].detach(),a.ys_hist[idx].detach()
        targets = self.targets(ds,ys,a.params[idx].detach(),stages,a.rewards_hist[idx].detach())
        with torch.enable_grad():
            encoded = actor.encoder(prefix_input(ds,ys,stages)).detach()
            outputs = [head(expert(encoded)) for expert,head in zip(actor.experts,actor.task_heads)]
            losses = [-(targets[0]*outputs[0].log_softmax(-1)).sum(-1).mean()]
            losses.extend(F.mse_loss(x,y) for x,y in zip(outputs[1:],targets[1:]))
            loss = sum(w*v for w,v in zip(cfg['task_weights'],losses))
            params = list(actor.experts.parameters())+list(actor.task_heads.parameters())
            grads = torch.autograd.grad(loss,params)
        norm = torch.stack([p.grad.norm() for p in actor.parameters() if p.requires_grad and p.grad is not None]).norm()
        aux = torch.stack([g.norm() for g in grads]).norm()
        guided = a.update < cfg['guided_updates']
        scale = torch.clamp((1. if guided else .25)*norm/(aux+1e-12),
                            max=1. if guided else cfg['joint_auxiliary_multiplier'])
        if not torch.isfinite(scale):
            raise FloatingPointError('Nonfinite auxiliary gradient')
        for p,g in zip(params,grads):
            if p.grad is None:
                p.grad = scale*g
            else:
                p.grad.add_(scale*g)


def peer_centered_credit(weights, gains, stages, horizon):
    """Subtract the mean remaining BA return of other episodes at the same stage.

    In the signed antithetic score the baseline multiplies the posterior mean
    sign. Its expected score contribution vanishes for any independent baseline.
    """
    expected_gain = (weights * gains).sum(-1)
    raw = weights[:, 0]*gains[:, 0] - weights[:, 1]*gains[:, 1]
    count = torch.bincount(stages, minlength=horizon)[stages]
    totals = torch.zeros(horizon, device=weights.device, dtype=weights.dtype)
    totals.scatter_add_(0, stages, expected_gain)
    baseline = torch.where(count > 1, (totals[stages] - expected_gain) / (count - 1).clamp_min(1), 0.)
    centered = raw - (weights[:, 0] - weights[:, 1]) * baseline
    return centered, raw


def route_critic_pair(actor, critic, history, features, mean, eps, noise):
    """Predicted returns and the mean-route derivative at both antithetic actions."""
    with torch.enable_grad():
        center = mean.detach().requires_grad_(True)
        perturbation = torch.stack((eps, -eps), dim=1).detach()
        gates = ((center[:, None] + actor.sigma * perturbation) @ actor.basis.T).softmax(-1)
        slots = (gates[..., None] * features.detach()[:, None]).flatten(-2)
        designs = (-4 + 8*actor.decode_slots(slots).sigmoid() + noise.detach()[:, None]).clamp(-4,4)
        state = history.detach()[:, None].expand(-1,2,-1)
        values = critic(torch.cat((state, designs), -1).flatten(0,1)).reshape(-1,2)
        slope, = torch.autograd.grad(values.sum() * .5, center)
    return values.detach(), slope.detach()


class RoutedNative(PGvsOED):
    """Collect route and exploration innovations only on fresh training episodes."""
    def train(self, *args, **kwargs):
        # asses() also runs before update zero to populate replay. Keep the phase
        # active through actor/target updates, then restore the deployment policy.
        self.use_uniform_start = self.cfg.get('uniform_start_updates', 0) > 0
        try:
            return super().train(*args, **kwargs)
        finally:
            self.use_uniform_start = False
            self.actor_net.uniform = self.actor_target_net.uniform = self.fixed_uniform

    def design_perturbation(self, designs, scale):
        noise = super().design_perturbation(designs,scale)
        if self.exploration_trace is not None:
            self.exploration_trace.append(noise)
        return noise

    def asses(self, *args, **kwargs):
        # The native trainer first initializes replay, then generates one fresh batch per update.
        actor = self.actor_net
        if self.use_uniform_start:
            uniform = self.fixed_uniform or self.update < self.cfg['uniform_start_updates']
            actor.uniform = self.actor_target_net.uniform = uniform
        progress = self.update / max(1,self.n_update-1)
        actor.sigma = self.cfg['router_sigma_start']*(1-progress)+self.cfg['deployment_sigma']*progress
        self.actor_target_net.sigma = actor.sigma
        capture = self.initial_collection_done and not actor.uniform and not self.cfg.get("joint_actor")
        if self.policy_cycle:
            capture = capture and self.router_turn()
        actor.record = [] if capture else None
        self.exploration_trace = [] if capture else None
        try:
            result = super().asses(*args,**kwargs)
            if capture:
                eps = torch.stack(actor.record,1)
                perturb = torch.stack(self.exploration_trace,1)
                # A random permutation per horizon-sized block gives each row
                # a uniform marginal stage and every stage floor/ceil(N/T) rows.
                group = 1 if self.cfg.get('stage_peer_credit') else self.cfg['credit_group']
                groups = group_stages(self.cfg['seed']+701023*(self.update+1),self.n_stage,
                                      math.ceil(len(eps)/group))
                stages = torch.tensor(groups,device=eps.device).repeat_interleave(group)[:len(eps)]
                if self.cfg.get('critic_route_control'):
                    credit, encoded, slope = self.routing_credit(eps,perturb,stages,with_critic=True)
                else:
                    credit, encoded = self.routing_credit(eps,perturb,stages)
                idx = torch.arange(len(eps),device=eps.device)
                direction = eps[idx,stages]*credit[:,None]*(self.n_stage/actor.sigma)
                if self.cfg.get('critic_route_control'):
                    direction += self.n_stage*slope
                actor.router.requires_grad_(True)
                self.route_optimizer.zero_grad(set_to_none=True)
                with torch.enable_grad():
                    loss = -(actor.mean(encoded)*direction.detach()).sum(-1).mean()
                    loss.backward()
                actor.router.requires_grad_(False)
                self.router_norm = float(nn.utils.clip_grad_norm_(
                    actor.router.parameters(),100.,error_if_nonfinite=True))
            self.initial_collection_done = True
            return result
        finally:
            actor.record = None
            self.exploration_trace = None

    @torch.no_grad()
    def routing_credit(self, eps, noise, stages, *, with_critic=False):
        ds,ys,theta = self.ds_hist,self.ys_hist,self.params
        alt = ds.clone()
        factual_log = ds.new_zeros(len(ds), dtype=torch.float64)
        alternate_log = torch.zeros_like(factual_log)
        # y stays observed. Recompute every subsequent design with the same unbounded
        # exploration draw, including when the factual bounded action was clipped.
        for t in range(self.n_stage):
            idx = (stages<=t).nonzero().flatten()
            if not len(idx):
                continue
            x = self.form_actor_input(t,alt[idx,:t],ys[idx,:t])
            innovation = torch.where((stages[idx]==t)[:,None],-eps[idx,t],eps[idx,t])
            alt[idx,t] = (self.actor_net.action(x,innovation)+noise[idx,t]).clamp(-4,4)
            for designs, total in ((ds,factual_log),(alt,alternate_log)):
                m,sd = self.prior.deterministic(theta[idx],designs[idx,t])
                total[idx] += (-.5*((ys[idx,t]-m)/sd).double().square()).sum(-1)
            self.replay_likelihoods += 2*len(idx)
        weights = torch.stack([factual_log,alternate_log],-1).softmax(-1)
        # Native increments telescope to log(q_T/prior); subtract only the observed prefix.
        before = F.pad(self.rewards_hist[:,:self.n_stage].cumsum(1),(1,0))
        prefix = before.gather(1,stages[:,None]).squeeze(1)
        gain = self.rewards_hist.sum(-1)-prefix
        alt_gain = (self.post_approx.log_poi_post(stage=self.n_stage-1,ds_hist=alt,
                    ys_hist=ys,params=theta)-self.prior.log_poi_prior(theta)-prefix)
        self.replay_posterior_rows += len(theta)
        if self.cfg.get('stage_peer_credit'):
            credit, raw = peer_centered_credit(weights, torch.stack((gain, alt_gain), -1),
                                               stages, self.n_stage)
            rows = torch.arange(len(stages), device=stages.device)
            score_norm2 = eps[rows, stages].double().square().sum(-1)
            self.credit_second_moments = torch.stack(((raw.square()*score_norm2).mean(),
                                                       (credit.square()*score_norm2).mean()))
        else:
            credit = weights[:,0]*gain - weights[:,1]*alt_gain
        x = prefix_input(ds,ys,stages)
        actor = self.actor_net
        encoded = actor.encoder(x)
        if isinstance(actor.router, (EffectRouter, RelativeFeatureRouter)):
            features = actor.fusion_features(encoded)
            encoded = actor.routing_state(x, encoded, features)
        if with_critic:
            # Remove the critic's likelihood-weighted score contribution and
            # restore its expected derivative through the Gaussian route.
            # This identity also holds for an inaccurate or discounted critic.
            innovation = eps[rows, stages]
            values, slope = route_critic_pair(actor, self.critic_net, x, features,
                                              actor.mean(encoded), innovation, noise[rows, stages])
            control, _ = peer_centered_credit(weights, values.double(), stages, self.n_stage)
            original = innovation * credit[:, None] / actor.sigma
            credit = credit - control
            revised = innovation * credit[:, None] / actor.sigma + slope
            self.control_second_moments = torch.stack((original.square().sum(-1).mean(),
                                                       revised.square().sum(-1).mean()))
            self.route_critic_rows += values.numel()
            return credit.to(ds), encoded, slope
        return credit.to(ds),encoded

    def install_actor(self,cfg,uniform):
        self.policy_cycle = cfg.get("expert_router_cycle")
        self.expert_steps = 0
        self.fixed_uniform = uniform
        self.use_uniform_start = False
        self.cfg = cfg
        device = next(self.actor_net.parameters()).device
        with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
            torch.manual_seed(cfg['actor_seed'])
            self.actor_net = NativeCollaborativeActor(self.n_stage,uniform,cfg).to(device)
        self.actor_target_net = copy.deepcopy(self.actor_net)
        for index,net in enumerate((self.actor_net,self.actor_target_net)):
            net.stream = torch.Generator(device=device).manual_seed(cfg['seed']+91001+index)
        if cfg.get('shared_expert_critic', False):
            self.critic_net = SharedExpertCritic(self.actor_net, self.n_design).to(device)
            self.critic_target_net = SharedExpertCritic(self.actor_target_net, self.n_design).to(device)
            self.critic_target_net.load_state_dict(self.critic_net.state_dict())
        self.initial_collection_done = False
        self.exploration_trace = None
        self.replay_likelihoods = self.replay_posterior_rows = self.route_steps = 0
        self.route_critic_rows = 0
        self.router_norm = 0.
        self.tasks = NativeTasks(self,cfg)
        if cfg.get("joint_actor"):
            self.actor_net.router.requires_grad_(not uniform)
        elif not uniform:
            self.route_optimizer = torch.optim.Adam(self.actor_net.router.parameters(),lr=cfg['router_lr'])
            self.route_scheduler = torch.optim.lr_scheduler.ExponentialLR(self.route_optimizer,gamma=cfg['lr_decay'])

    def router_turn(self):
        experts, router = self.policy_cycle
        return not self.fixed_uniform and self.update % (experts + router) >= experts

    def update_actor(self, X_critic):
        # BA replay, posterior fitting and critic updates still run on every native iteration.
        # The sampled router is active on both turns. Only one live policy optimizer steps.
        if self.policy_cycle and self.router_turn():
            self.apply_route_gradient()
        else:
            super().update_actor(X_critic)
            self.expert_steps += 1

    def apply_route_gradient(self,*_):
        if not self.actor_net.uniform:
            self.route_optimizer.step()
            self.route_scheduler.step()
            self.route_steps += 1

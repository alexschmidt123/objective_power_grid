"""From-scratch Collaborative Soft MoE policy with V6 likelihood-score routing."""
import math
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .information_experts import EvidenceEncoder
from .staged_information import CubatureBelief


class CollaborativeSoft(nn.Module):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__()
        if (model.latent_dim, model.design_dim, model.obs_dim) != (4, 2, 1):
            raise ValueError("These auxiliary labels require the two-source location benchmark")
        self.model, self.horizon, self.uniform = model, horizon, uniform
        self.phase = 'joint'
        self.calls = Counter()
        self.encoder = nn.Sequential(nn.Linear(horizon + 3*(horizon-1), 128), nn.ReLU(),
                                     nn.Linear(128, 128), nn.ReLU())
        self.experts = nn.ModuleList()
        for seed in cfg['expert_seeds']:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.experts.append(nn.Sequential(nn.Linear(128, 128), nn.ReLU(),
                                                  nn.Linear(128, 64), nn.ReLU()))
        if len(self.experts) != 4 or len(set(cfg['expert_seeds'])) != 4:
            raise ValueError("Four independently seeded experts are required")
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2))
        self.task_heads = nn.ModuleList(nn.Linear(64, n) for n in (16, 8, 5, 1))
        self.belief = CubatureBelief(model, cfg['posterior_width'], cfg['components'])
        self.belief.encoder = EvidenceEncoder(3, cfg['posterior_width'])
        # Encoder, four expert outputs, joint belief mean/spread and remaining budget.
        self.router = nn.Sequential(nn.Linear(128 + 256 + 8 + 1, 64), nn.SiLU(), nn.Linear(64, 3))
        self.predictive_routing = cfg.get('predictive_routing', False)
        if self.predictive_routing:
            # Neutral new input columns preserve the independently seeded reference router.
            base = self.router[0]
            extra = 4 * (model.design_dim + 1)
            with torch.random.fork_rng(devices=[]):
                expanded = nn.Linear(base.in_features + extra, base.out_features)
            with torch.no_grad():
                expanded.weight[:, :base.in_features].copy_(base.weight)
                expanded.weight[:, base.in_features:].zero_()
                expanded.bias.copy_(base.bias)
            self.router[0] = expanded
            uniform_probe = torch.full((1, 4), .25, dtype=torch.float64)
            tilts = (torch.ones(4, 4, dtype=torch.float64) + torch.eye(4, dtype=torch.float64)) / 5
            self.register_buffer('probe_weights', torch.cat((uniform_probe, tilts)))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.router.requires_grad_(False)
        basis = torch.tensor([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]], dtype=torch.float64)
        self.register_buffer('basis', basis / basis.norm(dim=0))
        self.register_buffer('stages', torch.eye(horizon))
        probes = np.random.default_rng(cfg['hypothesis_seed']).standard_normal((16, 4))
        self.register_buffer('hypotheses', torch.from_numpy(probes))
        self.initialization_receipt = dict(expert_seeds=cfg['expert_seeds'], inherited_checkpoints=0,
                                           hypothesis_seed=cfg['hypothesis_seed'])

    def design_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(('belief.', 'router.'))]

    def initial(self, batch):
        ref = self.head[0].weight
        return ref.new_zeros(batch, 0, 3), ref.new_zeros(batch, self.belief.encoder.hidden_size)

    def observe(self, state, token):
        prefix, hidden = state
        _, updated = self.belief.encoder(token[:, None], hidden[None].contiguous())
        return torch.cat((prefix, token[:, None]), 1), updated[0]

    def predictive_probe_features(self, features, nodes, weights, history):
        """Compare four soft tilts to uniform under the current belief and Gaussian likelihood."""
        slots = self.probe_weights[None, :, :, None] * features[:, None]
        designs = self.model.feasible(self.head(slots.flatten(2)), history)
        pred = self.model.mean(nodes[:, None], designs[:, :, None])
        w = weights[:, None]
        center = (w * pred).sum(2, keepdim=True)
        # For equal Gaussian observation covariance sigma^2 I, this is the
        # cubature expectation of pairwise predictive KL, not conditional EIG.
        pairwise_kl = (w * (pred-center).square()).sum((2,3)) / self.model.sigma**2
        shifts = (designs[:, 1:] - designs[:, :1]) / self.model.benchmark.action_scale
        contrast = pairwise_kl.log1p()
        differences = contrast[:, 1:] - contrast[:, :1]
        self.calls['routing_probe_predictions'] += pred.shape[0] * pred.shape[1] * pred.shape[2]
        return torch.cat((shifts, differences.unsqueeze(-1)), -1).flatten(1)

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        prefix, hidden = state
        batch = len(hidden)
        # Match the parent's raw, zero-padded design and observation blocks.
        padded = F.pad(prefix, (0, 0, 0, self.horizon-1-t))
        x = torch.cat((self.stages[t].expand(batch,-1),
                       padded[:,:,:2].flatten(1) * self.model.benchmark.action_scale,
                       padded[:,:,2] * self.model.benchmark.obs_scale), -1)
        encoded = self.encoder(x)
        features = torch.stack([expert(encoded) for expert in self.experts], 1)
        nodes, lw = self.belief.integration(hidden, t)
        weights = lw.exp()[..., None]
        mean = (nodes * weights).sum(1)
        sd = ((weights * (nodes-mean[:,None]).square()).sum(1) + 1e-10).sqrt()
        rem = hidden.new_full((batch,1), (self.horizon-t)/self.horizon)
        inputs = torch.cat((encoded, features.flatten(1), mean, sd, rem), -1)
        gates = hidden.new_full((batch,4), .25)
        if self.phase == 'joint' and not (self.uniform or force_uniform):
            if eps is None or sigma <= 0:
                raise ValueError("Stochastic routing requires explicit innovations and positive SD")
            if self.predictive_routing:
                probes = self.predictive_probe_features(features, nodes, weights, history)
                inputs = torch.cat((inputs, probes), -1)
            gates = ((self.router(inputs) + sigma*eps) @ self.basis.T).softmax(-1)
        if intervention is not None:
            gates = intervention(gates)
        slots = (gates[...,None] * features).flatten(1)
        action = self.model.feasible(self.head(slots), history)
        return action, dict(inputs=inputs, g=gates, features=features, encoded=encoded,
                            responses=features.unbind(1))

    @torch.no_grad()
    def task_targets(self, path, rows, stages, discount):
        truth = path['truth'][rows]
        sources = truth.reshape(-1,2,2)
        cells = torch.bucketize(sources.contiguous(), truth.new_tensor([-1.,0.,1.]))
        coarse = F.one_hot(cells[:,:,0]*4 + cells[:,:,1], 16).to(truth).mean(1)
        center = sources.mean(1) * math.sqrt(2)
        dx, dy = (sources[:,0] - sources[:,1]).unbind(-1)
        fine = torch.cat((center, torch.stack(((dx.square()-2)/math.sqrt(8), dx*dy/2,
                                               (dy.square()-2)/math.sqrt(8)), -1)), -1)
        designs = torch.stack(path['actions'][:-1],1)[rows] if self.horizon > 1 else truth.new_empty(len(rows),0,2)
        ys = torch.stack(path['observations'][:-1],1)[rows] if self.horizon > 1 else truth.new_empty(len(rows),0,1)
        ll = self.model.log_channel(self.hypotheses[None,None], designs[:,:,None], ys[:,:,None])
        mask = torch.arange(self.horizon-1,device=truth.device)[None] < stages[:,None]
        prefix = (ll*mask[...,None]).sum(1)
        discrimination = ((prefix[:,::2]-prefix[:,1::2])/stages.clamp_min(1)[:,None]/10).clamp(-5,5)
        self.calls['auxiliary_hypothesis_likelihoods'] += ll.numel()
        states = path['belief_states'][rows]
        gains = self.belief.log_density(states,truth[:, None])
        increments = gains.diff(dim=1, prepend=self.model.log_prior(truth)[:,None])
        offsets = torch.arange(self.horizon,device=truth.device)[None] - stages[:, None]
        future = (increments * (offsets >= 0) * discount**offsets.clamp_min(0)).sum(1,keepdim=True)/10
        self.calls['auxiliary_posterior_densities'] += gains.numel()
        self.calls['auxiliary_prefixes'] += len(rows)
        return coarse, discrimination, fine, future

    def auxiliary_losses(self, path, rows, stages, discount):
        targets = self.task_targets(path, rows, stages, discount)
        encoded = torch.stack([r['encoded'].detach() for r in path['records']],1)[rows,stages]
        predictions = [head(expert(encoded)) for expert,head in zip(self.experts,self.task_heads)]
        coarse = -(targets[0]*predictions[0].log_softmax(-1)).sum(-1).mean()
        return torch.stack([coarse] + [F.mse_loss(y, t) for y,t in zip(predictions[1:],targets[1:])])

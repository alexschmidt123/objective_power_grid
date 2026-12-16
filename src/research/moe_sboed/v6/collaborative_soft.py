"""From-scratch Collaborative Soft MoE policy with V6 likelihood-score routing."""
import math
from collections import Counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .task_initialized_routing import (EffectRouter, RelativeFeatureRouter, design_shifts,
                                       initialize_experts, shared_feature_head, sum_expert_slots)
from .prospective_tasks import prospective_losses
from .information_experts import EvidenceEncoder
from .staged_information import CubatureBelief


class DesignContributionRouter(nn.Module):
    """Compare each expert's effect on the shared decoder with one history query."""

    def __init__(self, state_width, head_width, basis):
        super().__init__()
        self.state_width = state_width
        self.query = nn.Sequential(nn.Linear(state_width, 64), nn.SiLU(), nn.Linear(64, 32))
        self.key = nn.Linear(head_width, 32, bias=False)
        self.register_buffer('basis', basis.clone(), persistent=False)
        # Start with zero mean and a nonzero derivative through the query readout.
        nn.init.zeros_(self.query[-1].weight)
        nn.init.zeros_(self.query[-1].bias)

    @staticmethod
    def contributions(features, head_weight):
        # Columns in the shared decoder correspond to contiguous expert slots.
        blocks = head_weight.reshape(head_weight.size(0), *features.shape[1:])
        return torch.einsum('bjf,hjf->bjh', features, blocks)

    def forward(self, inputs):
        state = inputs[:, :self.state_width]
        effects = inputs[:, self.state_width:].reshape(len(state), 4, self.key.in_features)
        relative = effects - effects.mean(dim=1, keepdim=True)
        directions = F.normalize(self.key(relative), dim=-1, eps=1e-5)
        # The query norm controls preference strength. U.T removes the common logit.
        scores = (directions * self.query(state)[:, None]).sum(-1)
        return scores @ self.basis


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
        self.shared_features = cfg.get('shared_feature_coordination', False)
        if self.shared_features and not cfg.get('task_initialized_routing'):
            raise ValueError('Shared feature coordination requires task-initialized routing')
        width = 128 if self.shared_features else 64
        self.experts = nn.ModuleList()
        for seed in cfg['expert_seeds']:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.experts.append(nn.Sequential(nn.Linear(128, 128), nn.ReLU(),
                                                  nn.Linear(128, width), nn.ReLU()))
                if self.shared_features:
                    self.experts[-1].append(nn.LayerNorm(width, elementwise_affine=False, eps=1e-5))
        if len(self.experts) != 4 or len(set(cfg['expert_seeds'])) != 4:
            raise ValueError("Four independently seeded experts are required")
        self.head = (shared_feature_head() if self.shared_features else
                         nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 2)))
        self.task_heads = nn.ModuleList(nn.Linear(width, n) for n in (16, 8, 5, 1))
        self.action_discrimination = cfg.get('action_discrimination', False)
        if self.action_discrimination:
            if not self.shared_features:
                raise ValueError('Action discrimination requires shared feature fusion')
            # Preserve the initialization RNG sequence of all other components.
            self.task_heads[1] = nn.Identity()
        self.prospective_tasks = cfg.get("prospective_expert_tasks", False)
        if self.prospective_tasks:
            if not self.action_discrimination:
                raise ValueError("Prospective tasks require the shared action-discrimination architecture")
            self.task_heads = nn.ModuleList()
        self.belief = CubatureBelief(model, cfg['posterior_width'], cfg['components'])
        self.belief.encoder = EvidenceEncoder(3, cfg['posterior_width'])
        basis = torch.tensor([[1,1,1],[-1,1,1],[0,-2,1],[0,0,-3]], dtype=torch.float64)
        self.register_buffer('basis', basis / basis.norm(dim=0))
        if self.shared_features:
            self.router = RelativeFeatureRouter(128 + 8 + 1, self.basis,
                                                quadratic=cfg.get('quadratic_routing', False))
        elif cfg.get('task_initialized_routing', False):
            self.router = EffectRouter(128 + 256 + 8 + 1, self.basis)
        elif cfg.get('design_contribution_router', False):
            self.router = DesignContributionRouter(128 + 8 + 1, self.head[0].out_features, self.basis)
        else:
            self.router = nn.Sequential(nn.Linear(128 + 256 + 8 + 1, 64), nn.SiLU(), nn.Linear(64, 3))
            nn.init.zeros_(self.router[-1].weight)
            nn.init.zeros_(self.router[-1].bias)
        self.router.requires_grad_(False)
        self.register_buffer('stages', torch.eye(horizon))
        probes = np.random.default_rng(cfg['hypothesis_seed']).standard_normal((16, 4))
        self.register_buffer('hypotheses', torch.from_numpy(probes))
        self.initialization_receipt = dict(expert_seeds=cfg['expert_seeds'], inherited_checkpoints=0,
                                           hypothesis_seed=cfg['hypothesis_seed'])

        if cfg.get('task_initialized_routing', False):
            self.initialization_receipt['task_calibration'] = initialize_experts(
                self.encoder, self.experts, horizon, cfg['hypothesis_seed'])

    def design_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith(('belief.', 'router.'))]

    def decode_slots(self, slots):
        return self.head(sum_expert_slots(slots) if self.shared_features else slots)

    def initial(self, batch):
        ref = self.head[0].weight
        return ref.new_zeros(batch, 0, 3), ref.new_zeros(batch, self.belief.encoder.hidden_size)

    def observe(self, state, token):
        prefix, hidden = state
        _, updated = self.belief.encoder(token[:, None], hidden[None].contiguous())
        return torch.cat((prefix, token[:, None]), 1), updated[0]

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
        if self.shared_features:
            inputs = torch.cat((encoded, mean, sd, rem, features.flatten(1)), -1)
        elif isinstance(self.router, DesignContributionRouter):
            effects = self.router.contributions(features, self.head[0].weight)
            inputs = torch.cat((encoded, mean, sd, rem, effects.flatten(1)), -1)
        else:
            inputs = torch.cat((encoded, features.flatten(1), mean, sd, rem), -1)
        if isinstance(self.router, (EffectRouter, RelativeFeatureRouter)) and not (self.uniform or force_uniform):
            shifts = design_shifts(features, self.decode_slots, lambda z: self.model.feasible(z, history))
            inputs = torch.cat((inputs, shifts), -1)
            self.calls['router_probe_head_decodes'] += 5*batch
        gates = hidden.new_full((batch,4), .25)
        if self.phase == 'joint' and not (self.uniform or force_uniform):
            if eps is None or sigma <= 0:
                raise ValueError("Stochastic routing requires explicit innovations and positive SD")
            gates = ((self.router(inputs) + sigma*eps) @ self.basis.T).softmax(-1)
        if intervention is not None:
            gates = intervention(gates)
        slots = (gates[...,None] * features).flatten(1)
        action = self.model.feasible(self.decode_slots(slots), history)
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
        discrimination = None
        if not self.action_discrimination:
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

    def discrimination_overlap(self, features, path, rows, stages):
        # Use the same double-odds soft preference already probed by the router.
        # In this private task the three peer features are held fixed.
        mixed = (features[0].detach() + 2*features[1] +
                 features[2].detach() + features[3].detach()) / 5
        action = self.model.feasible(self.head(mixed), [])  # static location bounds
        self.calls['discrimination_probe_decodes'] += len(rows)
        overlap = action.new_zeros(())
        for empty in (True, False):
            selected = (stages == 0) if empty else (stages > 0)
            ids = selected.nonzero().flatten()
            if not len(ids):
                continue
            with torch.no_grad():
                if empty:
                    nodes = self.belief.prior_nodes.expand(len(ids), -1, -1)
                    weights = self.belief.prior_logw.exp().expand(len(ids), -1)
                else:
                    hidden = path['belief_states'][rows[ids], stages[ids]-1]
                    nodes, logw = self.belief.integration(hidden, 1)
                    weights = logw.exp()
            means = self.model.mean(nodes, action[ids, None]).squeeze(-1)
            delta = means.unsqueeze(-1) - means.unsqueeze(-2)
            # Bhattacharyya affinity of equal-variance scalar Gaussian likelihoods.
            affinity = torch.exp(-delta.square() / (8*self.model.sigma**2))
            overlap = overlap + ((affinity @ weights.unsqueeze(-1)).squeeze(-1) * weights).sum()
            self.calls['discrimination_predictive_means'] += means.numel()
            self.calls['discrimination_affinity_pairs'] += affinity.numel()
        return overlap / len(rows)

    def auxiliary_losses(self, path, rows, stages, discount):
        encoded = torch.stack([r['encoded'].detach() for r in path['records']],1)[rows,stages]
        features = [expert(encoded) for expert in self.experts]
        return self.losses_from_features(features, path, rows, stages, discount)

    def losses_from_features(self, features, path, rows, stages, discount):
        if self.prospective_tasks:
            return prospective_losses(self, features, path, rows, stages)
        targets = self.task_targets(path, rows, stages, discount)
        coarse = -(targets[0]*self.task_heads[0](features[0]).log_softmax(-1)).sum(-1).mean()
        if self.action_discrimination:
            discrimination = self.discrimination_overlap(features, path, rows, stages)
        else:
            discrimination = F.mse_loss(self.task_heads[1](features[1]), targets[1])
        return torch.stack([coarse, discrimination] + [
            F.mse_loss(self.task_heads[j](features[j]), targets[j]) for j in (2, 3)])

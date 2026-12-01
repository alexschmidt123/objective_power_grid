"""Dense soft routing for the native location SAC/REDQ trainer."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.research.native_rl_reference import SAC, TanhNormal, NativeRLPolicy, specification
from src.research.moe_sboed.v6.observed_history import HistoryExpert


def masked_attention(logits, mask):
    # Zero context for an empty history, including an all-padded row.
    weights = logits.masked_fill(~mask, torch.finfo(logits.dtype).min).softmax(-1)
    weights = weights * mask
    return weights / weights.sum(-1, keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)


class HistoryMixture(nn.Module):
    def __init__(self, horizon, uniform, critic=False):
        super().__init__()
        self.horizon, self.uniform, self.critic = horizon, uniform, critic
        self.encoder = nn.Sequential(nn.Linear(3, 256), nn.ReLU(), nn.Linear(256, 16))
        self.experts = nn.ModuleList(HistoryExpert(16) for _ in range(4))
        # Embed the history context, remaining budget and physical action together.
        self.context = nn.Linear(19,17) if critic else nn.Identity()
        self.router = nn.Sequential(nn.Linear(17,32),nn.Tanh(),nn.Linear(32,4))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.router.requires_grad_(not uniform)
        self.head = nn.Linear(17,1 if critic else 4)
        if not critic:
            nn.init.zeros_(self.head.weight[2:])
            nn.init.constant_(self.head.bias[2:], math.log(math.sqrt(1/3)))

    def head_input(self, context, mixture):
        return context + mixture

    def components(self, observations, mask, action=None):
        valid = mask.squeeze(-1).bool()
        clean = observations.masked_fill(~valid.unsqueeze(-1),0)
        tokens = self.encoder(clean).masked_fill(~valid.unsqueeze(-1),0)
        remaining = 1 - valid.sum(-1,keepdim=True).to(tokens.dtype)/self.horizon
        args = [tokens.sum(1),remaining]
        if self.critic:
            args.append(action)
        context = self.context(torch.cat(args,-1))
        features, attention = [], []
        for expert in self.experts:
            scores = (tokens * expert.preference(context)[:,None]).sum(-1) / 4
            weights = masked_attention(scores,valid)
            reading = (tokens * weights.unsqueeze(-1)).sum(1)
            features.append(expert.features(torch.cat((context,reading),-1)))
            attention.append(weights)
        features = torch.stack(features,1)
        gate = (context.new_full((len(context),4),.25) if self.uniform
                else self.router(context).softmax(-1))
        mixture = (features * gate.unsqueeze(-1)).sum(1)
        out = self.head(self.head_input(context, mixture))
        return out,gate,features,torch.stack(attention,1)


class Actor(HistoryMixture):
    def forward(self, observations, mask):
        out,gate,_,_ = self.components(observations,mask)
        loc,log_std = out.chunk(2,-1)
        return TanhNormal(loc,log_std.clamp(-20,0).exp()), gate


class Critic(HistoryMixture):
    def __init__(self,horizon,uniform):
        super().__init__(horizon,uniform,critic=True)

    def forward(self, observations, action, mask):
        return self.components(observations,mask,action)[0]


class Deployment(NativeRLPolicy):
    """Inherits native stochastic deployment, including its decision RNG and bounds."""
    actor_type = Actor

    def __init__(self,horizon,uniform):
        nn.Module.__init__(self)
        self.horizon = horizon
        self.native = self.actor_type(horizon,uniform)


def balance(gate):
    use = gate.mean(0)
    return (use * (4*use + 1e-12).log()).sum()


def increments(prefix_scores):
    return torch.diff(prefix_scores,dim=1,prepend=torch.zeros_like(prefix_scores[:,:1]))


def backup(reward,terminal,next_soft_value):
    return torch.where(terminal.bool(),reward,reward + next_soft_value)


def expert_gradients(net):
    def norm(parameters):
        v = [p.grad.detach().norm().square() for p in parameters if p.grad is not None]
        return torch.stack(v).sum().sqrt().item() if v else 0.
    if getattr(net,"no_router",False):
        return dict(dense_path=norm(net.path.parameters()),attention=[norm(net.preference.parameters())],
                    experts=[],router=0.)
    return dict(experts=[norm(e.parameters()) for e in net.experts],
                attention=[norm(e.preference.parameters()) for e in net.experts],
                router=norm(net.router.parameters()))


class HistorySAC(SAC):
    """Reuse the native optimize_policy, temperature optimizer and target updates."""
    critic_type = Critic

    def __init__(self,policy,device):
        h = policy.horizon
        critics = [self.critic_type(h,policy.native.uniform) for _ in range(2)]
        super().__init__(specification(h),policy.native,critics,None,None,
                         gradient_steps_per_itr=64,min_buffer_size=100000,
                         buffer_batch_size=4096,target_update_tau=.001,policy_lr=.0001,
                         qf_lr=.0003,discount=1.,M=2,ent_anneal_rate=1/1.4e4,eval_env=None)
        self.to(device)
        self.collect_stats = False
        self.metrics = {}

    def _critic_objective(self,d):
        obs,mask,act = d['observation'],d['mask'],d['action']
        nxt,nmask = d['next_observation'],d['next_mask']
        with torch.no_grad():
            # The pinned upstream continuous kernel passes the old mask to the
            # next-state actor. Both actor and target critics need the next mask.
            dist,_ = self.policy(nxt,nmask)
            z,a = dist.rsample_with_pre_tanh_value()
            logp = dist.log_prob(a,pre_tanh_value=z)
            choice = np.random.choice(len(self._qfs),self._M,replace=False)
            q = torch.stack([self._target_qfs[i](nxt,a,nmask).flatten() for i in choice]).amin(0)
            target = backup(d['reward'].flatten(),d['terminal'].flatten(),q-self._log_alpha.exp()*logp)
        losses = []
        for i,critic in enumerate(self._qfs):
            pred,gate,*_ = critic.components(obs,mask,act)
            rl = F.mse_loss(pred.flatten(),target)
            reg = .01*balance(gate) if not (critic.uniform or getattr(critic,"no_router",False)) else rl.new_zeros(())
            losses.append(rl+reg)
            if self.collect_stats:
                self.metrics[f'critic{i+1}'] = [rl.item(),reg.item()]
        return losses

    def _actor_objective(self,d,actions,logp):
        if self.collect_stats:
            self.metrics['critic_gradients'] = [expert_gradients(q) for q in self._qfs]
        rl = super()._actor_objective(d,actions,logp)
        if self.policy.uniform or getattr(self.policy,"no_router",False):
            penalty = rl.new_zeros(())
        else:
            # Same current-history batch as native optimize_policy.
            _,gate = self.policy(d['observation'],d['mask'])
            penalty = .01*balance(gate)
        if self.collect_stats:
            self.metrics['actor'] = [rl.item(),penalty.item()]
        return rl+penalty

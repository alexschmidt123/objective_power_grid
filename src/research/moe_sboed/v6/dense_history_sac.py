"""Parameter-matched single dense history pathway for the residual SAC control."""
import math
import torch
from torch import nn

from src.research.moe_sboed.v6.history_sac import Actor, Critic, Deployment, HistorySAC, masked_attention
from src.research.policies import mlp


class DensePath:
    no_router = True

    def __init__(self,horizon,uniform=False):
        nn.Module.__init__(self)
        self.horizon=horizon
        self.uniform=False
        self.encoder=nn.Sequential(nn.Linear(3,256),nn.ReLU(),nn.Linear(256,16))
        self.context=nn.Linear(19,17) if self.critic else nn.Identity()
        self.preference=nn.Linear(17,16)
        # Closest integer hidden width to the original learned network's parameter count.
        self.path=mlp(33,153,17)
        self.head=nn.Linear(17,1 if self.critic else 4)
        if not self.critic:
            nn.init.zeros_(self.head.weight[2:])
            nn.init.constant_(self.head.bias[2:],math.log(math.sqrt(1/3)))

    def components(self,observations,mask,action=None):
        valid=mask.squeeze(-1).bool()
        x=self.encoder(observations.masked_fill(~valid.unsqueeze(-1),0))
        x=x.masked_fill(~valid.unsqueeze(-1),0)
        remaining=1-valid.sum(-1,keepdim=True).to(x.dtype)/self.horizon
        parts=[x.sum(1),remaining]
        if self.critic:
            parts.append(action)
        c=self.context(torch.cat(parts,-1))
        a=masked_attention((x*self.preference(c)[:,None]).sum(-1)/4,valid)
        features=self.path(torch.cat((c,(x*a.unsqueeze(-1)).sum(1)),-1))
        # The singleton dimension is metadata for the existing diagnostic interface.
        return self.head(c+features),c.new_ones(len(c),1),features[:,None],a[:,None]


class DenseActor(DensePath,Actor):
    critic=False


class DenseCritic(DensePath,Critic):
    critic=True


class DenseDeployment(Deployment):
    version='dense_history_sac_v1'
    actor_type=DenseActor


class DenseHistorySAC(HistorySAC):
    critic_type=DenseCritic

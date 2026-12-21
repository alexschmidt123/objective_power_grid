"""Expert-response attention and a separately trainable step-only control.

Both modes receive the same ordered history. Every expert runs, with no
expert-specific input dispatch, discrete choice or routing reward.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from .history_soft_moe import LocationSoftMoE as HistoryPolicy


class ExpertGate(nn.Module):
    """One query per episode, with expert responses as keys and values."""
    def __init__(self, horizon, width, mode):
        super().__init__()
        if mode not in ('adaptive', 'stage'):
            raise ValueError(mode)
        self.mode = mode
        self.stage_logits = nn.Parameter(torch.zeros(horizon, 4))
        if mode == 'adaptive':
            self.query = nn.Parameter(torch.zeros(width, width))

    def forward(self, state, responses, t):
        logits = self.stage_logits[t].expand(len(state), -1)
        if self.mode == 'adaptive':
            # Expert outputs already have non-affine layer normalization.
            width = state.shape[-1]
            q = F.layer_norm(state, (width,)) @ self.query
            logits = logits + (responses * q[:, None]).sum(-1) / math.sqrt(width)
        return logits.softmax(-1)


class LocationExpertGate(HistoryPolicy):
    """Reuse the locked location encoder, experts, decoder and training API."""
    def __init__(self, model, horizon, uniform, cfg):
        if uniform or cfg['architecture'] != 'expert_response_gate':
            raise ValueError('Expected a trained output gate')
        # Construct the historical policy to preserve the initialization stream.
        # Replace its zero-initialized router before the optimizer is built.
        super().__init__(model, horizon, False,
                         dict(cfg, architecture='history_soft_moe', mixing='full'))
        self.router = ExpertGate(horizon, cfg['token_width'], cfg['mixing'])
        self.initialization_receipt.update(
            architecture=cfg['architecture'], mixing=cfg['mixing'],
            dispatch='uniform', router_initialization='zero_logits',
            query='normalized_history' if cfg['mixing']=='adaptive' else None)
        self.fixed_weights = None  # Evaluation only. Never fitted on evaluation cases.

    def forward(self, prefix, *, intervention=None, force_uniform=False):
        t = prefix.size(1)
        state = self.history_states(prefix)[:, -1]
        # Under uniform dispatch the centered prefix terms cancel exactly.
        # Taking the current state directly avoids allocating unused slots.
        if self.control in ('e1','e2','e3','e4'):
            i = int(self.control[-1])-1
            return self.head(self.experts[i](state)), {}
        responses = torch.stack([expert(state) for expert in self.experts], 1)
        if force_uniform or self.control == 'uniform':
            weights = state.new_full((len(state),4), .25)
        elif self.control == 'step_mean':
            if self.fixed_weights is None:
                raise RuntimeError('Independent calibration required')
            weights = self.fixed_weights[t].expand(len(state),-1)
        elif self.control in ('primary','shuffled'):
            weights = self.router(state, responses, t)
            if self.control == 'shuffled':
                weights = weights.roll(1,0)
        else:
            raise ValueError(self.control)
        if intervention is not None:
            weights = intervention(weights)
        if weights.shape != (len(state),4):
            raise ValueError('One four-way mixture required per episode')
        mixed = (weights.unsqueeze(-1)*responses).sum(1)
        d = state.new_full((1,t+1,4),1/(t+1)).expand(len(state),-1,-1)
        return self.head(mixed), dict(g=weights, responses=responses.unbind(1),
            dispatch=d, slots=state[:,None].detach().expand(-1,4,-1),
            combine=weights[:,None].detach())

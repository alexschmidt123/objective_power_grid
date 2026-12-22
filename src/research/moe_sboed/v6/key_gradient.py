"""Isolate the expert-response key gradient. Values and history queries remain live."""
from .expert_gate import ExpertGate, LocationExpertGate
from .history_soft_moe import LocationSoftMoE


class DetachedKeyGate(ExpertGate):
    def forward(self, state, responses, t):
        # The original responses still enter the weighted sum in the parent policy.
        return super().forward(state, responses.detach(), t)


class DetachedKeyPolicy(LocationExpertGate):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__(model, horizon, uniform, cfg)
        if cfg['mixing'] != 'adaptive' or cfg.get('key_gradient') != 'stop':
            raise ValueError('Expected the adaptive gate with detached keys')
        self.router = DetachedKeyGate(horizon, cfg['token_width'], 'adaptive')
        self.initialization_receipt['key_gradient'] = 'stop'


def location_policy(model, horizon, uniform, cfg):
    if uniform:
        assert cfg['mixing'] == 'uniform' and 'key_gradient' not in cfg
        return LocationSoftMoE(model,horizon,uniform,cfg)
    assert cfg['mixing'] == 'adaptive'
    if 'key_gradient' in cfg:
        return DetachedKeyPolicy(model,horizon,uniform,cfg)
    return LocationExpertGate(model,horizon,uniform,cfg)

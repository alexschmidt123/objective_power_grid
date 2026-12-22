"""Puigcerver et al. Soft MoE routing on the ordered sBOED history tokens."""
from .history_soft_moe import LocationSoftMoE
from .soft_moe import SoftRouter


class NormalizedHistoryPolicy(LocationSoftMoE):
    """Use the normalized V-MoE router with the existing causal history policy.

    Every training arm has one fixed routing configuration. The inherited
    forward method reads the newest output token after dispatch and combine.
    No decision uses a reward comparison or an alternative policy.
    """

    def __init__(self, model, horizon, uniform, cfg):
        mode = cfg['mixing']
        if (cfg['architecture'] != 'normalized_history_soft_moe'
                or mode not in ('full', 'dispatch', 'combine', 'uniform')
                or uniform != (mode == 'uniform')):
            raise ValueError('Inconsistent normalized history policy settings')
        # Preserve the validated history encoder, expert and head initialization.
        # The historical constructor accepts only full and uniform. Its temporary
        # router is deterministic and is replaced before optimizer construction.
        base = dict(cfg, architecture='history_soft_moe',
                    mixing='uniform' if uniform else 'full')
        super().__init__(model, horizon, uniform, base)
        self.router = SoftRouter(cfg['token_width'], mode)
        self.initialization_receipt.update(
            architecture=cfg['architecture'], mixing=mode,
            router_initialization='none' if uniform else 'lecun_normal_scale_one',
            dispatch='learned' if mode in ('full', 'dispatch') else 'uniform',
            combine='learned' if mode in ('full', 'combine') else 'uniform')

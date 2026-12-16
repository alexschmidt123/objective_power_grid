"""Collaborative private-task gradients for a logical V6 design update."""
import os
from pathlib import Path
import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import main

CONFIG = Path('configs/moe_sboed/v6/collaborative_soft.yaml')


class TaskUpdate:
    def __init__(self, net, cfg, step):
        self.net = net
        self.cfg = cfg
        self.step = step
        self.count = cfg['auxiliary_prefix_batch']
        rng = torch.Generator().manual_seed(cfg['auxiliary_seed'] + step)
        self.rows = torch.randint(cfg['batch_size'], (self.count,), generator=rng)
        self.stages = torch.randint(net.horizon, (self.count,), generator=rng)
        self.parameters = list(net.experts.parameters()) + list(net.task_heads.parameters())
        if hasattr(net, 'query_projections'):
            self.parameters.extend(net.query_projections.parameters())
        if net.prospective_tasks:
            self.parameters.extend(net.head.parameters())
        self.gradients = [torch.zeros_like(p) for p in self.parameters]
        self.losses = self.gradients[0].new_zeros(4)

    def accumulate(self, path, start):
        indices = (self.rows >= start) & (self.rows < start + len(path['truth']))
        rows = self.rows[indices] - start
        if not len(rows):
            return
        device = path['truth'].device
        losses = self.net.auxiliary_losses(path, rows.to(device), self.stages[indices].to(device),
                                          self.cfg['auxiliary_discount'])
        weight = len(rows) / self.count
        self.losses.add_(losses.detach(), alpha=weight)
        objective = losses @ losses.new_tensor(self.cfg['task_weights'])
        for dst, grad in zip(self.gradients, torch.autograd.grad(weight*objective, self.parameters)):
            dst.add_(grad)

    @torch.no_grad()
    def apply(self):
        guided = self.step <= self.cfg['guided_updates']
        multiplier = 1. if guided else self.cfg['joint_auxiliary_multiplier']
        cap = self.cfg['guided_gradient_cap'] if guided else self.cfg['joint_auxiliary_cap']
        design_norm = torch.stack([p.grad.norm() for p in self.net.design_parameters()
                                   if p.grad is not None]).norm()
        aux_norm = torch.stack([g.norm() for g in self.gradients]).norm()
        if not torch.isfinite(torch.stack([design_norm, aux_norm])).all():
            raise FloatingPointError("Nonfinite design or auxiliary gradient before clipping")
        scale = min(multiplier, float(cap * design_norm / (aux_norm + 1e-12)))
        for p, grad in zip(self.parameters, self.gradients):
            if p.grad is None:
                p.grad = grad * scale
            else:
                p.grad.add_(grad, alpha=scale)
        return dict(losses=self.losses.tolist(), scale=scale, prefixes=self.count,
                    unscaled_gradient_norm=float(aux_norm), direct_gradient_norm=float(design_norm))


if __name__ == '__main__':
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    main(CONFIG, CollaborativeSoft, route_flag='--collaborative-soft',
         additional_configs=(CONFIG.with_name('collaborative_task_init_effect_router.yaml'),
                             CONFIG.with_name('collaborative_shared_features.yaml'),
                             CONFIG.with_name('collaborative_action_discrimination.yaml'),
                             CONFIG.with_name('collaborative_quadratic_routing.yaml'),
                             CONFIG.with_name('collaborative_prospective_tasks.yaml'),
                             CONFIG.with_name('collaborative_shared_features_crossfit_credit.yaml'),
                             CONFIG.with_name('collaborative_shared_features_uniform_design.yaml'),
                             CONFIG.with_name('collaborative_soft_ba_coverage.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_joint8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t15_single_phase_8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_expert_tasks_8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_design_contribution_8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_prefix15_8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_remaining_entropy_8k.yaml'),
                             CONFIG.with_name('collaborative_soft_t30_single_phase_8k.yaml')))

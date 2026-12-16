"""Two disjoint policy-gradient updates for the from-scratch location V6."""
from pathlib import Path

import torch
from torch import nn

from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory, prefix_scores
from tools.moe_sboed.v6.collaborative_soft import TaskUpdate
from tools.moe_sboed.v6.information_experts import (
    group_stages, main, posterior_loss, spce_design_scores,
)
from tools.moe_sboed.v6.routing_schedule import completed_router_updates, expert_freeze_step, router_step
from tools.moe_sboed.v6.staged_training import streams
from tools.moe_sboed.v6.zero_query_gate import ZeroQueryActor

CONFIG = Path("configs/moe_sboed/v6/native_separate_rl_spce.yaml")


class SeparateRLActor(ZeroQueryActor):
    def __init__(self, model, horizon, uniform, cfg):
        super().__init__(model, horizon, uniform, cfg)
        self.design_sd = cfg["expert_design_logit_sd"]
        expert_freeze_step(cfg)
        if not cfg["separate_rl"] or cfg["joint_pathwise_gate"] or min(
            self.design_sd, cfg["router_sigma_start"], cfg["router_sigma_end"], cfg["deployment_sigma"]
        ) <= 0:
            raise ValueError("Separate RL requires positive exploration and distinct optimizers")

    def design_parameters(self):
        return [p for name, p in self.named_parameters() if not name.startswith(("router.", "belief."))]

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False,
             *, design_noise=None):
        x, encoded, features, record = self.design_context(state, history, t)
        if self.uniform or self.phase == "uniform" or force_uniform:
            gates = torch.full_like(features[..., 0], 0.25)
        else:
            if eps is None or sigma <= 0:
                raise ValueError("Learned routing requires case-indexed logistic-normal noise")
            before = self.probe_decodes
            inputs = self.routing_state(x, encoded, features)
            self.calls["router_probe_head_decodes"] += self.probe_decodes - before
            # Expert updates condition on exogenous routing noise. The router weights
            # are frozen, but its response to the current expert features is differentiable.
            preference = self.mean(inputs)
            gates = ((preference + sigma * eps) @ self.basis.T).softmax(-1)
            if self.phase == "expert_routed":
                record["mean_route"] = (preference.detach() @ self.basis.T).softmax(-1)
            record["inputs"] = inputs.detach()
        if intervention is not None:
            gates = intervention(gates)
        mean = self.decode_slots((gates.unsqueeze(-1) * features).flatten(-2))
        latent = mean
        if design_noise is not None:
            # Score of a fixed sampled action in pre-sigmoid coordinates. The
            # bijection's Jacobian adds no policy-parameter derivative at fixed action.
            latent = (mean + self.design_sd * design_noise).detach()
            record["design_logp"] = -0.5 * ((latent - mean) / self.design_sd).square().sum(-1)
        record.update(g=gates, encoded=encoded, responses=features.unbind(-2))
        return -4 + 8 * latent.sigmoid(), record


def expert_objective(path, scores, group):
    # Past prefix information is known before the action. Leave each episode
    # out of its stage baseline to preserve its conditional score expectation.
    past = torch.cat((torch.zeros_like(scores[:, :1]), scores[:, :-1]), 1)
    remaining = (scores[:, -1:] - past).detach().reshape(-1, group, scores.size(1))
    peers = (remaining.sum(1, keepdim=True) - remaining) / (group - 1)
    advantage = (remaining - peers).reshape_as(scores)
    logp = torch.stack([r["design_logp"] for r in path["records"]], 1)
    return -(advantage * logp).sum(1).mean()


def update_rl(net, cfg, opts, step, mode, device, micro):
    batch, group = cfg["batch_size"], cfg["credit_group"]
    if mode != "spce" or group < 2 or batch % group or micro % group:
        raise ValueError("Separate RL requires sPCE and complete independent baseline groups")
    routed = not net.uniform and router_step(cfg, step)
    learning_under_gate = not net.uniform and not routed and "expert_router_cycle" in cfg
    net.phase = "gate_only" if routed else ("expert_routed" if learning_under_gate else "uniform")
    net.requires_grad_(False)
    active = "router" if routed else "design"
    for p in opts[active].param_groups[0]["params"]:
        p.requires_grad_(True)
    if not routed:
        net.belief.requires_grad_(True)
    active_opts = ("router",) if routed else ("design", "posterior")
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    task = None if routed else TaskUpdate(net, cfg, step)
    generators = streams(device, cfg["seed"] + 100003 * step)
    completed = completed_router_updates(cfg, step - 1)
    progress = min(1., completed / max(1, cfg["joint_updates"] - 1))
    sigma = (1-progress)*cfg["router_sigma_start"] + progress*cfg["router_sigma_end"]
    stages = group_stages(cfg["seed"] + 701023 * step, net.horizon, batch // group)
    total = nll = saturated = 0.
    gate_deviation = mean_gate_deviation = 0.
    for start in range(0, batch, micro):
        n = min(micro, batch-start)
        draws = []
        for _ in range(n//group):
            truth = net.model.prior((group,), generators[0])
            def noise(width, stream):
                return torch.randn(group, net.horizon, width, generator=generators[stream],
                                   device=device, dtype=truth.dtype)
            draws.append((truth, noise(1, 1), noise(3, 2),
                          net.model.prior((group, cfg["contrasts"]), generators[3]),
                          noise(net.model.design_dim, 4) if not routed else None))
        truth, obs, eps, neg, design_noise = [torch.cat(x) if x[0] is not None else None for x in zip(*draws)]
        net.belief.requires_grad_(False)
        with torch.set_grad_enabled(not routed):
            path = trajectory(net, truth, obs, eps, sigma, design_noise=design_noise)
        if routed:
            sampled = stages[start//group:(start+n)//group]
            index = torch.as_tensor(sampled, device=device).repeat_interleave(group)
            with torch.no_grad():
                prefix = truth.new_zeros(n, neg.size(1)+1)
                suffix = torch.zeros_like(prefix)
                terminal, _ = spce_design_scores(net, path, neg, factual_split=(index, prefix, suffix))
                credit = grouped_credit(net, path, eps, sigma, [s for s in sampled for _ in range(group)],
                                        mode, neg, factual_log_sums=(prefix, suffix))
            rows = torch.arange(n, device=device)
            state = torch.stack([r["inputs"] for r in path["records"]], 1)[rows, index]
            direction = eps[rows, index] * credit[:, None] * (net.horizon / sigma)
            objective = -(net.mean(state) * direction).sum(-1).mean()
        else:
            with torch.no_grad():
                scores = prefix_scores(net, path, mode, neg)
                terminal = scores[:, -1]
            objective = expert_objective(path, scores, group)
            if learning_under_gate and (step <= 5 or step % 25 == 0):
                with torch.no_grad():
                    gates = torch.stack([r["g"] for r in path["records"]])
                    means = torch.stack([r["mean_route"] for r in path["records"]])
                    gate_deviation += (gates - .25).abs().mean().item() * n/batch
                    mean_gate_deviation += (means - .25).abs().mean().item() * n/batch
            task.accumulate(path, start)
            net.belief.requires_grad_(True)
            fit = posterior_loss(net, path)
            (fit * n/batch).backward()
            nll += fit.item() * n/batch
        (objective * n/batch).backward()
        total += terminal.sum().item()/batch
        saturated += (terminal > terminal.new_tensor(.99*(cfg["contrasts"]+1)).log()).sum().item()
    auxiliary = task.apply() if task is not None else None
    norms = {}
    for key in active_opts:
        opt = opts[key]
        norms[key] = nn.utils.clip_grad_norm_(opt.param_groups[0]["params"], cfg["group_gradient_cap"],
                                              error_if_nonfinite=True).item()
        opt.step()
    if step % cfg["decay_every"] == 0:
        for opt in opts.values():
            for pg in opt.param_groups:
                pg["lr"] *= cfg["lr_decay"]
    result = dict(update=step, phase=net.phase, spce_or_ba=total, posterior_nll=None if routed else nll,
                  raw_gradient_norm=norms, training_contrasts=cfg["contrasts"],
                  terminal_true_particle_mass_above_99pct_fraction=saturated/batch)
    if learning_under_gate and (step <= 5 or step % 25 == 0):
        result.update(sampled_gate_mean_abs_deviation=gate_deviation,
                      noise_free_gate_mean_abs_deviation=mean_gate_deviation)
    if auxiliary is not None:
        result["auxiliary"] = auxiliary
    return result


if __name__ == "__main__":
    main(CONFIG, SeparateRLActor, route_flag="--separate-rl", update_fn=update_rl,
         additional_configs=(CONFIG.with_name("native_interleaved_rl_spce.yaml"),))

"""Map sequential and interleaved V6 schedules to the original expert/router update budgets."""


def expert_freeze_step(cfg):
    expert_budget = cfg["uniform_updates"]
    cycle = cfg.get("expert_router_cycle")
    if cycle is None:
        return expert_budget
    expert, router = cycle
    if min(expert, router) < 1 or expert_budget % expert:
        raise ValueError("Expert updates must fill complete expert/router cycles")
    used_router = expert_budget // expert * router
    if used_router >= cfg["joint_updates"]:
        raise ValueError("Reserve at least one router-only update after the cycles")
    # The last cycle ends in router updates. Freeze immediately after its last expert update.
    return expert_budget + used_router - router


def completed_router_updates(cfg, step):
    cycle = cfg.get("expert_router_cycle")
    if cycle is None:
        return max(0, step - cfg["uniform_updates"])
    expert, router = cycle
    end = expert_freeze_step(cfg)
    cycles, offset = divmod(min(step, end), expert + router)
    return cycles * router + max(0, offset - expert) + max(0, step - end)


def router_step(cfg, step):
    return completed_router_updates(cfg, step) > completed_router_updates(cfg, step-1)


def profile_steps(cfg):
    if "expert_router_cycle" not in cfg:
        return {phase: range(start, start+3) for phase, start in
                (("uniform", 1), ("joint", cfg["uniform_updates"]+1)) if cfg[phase+"_updates"]}
    # Sample three updates of each actual optimizer even when they are interleaved.
    examples = {"uniform": [], "joint": []}
    for step in range(1, cfg["uniform_updates"] + cfg["joint_updates"] + 1):
        key = "joint" if router_step(cfg, step) else "uniform"
        if len(examples[key]) < 3:
            examples[key].append(step)
        if all(len(steps) == 3 for steps in examples.values()):
            break
    # Small test schedules may have fewer than three updates of a given kind.
    return {key: (steps * 3)[:3] for key, steps in examples.items() if steps}

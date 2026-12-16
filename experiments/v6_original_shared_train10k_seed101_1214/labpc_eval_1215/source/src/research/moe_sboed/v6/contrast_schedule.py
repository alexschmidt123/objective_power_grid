"""Microbatches for exact prior sPCE with optional additional contrasts late in training."""
def blocks(episodes, micro, contrasts):
    return [(min(micro, episodes - start), contrasts) for start in range(0, episodes, micro)]


def contrast_plan(settings, smoke):
    batch = settings["batch_size"]
    base = settings["contrasts"]
    micro = settings["microbatch_size"]
    schedule = settings.get("dense_contrasts")
    if schedule:
        after = schedule["after_updates"]
        episodes = schedule["episodes_per_update"]
        dense = schedule["contrasts"]
        dense_micro = schedule["microbatch_size"]
        if (settings["objective"] != "terminal_spce_local_precision"
                or not 0 < after < settings["updates"] or not 0 < episodes < batch
                or not dense > base > 0 or not 0 < dense_micro <= episodes):
            raise ValueError("Invalid dense contrast schedule")
    if smoke:
        batch, micro, base = 8, 4, 16
        if schedule:
            after, episodes, dense, dense_micro = 1, 2, 128, 1
    ordinary = blocks(batch, micro, base)
    if not schedule:
        return ordinary, ordinary, settings["updates"]
    late = blocks(batch - episodes, micro, base) + blocks(episodes, dense_micro, dense)
    return ordinary, late, after

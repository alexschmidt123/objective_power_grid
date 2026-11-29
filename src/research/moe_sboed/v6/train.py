"""Config-driven independent location V6 training on a single allocated GPU."""
import time
START = time.monotonic()

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import subprocess

import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.objective import cumulative_likelihood, scores
from src.research.moe_sboed.v6.policy import build_policy, METHODS
from src.research.moe_sboed.v6.contrast_schedule import contrast_plan
from src.results.run_directory import allocate_run


def put_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train(args, cfg, out):
    if cfg["training"]["objective"] == "vsoed_gmm_i":
        from src.research.moe_sboed.v6.variational import train_native
        return train_native(args, cfg, out, START)
    if not torch.cuda.is_available() and not args.smoke:
        raise RuntimeError("Training requires a Slurm GPU allocation with CUDA")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings = cfg["training"]
    horizon, seed = cfg["horizon"], cfg["seed"]
    shared_ac = settings["objective"] == "shared_variational_actor_critic"
    posterior_mixture = settings["objective"] == "terminal_variational_mixture"
    if posterior_mixture:
        from src.research.moe_sboed.v6 import posterior_mixture as mixture
        if cfg["architecture"] != "posterior_mixture_moe" or settings["contrasts"] or settings.get("dense_contrasts"):
            raise ValueError("Posterior mixture uses zero training contrasts")
    if shared_ac:
        from src.research.moe_sboed.v6 import shared_actor_critic
        ac = settings["shared_actor_critic"]
        shared_actor_critic.validate(ac)
        if (cfg.get("architecture") != "observed_history_moe" or args.method not in METHODS[:2]
                or settings["contrasts"] != 0 or settings.get("dense_contrasts")):
            raise ValueError("Shared actor-critic requires the observed-history pair and zero contrasts")
    if settings["initialization"] != "from_scratch" or settings["objective"] not in ("terminal_spce", "terminal_sace", "terminal_spce_local_precision", "shared_variational_actor_critic", "terminal_variational_mixture"):
        raise ValueError("Expected a supported from-scratch training objective")
    batch, micro, contrasts = (settings[k] for k in ("batch_size", "microbatch_size", "contrasts"))
    if batch % micro:
        raise ValueError("Effective batch must be divisible by microbatch size")
    if args.smoke:
        batch, micro, contrasts = 8, 4, 0 if shared_ac or posterior_mixture else 16
    if shared_ac or posterior_mixture:
        early_blocks = late_blocks = [(micro, 0)] * (batch // micro)
        switch_after = settings["updates"]
    else:
        early_blocks, late_blocks, switch_after = contrast_plan(settings, args.smoke)
    target = 2 if args.smoke else settings["updates"]
    bench = LocationFinding(cfg)
    torch.manual_seed(seed)
    model = build_policy(args.method, cfg, bench).to(device)
    joint_provider = cfg.get("architecture") == "fresh_history_query"
    if joint_provider:
        from src.research.moe_sboed.v6.history_query import training_prefix, update_posterior
        from src.research.moe_sboed.v6.objective import trajectory
        from src.research.engine import logmeanexp
        provider_optimizer = torch.optim.Adam(model.posterior.parameters(), lr=cfg["provider"]["lr"])
        prefix_rng = torch.Generator(device=device).manual_seed(cfg["provider"]["prefix_seed"])
    actor_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(actor_params, lr=settings["learning_rate"], betas=tuple(settings["adam_betas"]))
    rng = torch.Generator(device=device).manual_seed(seed)
    precision_aux = settings["objective"] == "terminal_spce_local_precision"
    if precision_aux:
        from src.research.moe_sboed.v6.local_precision import training_terms
        precision_weight = float(settings["local_precision_weight"])
        if not math.isfinite(precision_weight) or precision_weight <= 0 or cfg["system"] != "location_finding":
            raise ValueError("Invalid location precision auxiliary")
    adaptive = settings["objective"] == "terminal_sace"
    if adaptive:
        from src.research.moe_sboed.v6.adaptive_contrast import adaptive_scores
        proposal = settings["proposal"]
        proposal_rng = torch.Generator(device=device).manual_seed(seed + 1000003)
    props = torch.cuda.get_device_properties(device) if device.type == "cuda" else None
    manifest = dict(method=args.method, implementation="moe_sboed_v6", seed=seed,
                    horizon=horizon, experts=len(model.experts), initialization="from_scratch",
                    architecture=cfg.get("architecture", "residual_sum"), parameters=sum(p.numel() for p in model.parameters()), train_contrasts=contrasts,
                    effective_batch=batch, microbatch=micro, target_updates=target,
                    objective=settings["objective"], device=str(device), dtype="float64", config_sha256=sha(args.config), smoke=args.smoke,
                    git_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu=props.name if props else None, gpu_memory_bytes=props.total_memory if props else None, job_id=os.getenv("SLURM_JOB_ID"),
                    array_task=os.getenv("SLURM_ARRAY_TASK_ID"), node=os.uname().nodename)
    if cfg.get("architecture") == "scientific_role_moe":
        manifest.update(loaded_checkpoints=[], belief="16-component Gaussian sum, local EKF",
                        gradient_clip=settings["gradient_clip"])
    if settings.get("dense_contrasts"):
        manifest["contrast_schedule"] = dict(switch_after_updates=switch_after,
                                             early_blocks=early_blocks, late_blocks=late_blocks)
    if precision_aux:
        manifest.update(local_precision_weight=precision_weight, loaded_checkpoints=[])
    if shared_ac:
        manifest.update(loaded_checkpoints=[], added_parameters=0, shared_actor_critic=ac)
    if posterior_mixture:
        manifest.update(loaded_checkpoints=[], prefix_fit_weight=1.0, gradient_clip=settings["gradient_clip"],
                        expert_initialization=model.expert_initialization)
    if joint_provider:
        manifest.update(dtype="float32 policy and posterior; float64 physical trajectories and sPCE",
                        loaded_checkpoints=[], provider_warmup_updates=0,
                        posterior_training="one simulator-labeled prefix per on-policy episode per update")
    put_json(out/"manifest.json", manifest)
    print(json.dumps(manifest), flush=True)
    likelihood = cumulative_likelihood if args.smoke or shared_ac or posterior_mixture else torch.compile(cumulative_likelihood, fullgraph=True)
    contrast_draws = 0
    update = 0
    terminal_loss = None
    update_seconds = 0.
    deadline = START + settings["limit_seconds"]
    with (out/"train_metrics.jsonl").open("a", buffering=1) as log:
        while update < target and time.monotonic() + max(60, 1.5 * update_seconds) < deadline:
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            if shared_ac:
                ac_sums = loss_sum.new_zeros(4)
            if precision_aux or posterior_mixture:
                terms_sum = loss_sum.new_zeros(2)
            if joint_provider:
                prefixes, labels = [], []
            active_blocks = early_blocks if update < switch_after else late_blocks
            for micro, contrasts in active_blocks:
                truth = torch.randn(micro, 4, generator=rng, dtype=torch.float64, device=device)
                negatives = torch.randn(micro, contrasts, 4, generator=rng, dtype=torch.float64, device=device)
                noise = torch.randn(micro, horizon, generator=rng, dtype=torch.float64, device=device)
                if shared_ac:
                    exploration = torch.randn(micro, horizon, 2, generator=rng, dtype=truth.dtype, device=device)
                    ac_loss, metrics = shared_actor_critic.training_terms(bench, model, truth, noise, exploration, ac)
                    values = -ac_loss
                    ac_sums += metrics.sum(0) / batch
                elif posterior_mixture:
                    terminal, prefix = mixture.training_terms(bench, model, truth, noise)
                    values = terminal + prefix
                    terms_sum += torch.stack((terminal.detach().sum(), prefix.detach().sum())) / batch
                elif joint_provider:
                    actions, obs = trajectory(bench, model, truth, noise)
                    ll = likelihood(bench, torch.cat((truth[:,None], negatives),1), actions, obs)
                    values = ll[:,0] - logmeanexp(ll)
                    prefixes.append(training_prefix(actions, obs, prefix_rng))
                    labels.append(truth.float())
                elif precision_aux:
                    contrastive, precision = training_terms(bench, model, truth, negatives, noise, likelihood)
                    values = contrastive + precision_weight * precision
                    terms_sum += torch.stack((contrastive.detach().sum(), precision.detach().sum())) / batch
                elif adaptive:
                    choose_prior = torch.rand(micro, contrasts, 2, device=device, generator=proposal_rng) < proposal["prior_fraction"]
                    values = adaptive_scores(bench, model, truth, negatives, noise, choose_prior,
                                             proposal["prior_fraction"], proposal["min_scale"], likelihood)
                else:
                    values = scores(bench, model, truth, negatives, noise, likelihood)
                loss = -values.sum() / batch
                loss.backward()
                loss_sum += loss.detach()
            terminal_loss = loss_sum.item()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), ac["gradient_clip"] if shared_ac else settings.get("gradient_clip", math.inf), error_if_nonfinite=True)
            if not math.isfinite(terminal_loss):
                raise FloatingPointError("Nonfinite training objective")
            optimizer.step()
            if joint_provider:
                provider_nll = update_posterior(model.posterior, provider_optimizer, torch.cat(prefixes), torch.cat(labels))
            contrast_draws += sum(n * k for n, k in active_blocks)
            update += 1
            if update % settings["decay_every"] == 0:
                for group in optimizer.param_groups:
                    group["lr"] *= settings["lr_decay"]
            if device.type == "cuda":
                torch.cuda.synchronize()
            update_seconds = time.monotonic() - tick
            if update <= 2 or update % 25 == 0:
                row = dict(update=update, gradient_norm=norm.item(),
                           update_seconds=update_seconds, elapsed_seconds=time.monotonic()-START)
                if settings.get("dense_contrasts"):
                    row["contrast_draws_per_update"] = sum(n*k for n,k in active_blocks)
                if joint_provider:
                    row["provider_nll"] = provider_nll
                if shared_ac:
                    row.update(zip(("variational_return", "actor_loss", "critic_loss", "posterior_nll"), ac_sums.tolist()))
                elif posterior_mixture:
                    row["terminal_variational_gain"], row["prefix_log_density"] = terms_sum.tolist()
                elif precision_aux:
                    row["spce"], row["local_precision"] = terms_sum.tolist()
                    row["training_objective"] = -terminal_loss
                else:
                    row["sace" if adaptive else "spce"] = -terminal_loss
                print(json.dumps(row), file=log)
                if update <= 2 or update % 250 == 0:
                    print(json.dumps(row), flush=True)
            if not args.smoke and update in settings.get("development_updates", ()):
                milestone = out / "development" / str(update)
                milestone.mkdir(parents=True)
                save_model(milestone, model, manifest, update)
            if update == 1 or update % settings["checkpoint_every"] == 0:
                save_model(out, model, manifest, update)
                put_json(out/"status.json", dict(status="running", completed_updates=update))
    if update:
        save_model(out, model, manifest, update)
    status = "smoke_complete" if args.smoke and update==target else "complete" if update==target else "time_limited"
    cpu = resource.getrusage(resource.RUSAGE_SELF)
    provider_budget = dict(provider_updates=update, provider_labeled_prefixes=update*batch,
                           provider_pretraining_episodes=0) if joint_provider else {}
    if posterior_mixture:
        provider_budget.update(supervised_history_prefixes=update*batch*horizon)
    if shared_ac:
        provider_budget.update(shared_optimizer_steps=update, supervised_history_prefixes=update*batch*horizon)
    put_json(out/"budget.json", dict(**provider_budget, updates=update, fresh_training_episodes=update*batch,
             simulated_observations=update*batch*horizon, contrast_stage_likelihoods=contrast_draws*horizon,
             inherited_episodes=0, elapsed_seconds=time.monotonic()-START, cpu_seconds=cpu.ru_utime+cpu.ru_stime,
             peak_rss_kib=cpu.ru_maxrss, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None))
    put_json(out/"status.json", dict(status=status, completed_updates=update, target_updates=target,
             evaluation="pending_original_bank" if not args.smoke else "smoke_only"))
    print(out, status, update, flush=True)


def save_model(out, model, manifest, update):
    tmp = out/"checkpoint.tmp"
    torch.save(dict(manifest=manifest, update=update, state_dict=model.state_dict()), tmp)
    tmp.replace(out/"checkpoint.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--moe-sboed-v6", action="store_true", required=True)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if cfg["implementation"] != "moe_sboed_v6" or cfg["system"] != "location_finding" or args.seed != cfg["seed"]:
        parser.error("V6 location config and matching seed required")
    name = args.config.stem + ("_smoke" if args.smoke else "")
    out = allocate_run(args.experiments, name, cfg["horizon"], [args.method])
    shutil.copyfile(args.config, out/"config_snapshot.yaml")
    print("OUTPUT", out, flush=True)
    put_json(out/"status.json", dict(status="initializing"))
    try:
        train(args, cfg, out)
    except BaseException as exc:
        put_json(out/"status.json", dict(status="failed", error=repr(exc)))
        raise


if __name__ == "__main__":
    main()

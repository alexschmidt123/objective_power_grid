"""One prespecified, paired, from-scratch information-split pilot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import math
import os
import platform
import resource
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.evaluate import ARCHIVE, PROTOCOL, require_originals
from src.research.moe_sboed.v6.information_split import (
    PredictivePartition, TwoExpertPolicy, losses, own_information, rollout)
from src.research.moe_sboed.v6.train import sha
from src.results.run_directory import allocate_run
from tools.moe_sboed.v6.level2_pilot import make_prefix

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARMS = ("conventional", "information_split")


def timer():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def interval(data):
    data = np.asarray(data, dtype=float)
    mean = float(data.mean())
    se = float(data.std(ddof=1) / np.sqrt(len(data)))
    return {"mean": mean, "mcse": se, "paired_or_case_95": [mean - 1.96*se, mean + 1.96*se]}


def train(arm, cfg, base, bench, split, out):
    torch.manual_seed(base["seed"])
    policy = TwoExpertPolicy(base["horizon"]).to(DEVICE)
    initial = out / f"{arm}_initial.pt"
    # Paired initialization is verified tensor-by-tensor by the caller.
    torch.save(policy.state_dict(), initial)
    opt = torch.optim.Adam(policy.parameters(), lr=base["training"]["learning_rate"],
                           betas=tuple(base["training"]["adam_betas"]))
    data_rng = torch.Generator().manual_seed(base["seed"] + 1)
    aux_rng = torch.Generator().manual_seed(base["seed"] + 2)
    batch, T = cfg["episodes"], base["horizon"]
    trace = []
    if DEVICE.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = timer()
    for update in range(cfg["updates"]):
        particles = bench.sample((batch, 1 + base["training"]["contrasts"]), data_rng).to(DEVICE)
        noise = torch.randn(batch,T,dtype=torch.double,generator=data_rng).to(DEVICE)
        aux_noise = torch.randn(batch,cfg["aux_outcomes"],dtype=torch.double,generator=aux_rng).to(DEVICE)
        stage = update % T
        global_loss, auxiliary = losses(bench, policy, particles, noise, stage,
                                       split if arm == "information_split" else None, aux_noise)
        loss = global_loss
        if auxiliary is not None:
            loss = loss + cfg["aux_weight_per_term"] * sum(auxiliary)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {arm} loss at {update}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        trace.append([global_loss.item()] + ([] if auxiliary is None else [v.item() for v in auxiliary]))
        if (update + 1) % 60 == 0:
            print(arm, "updates", update+1, flush=True)
    elapsed = timer() - started
    checkpoint = out / f"{arm}_terminal.pt"
    torch.save(policy.state_dict(), checkpoint)
    np.save(out / f"{arm}_losses.npy", trace)
    return policy.eval(), dict(seconds=elapsed, peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else None,
                               process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                               parameters=sum(p.numel() for p in policy.parameters()),
                               checkpoint_sha256=sha(checkpoint))


@torch.inference_mode()
def assess_roles(policies, cfg, bench, split, out, T):
    gen = torch.Generator().manual_seed(193014)
    rows = []
    for stage in cfg["diagnostic_stages"]:
        for i in range(cfg["diagnostic_histories_per_stage"]):
            x,y = make_prefix(bench, stage, gen)
            x,y = x.to(DEVICE),y.to(DEVICE)
            tokens = torch.cat((bench.encode_action(x),y/bench.obs_scale),-1)[None]
            parts = bench.sample((cfg["diagnostic_particles"],),gen).to(DEVICE)
            means,_ = bench.propagate(parts[:,None],None,x)
            lw = bench.log_likelihood(y,means).sum(-1)
            p = lw.softmax(-1)
            z = split.labels(bench,parts)
            ix = torch.multinomial(p.cpu(),cfg["diagnostic_outcomes"],replacement=True,generator=gen)[None].to(DEVICE)
            noise = torch.randn(ix.shape,dtype=torch.double,generator=gen).to(DEVICE)
            row = dict(stage=stage,case=i,ess=1/p.square().sum().item(),group1_mass=p[z].sum().item())
            for arm,model in policies.items():
                _,own,gates = model(tokens,T-stage)
                actions = bench.feasible(own, list(x), T)
                b,w,_ = own_information(bench,actions,parts[None],lw[None],z[None],ix,noise)
                row[arm] = dict(b=b.mean(-1)[0].tolist(), w=w.mean(-1)[0].tolist(),
                                gate=gates[0,0].item())
            rows.append(row)
    save(out / "common_history_expert_diagnostics.json", rows)
    summary = {"n": len(rows),"ess_min":min(r["ess"] for r in rows),
               "ess_median":float(np.median([r["ess"] for r in rows]))}
    for arm in policies:
        b,w = [np.array([r[arm][key] for r in rows]) for key in ("b","w")]
        summary[arm] = dict(between=b.mean(0).tolist(),within=w.mean(0).tolist(),
                            discrimination_advantage=interval(b[:,0]-b[:,1]),
                            refinement_advantage=interval(w[:,1]-w[:,0]))
    return summary


@torch.inference_mode()
def evaluate(model, bench, bank, scorer, lock, out, arm):
    truth,noise,contrasts = bank
    actions,obs,_,gates = rollout(bench,model,truth,noise)
    @torch.inference_mode()
    def score_batch(start):
        sl = slice(start,start+16)
        records = dict(truth=truth[sl],actions=actions[sl].unbind(1),observations=obs[sl].unbind(1))
        curve,_ = scorer(bench,records,contrasts,lock["chunk"],truth.device)
        return curve[:,-1].numpy()

    starts = range(0,len(truth),16)
    if DEVICE.type == "cpu":
        torch.set_num_threads(1)
        with ThreadPoolExecutor(max_workers=int(os.environ.get("SLURM_CPUS_PER_TASK","1"))) as pool:
            values = np.concatenate(list(pool.map(score_batch,starts)))
    else:
        values = np.concatenate([score_batch(i) for i in starts])
    if values.shape != (lock["cases"],) or not np.isfinite(values).all() or np.max(values)>math.log1p(lock["contrasts"])+1e-9:
        raise ValueError("Frozen evaluator returned invalid values")
    np.savez(out / f"{arm}_canonical.npz",eig_nats=values,gate1=gates[:,:,0].cpu().numpy())
    g = gates[:,:,0]
    return values,dict(mean=g.mean().item(),stage_means=g.mean(0).tolist(),
                       mean_within_stage_sd=g.std(0).mean().item(),
                       mean_entropy_nats=(-(gates * gates.clamp_min(1e-300).log()).sum(-1)).mean().item())


def measure_design_time(directory, base):
    """One CPU thread, prebuilt history for design latency, sequential simulator for episode latency."""
    if DEVICE.type != "cpu":
        raise RuntimeError("The CPU timing protocol requires a CPU allocation")
    torch.set_num_threads(1)
    T = base["horizon"]
    bench = LocationFinding(base)
    gen = torch.Generator().manual_seed(900131)
    truth = bench.sample((64,),gen)
    noise = torch.randn(64,T,dtype=torch.double,generator=gen)
    results = {}
    with torch.inference_mode():
        for arm in ARMS:
            model = TwoExpertPolicy(T).eval()
            model.load_state_dict(torch.load(directory/f"{arm}_terminal.pt",map_location="cpu"))
            _,_,tokens,_ = rollout(bench,model,truth,noise)
            def next_design(h,stage):
                logits,_,_ = model(h,T-stage)
                return bench.feasible(logits,[],T)
            for _ in range(4):
                next_design(tokens[:1,:T-1],T-1)
                rollout(bench,model,truth[:1],noise[:1])
            times = {}
            for stage in (0,T//2,T-1):
                history = tokens[:1,:stage].contiguous()
                samples = []
                for _ in range(9):
                    start = time.perf_counter()
                    for _ in range(50):
                        next_design(history,stage)
                    samples.append((time.perf_counter()-start)/50)
                times[str(stage)] = float(np.median(samples))
            def episode_time(batch,count):
                samples = []
                for _ in range(count):
                    start = time.perf_counter()
                    rollout(bench,model,truth[:batch],noise[:batch])
                    samples.append(time.perf_counter()-start)
                return float(np.median(samples))
            results[arm] = dict(design_seconds_by_stage=times,episode_seconds=episode_time(1,30),
                                episodes_per_second_at_batch_64=64/episode_time(64,15))
    save(directory/"inference_timing.json",dict(arms=results,cpu_threads=1,hardware=platform.node(),
                                               job=os.environ.get("SLURM_JOB_ID")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--information-split-study",action="store_true",required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--experiments",type=Path,default=Path("experiments"))
    parser.add_argument("--bank-dir",type=Path,default=ARCHIVE/"evaluation")
    parser.add_argument("--measure-design-time",type=Path,metavar="RUN_DIRECTORY")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    basefile = Path(cfg["base"])
    if sha(basefile) != cfg["base_sha256"]:
        raise ValueError("Location configuration differs from frozen base")
    base = yaml.safe_load(basefile.read_text())
    if args.measure_design_time:
        measure_design_time(args.measure_design_time,base)
        return
    lock = json.loads(PROTOCOL.read_text())["evaluation"]
    files = require_originals(args.bank_dir,lock)
    for key in ("cases","contrasts",*files):
        if base["evaluation"][key] != lock[key]:
            raise ValueError(f"Unexpected canonical evaluation setting {key}")
    out = allocate_run(args.experiments,"information_decomposition_seed101",base["horizon"],ARMS)
    print("OUTPUT",out.resolve(),flush=True)
    if DEVICE.type == "cpu":
        torch.set_num_threads(min(16,int(os.environ.get("SLURM_CPUS_PER_TASK","1"))))
    bench = LocationFinding(base)
    result = dict(config=cfg, base=base, job=os.environ.get("SLURM_JOB_ID"), hardware=torch.cuda.get_device_name() if DEVICE.type == "cuda" else platform.node(),
                  device=DEVICE.type, cpu_count=os.environ.get("SLURM_CPUS_PER_TASK"),
                  revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  eval_lock=lock,training={},canonical={},gates={})
    (out/"config_snapshot.yaml").write_bytes(args.config.read_bytes())
    spec = importlib.util.spec_from_file_location("original_location_evaluator",files["scorer_sha256"])
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    gen = torch.Generator().manual_seed(91751)
    lo,hi = bench.design_bounds
    start = timer()
    probes = torch.quasirandom.SobolEngine(bench.action_dim,scramble=True,seed=91750).draw(cfg["reference_designs"]).double().to(DEVICE)
    split,explained = PredictivePartition.fit(bench,bench.sample((cfg["prior_fit_particles"],),gen).to(DEVICE),lo+(hi-lo)*probes)
    result["partition_fit_seconds"] = timer()-start
    check = split.labels(bench,bench.sample((4096,),gen).to(DEVICE))
    result.update(partition_explained_variance=explained,independent_group1_mass=check.double().mean().item())
    torch.save(vars(split),out/"frozen_partition.pt")
    policies = {}
    for arm in ARMS:
        policies[arm], result["training"][arm] = train(arm,cfg,base,bench,split,out)
        save(out/"progress.json",result)
    initials = [torch.load(out/f"{a}_initial.pt",map_location="cpu") for a in ARMS]
    if not all(torch.equal(initials[0][k],initials[1][k]) for k in initials[0]):
        raise RuntimeError("Initial models differ")
    start = timer()
    result["roles"] = assess_roles(policies,cfg,bench,split,out,base["horizon"])
    result["diagnostic_seconds"] = timer()-start
    save(out/"progress.json",result)
    with np.load(files["bank_sha256"],allow_pickle=False) as bank:
        tensors = [torch.tensor(bank[k],device=DEVICE,dtype=torch.double) for k in ("truth","noise","contrasts")]
    if (len(tensors[0]),len(tensors[2]),tensors[1].shape[1]) != (lock["cases"],lock["contrasts"],base["horizon"]):
        raise ValueError("Unexpected bank dimensions")
    vectors = {}
    for arm in ARMS:
        start = timer()
        vectors[arm],result["gates"][arm] = evaluate(policies[arm],bench,tensors,evaluator.contrast_scores,lock,out,arm)
        result["canonical"][arm] = dict(**interval(vectors[arm]),seconds=timer()-start)
        save(out/"progress.json",result)
        print("canonical",arm,result["canonical"][arm],flush=True)
    result["paired_eig_difference"] = interval(vectors["information_split"]-vectors["conventional"])
    save(out/"results.json",result)
    print("COMPLETE",out,flush=True)


if __name__ == "__main__":
    main()

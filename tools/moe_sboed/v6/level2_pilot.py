"""Training-only Level 2 location feasibility study. No production V6 checkpoint."""
import argparse
import json
import os
import platform
import resource
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.regional_losses import conditional_terms, information_samples
from src.research.moe_sboed.v6.train import put_json, sha
from src.results.run_directory import allocate_run
from tools.moe_sboed.v6.observed_region_audit import panel, sub_seed
from tools.moe_sboed.v6.observed_regions import posterior_draws, rng
from tools.moe_sboed.v6.region_posterior import draw_defensive


def make_prefix(bench, stage, generator):
    """One common behavior at every stage. Alternate exploration and noisy feedback."""
    truth = bench.sample((1,), generator)
    actions, obs = [], []
    for t in range(stage):
        if t % 2 == 0:
            action = torch.rand(1, 2, dtype=torch.double, generator=generator)*8-4
        else:
            best = torch.cat(obs).argmax().item()
            action = (actions[best] + torch.randn(1,2,dtype=torch.double,generator=generator)).clamp(-4, 4)
        mean, _ = bench.propagate(truth, None, action)
        response = mean + bench.sigma*torch.randn(1,1,dtype=torch.double,generator=generator)
        actions.append(action)
        obs.append(response)
    return torch.cat(actions), torch.cat(obs)


def clouds(bench, x, y, cfg, case, fold):
    trials = []
    for attempt, count in enumerate([*cfg["prior_counts"], cfg["prior_counts"][-1]]):
        defensive = attempt == len(cfg["prior_counts"])
        sample, ess = [], []
        for role, draws in enumerate((cfg["outer"], cfg["inner"])):
            g = rng(sub_seed(cfg["seed"], case, fold, attempt, role, 70))
            args = (bench, x, y, count, draws, g)
            particles, effective = (draw_defensive(*args, cfg["defensive"]) if defensive
                                    else posterior_draws(*args))
            sample.append(particles)
            ess.append(effective)
        trials.append(dict(count=count, defensive=defensive, ess=ess))
        if min(ess) >= cfg["ess_floor"]:
            return sample, trials
    return None, trials


def audit_branch(bench, x, y, anchors, outer, inner, future, first_pos, first_ll, schedule):
    """Cumulative gain under a frozen feasible open-loop continuation.
    Reuse the exact first draw for Level 2 and Level 3. All panel arms share the
    subsequent designs and noise, hence also their subsequent likelihood factors.
    """
    positive, joint = first_pos.clone(), first_ll.clone()
    for t in range(1, future.shape[-1]):
        a = schedule[len(x)+t].reshape(1,1,2)
        pos, ll = conditional_terms(bench, a, outer[None], inner[None], future[None, :, t])
        positive = positive + pos
        joint = joint + ll
    ess = joint.softmax(-1).square().sum(-1).reciprocal()[0]
    return dict(q=information_samples(positive,joint)[0].tolist(),
                half=information_samples(positive,joint[..., :len(inner)//2])[0].mean(-1).tolist(),
                terminal_ess_median=float(ess.median()), terminal_ess_p10=float(ess.quantile(.1)))


def main(args):
    tick = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text())
    path = Path(cfg["benchmark_config"])
    if cfg["diagnostic"] != "level2_feasibility" or sha(path) != cfg["benchmark_sha256"]:
        raise ValueError("Feasibility pilot requires the frozen benchmark config")
    base = yaml.safe_load(path.read_text())
    bench = LocationFinding(base)
    horizon = base["horizon"]
    out = allocate_run(args.experiments, args.config.stem, horizon, ["moe-sboed"])
    print("OUTPUT", out.resolve(), flush=True)
    shutil.copyfile(args.config, out/"config_snapshot.yaml")
    anchors = panel(bench, cfg["actions"], cfg["seed"])
    schedule = panel(bench, horizon, cfg["seed"]+1)
    put_json(out/"manifest.json",dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        config_sha256=sha(args.config), bank="fresh training-only draws; separate from evaluation",
        job=os.getenv("SLURM_JOB_ID"), host=platform.node(), threads=torch.get_num_threads(), torch=str(torch.__version__),
        anchors=anchors.tolist(), continuation=schedule.tolist()))
    data, cache = [], {}
    clocks = {s:0. for s in ("prefix","posterior","one_step","continuation","analysis","probe")}
    for t in cfg["prefix_lengths"]:
        for i in range(cfg["cases_per_stage"]):
            case = len(data)
            start=time.perf_counter()
            x,y=make_prefix(bench,t,rng(sub_seed(cfg["seed"],case,10)))
            clocks["prefix"]+=time.perf_counter()-start
            cached=[]
            row=dict(case=case,stage=t,index=i,actions=x.tolist(),observations=y.tolist(),folds=[],trials=[])
            for f in range(cfg["folds"]):
                start=time.perf_counter()
                sample,trials=clouds(bench,x,y,cfg,case,f)
                clocks["posterior"]+=time.perf_counter()-start
                row["trials"].append(trials)
                if sample is None:
                    row["folds"].append(None)
                    continue
                outer,inner=sample
                future=torch.randn(len(outer), horizon-t, dtype=torch.double, generator=rng(sub_seed(cfg["seed"],case,f,19)))
                start=time.perf_counter()
                pos,ll=conditional_terms(bench,anchors[None],outer[None],inner[None],future[None,:,0])
                values=information_samples(pos,ll)[0]
                record=dict(draws=values.tolist(),half=information_samples(pos,ll[...,:len(inner)//2])[0].mean(-1).tolist())
                clocks["one_step"]+=time.perf_counter()-start
                if t<horizon-1 and i in cfg["audit_indices"]:
                    start=time.perf_counter()
                    record["audit"]=audit_branch(bench,x,y,anchors,outer,inner,future,pos,ll,schedule)
                    clocks["continuation"]+=time.perf_counter()-start
                row["folds"].append(record)
                cached.append((outer,inner,future[:,0]))
            if len(cached)==cfg["folds"]:
                cache[case]=(x,y,cached)
            with (out/"prefix_profiles.jsonl").open("a") as stream:
                stream.write(json.dumps(row,allow_nan=False)+"\n")
            data.append(row)
    from tools.moe_sboed.v6.level2_statistics import analyze
    from tools.moe_sboed.v6.level2_probe import run_probe
    start=time.perf_counter()
    summary,labels=analyze(data,cfg)
    clocks["analysis"]=time.perf_counter()-start
    start=time.perf_counter()
    probe=run_probe(bench,base,cfg,data,cache,labels)
    clocks["probe"]=time.perf_counter()-start
    cpu=resource.getrusage(resource.RUSAGE_SELF)
    put_json(out/"results.json",dict(summary=summary,probe=probe,seconds=clocks,wall_seconds=time.perf_counter()-tick,
        cpu_seconds=cpu.ru_utime+cpu.ru_stime,peak_rss_kib=cpu.ru_maxrss))
    print("COMPLETE",out,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--level2-feasibility", action="store_true", required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--experiments",type=Path,default=Path("experiments"))
    main(parser.parse_args())

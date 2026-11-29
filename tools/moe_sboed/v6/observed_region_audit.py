"""Run the observed-history decision study via run.sh on a development bank."""
import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.policy import build_policy
from src.research.moe_sboed.v6.train import put_json, sha
from src.results.run_directory import allocate_run
from tools.moe_sboed.v6.observed_regions import branch_values, posterior_draws, readouts, rng, rollout_prefix
from tools.moe_sboed.v6.region_statistics import report
from tools.moe_sboed.v6.region_posterior import draw_defensive


METHODS = ("moe-sboed", "moe-sboed-uniform")
OPTIONS = ("native", "uniform_readout", "expert1", "expert2", "expert3", "expert4")
DEV_BANK = "79eec9bc550a06354d9ecc28b0ccdd3757d9ee355ebb0aca9233fb72efb71abc"


def verified(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Unexpected file checksum: {path}")
    return path


def load_models(spec, data_root, cfg, bench):
    models = {}
    for method in METHODS:
        source = spec["checkpoints"][method]
        path = verified(data_root / source["path"], source["sha256"])
        state = torch.load(path, map_location="cpu", weights_only=True)
        expected = dict(method=method, seed=cfg["seed"], horizon=cfg["horizon"],
                        architecture="observed_history_moe", objective="terminal_spce",
                        initialization="from_scratch", smoke=False, experts=4,
                        config_sha256=spec["training_config_sha256"])
        manifest = state["manifest"]
        if any(manifest.get(k) != v for k, v in expected.items()) or state["update"] != cfg["training"]["updates"]:
            raise ValueError(f"Incompatible checkpoint {path}")
        model = build_policy(method, cfg, bench)
        model.load_state_dict(state["state_dict"], strict=True)
        models[method] = model.eval()
    return models


def sub_seed(*parts):
    return int(np.random.SeedSequence(parts).generate_state(1)[0])


def panel(bench, size, seed):
    unit = torch.quasirandom.SobolEngine(bench.action_dim, scramble=True, seed=seed).draw(size, dtype=torch.float64)
    lo, hi = bench.design_bounds
    return lo + (hi - lo) * unit


def check_settings(spec, cfg, population):
    stages = spec["stages"]
    if (cfg["architecture"], cfg["training"]["objective"], cfg["system"]) != (
            "observed_history_moe", "terminal_spce", "location_finding"):
        raise ValueError("Requires the registered observed-history location sPCE training config")
    if cfg["development"]["bank_sha256"] != DEV_BANK or cfg["evaluation"]["bank_sha256"] == DEV_BANK:
        raise ValueError("Requires the separate original development bank")
    if (not stages or sorted(set(stages)) != stages or not 0 < stages[0] <= stages[-1] < cfg["horizon"]
            or not 2 <= spec["cases"] <= population or spec["cases"] % 2
            or spec["anchors"] < 2 or spec["inner_draws"] < 4 or spec["outer_draws"] < 2
            or not 1 < spec["minimum_ess_per_cloud"] <= spec["prior_particles_per_cloud"]
            or spec["continuation"] not in METHODS):
        raise ValueError("Invalid study dimensions, ESS guard or continuation policy")


@torch.inference_mode()
def run(args):
    start = time.monotonic()
    spec = yaml.safe_load(args.config.read_text())
    train_path = verified(Path(spec["training_config"]), spec["training_config_sha256"])
    cfg = yaml.safe_load(train_path.read_text())
    bench = LocationFinding(cfg)
    bank = verified(args.data_root / spec["bank"], DEV_BANK)
    models = load_models(spec, args.data_root, cfg, bench)
    with np.load(bank, allow_pickle=False) as source:
        truth, noise = [torch.from_numpy(source[k]).double() for k in ("truth", "noise")]
    check_settings(spec, cfg, len(truth))
    seed, horizon = spec["seed"], cfg["horizon"]
    ids = np.random.default_rng(seed).choice(len(truth), spec["cases"], replace=False)
    anchors = panel(bench, spec["anchors"], seed)
    out = allocate_run(args.experiments, args.config.stem, horizon, METHODS)
    print(f"OUTPUT {out.resolve()}", flush=True)
    shutil.copyfile(args.config, out / "config_snapshot.yaml")
    trace = {}
    for i, method in enumerate(METHODS):
        rows = ids[i::2]
        actions, obs = rollout_prefix(models[method], bench, truth[rows], noise[rows], max(spec["stages"]))
        trace.update({int(idx): (method, actions[j:j+1], obs[j:j+1]) for j, idx in enumerate(rows)})
    np.savez(out / "prefixes.npz", ids=ids, anchors=anchors.numpy(),
             actions=torch.cat([trace[int(idx)][1] for idx in ids]).numpy(),
             observations=torch.cat([trace[int(idx)][2] for idx in ids]).numpy())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    manifest = dict(revision=revision, diagnostic_sha256=sha(args.config), training_config_sha256=sha(train_path),
                    bank_sha256=DEV_BANK, checkpoints=spec["checkpoints"], cases=ids.tolist(),
                    behavior=[trace[int(idx)][0] for idx in ids], stages=spec["stages"],
                    reference_actions=anchors.tolist(), prefixes_sha256=sha(out / "prefixes.npz"),
                    continuation=spec["continuation"], options=OPTIONS, methods=METHODS,
                    folds=["selection", "evaluation"], seed=seed, torch=str(torch.__version__),
                    hostname=platform.node(), threads=torch.get_num_threads())
    put_json(out / "manifest.json", manifest)
    continuation = models[spec["continuation"]]
    proposal = spec.get("defensive_proposal")
    def posterior(prefix, observed, draws, generator):
        common = (bench, prefix[0], observed[0], spec["prior_particles_per_cloud"], draws, generator)
        if proposal is None:
            return posterior_draws(*common)
        return draw_defensive(*common, proposal)
    records = []
    with (out / "prefix_values.jsonl").open("x", buffering=1) as stream:
        for idx in ids:
            behavior, actions, obs = trace[int(idx)]
            for stage in spec["stages"]:
                prefix, observed = actions[:, :stage], obs[:, :stage]
                physical, weights = [], []
                for model in models.values():
                    designs, gate = readouts(model, bench, prefix, observed)
                    physical.append(designs[0])
                    weights.append(gate[0].tolist())
                candidates = torch.cat([anchors, *physical])
                row = dict(case=int(idx), stage=stage, behavior=behavior, weights=weights,
                           actions=candidates.tolist(), ess=[], folds=[])
                for fold in range(2):
                    generator = rng(sub_seed(seed, int(idx), stage, fold))
                    outer, outer_ess = posterior(prefix, observed, spec["outer_draws"], generator)
                    inner, inner_ess = posterior(prefix, observed, spec["inner_draws"], generator)
                    row["ess"].extend([outer_ess, inner_ess])
                    if min(outer_ess, inner_ess) < spec["minimum_ess_per_cloud"]:
                        row["folds"].append(None)
                        continue
                    future = torch.randn(spec["outer_draws"], horizon-stage, generator=generator, dtype=outer.dtype)
                    full, half = branch_values(bench, continuation, prefix, observed, candidates, outer, inner, future)
                    if not torch.isfinite(full).all() or not torch.isfinite(half).all():
                        raise FloatingPointError(f"Nonfinite estimate at case {idx}, stage {stage}")
                    row["folds"].append(dict(mean=full.mean(0).tolist(), half_inner_mean=half.mean(0).tolist(),
                        outer_mcse_conditional_on_particles=(full.std(0)/len(full)**0.5).tolist()))
                row["usable"] = all(fold is not None for fold in row["folds"])
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                records.append(row)
            print(f"{len(records)} prefix-stage rows", flush=True)
    results = report(records, spec, METHODS)
    results["elapsed_seconds"] = time.monotonic() - start
    results["manifest_sha256"] = sha(out / "manifest.json")
    put_json(out / "results.json", results)
    print(json.dumps(results, allow_nan=False), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for flag in ("--moe-sboed-v6", "--observed-region-audit"):
        p.add_argument(flag, action="store_true", required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=Path("."))
    p.add_argument("--experiments", type=Path, default=Path("experiments"))
    run(p.parse_args())

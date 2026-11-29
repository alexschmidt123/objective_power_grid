"""Development-only diagnostic for the independently initialized learned posterior MoE."""
import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.moe_sboed.v6.policy import build_policy
from src.research.moe_sboed.v6.posterior_mixture import component_summary, log_density, log_prior
from src.research.moe_sboed.v6.train import put_json, sha
from src.results.run_directory import allocate_run
from tools.moe_sboed.v6.scientific_role_report import summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for flag in ("--moe-sboed-v6", "--decision-region-audit"):
        parser.add_argument(flag, action="store_true", required=True)
    for arg in ("config", "run-dir", "bank-dir", "experiments"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    checkpoint = args.run_dir / "checkpoint.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    manifest = state["manifest"]
    if (manifest["architecture"], manifest["method"], manifest["expert_initialization"],
        state["update"], manifest["config_sha256"]) != (
            "posterior_mixture_moe", "moe-sboed", "independent", cfg["training"]["updates"], sha(args.config)):
        raise ValueError("Expected the completed independent learned checkpoint")
    bank = args.bank_dir / "development_validation_bank.npz"
    if sha(bank) != cfg["development"]["bank_sha256"]:
        raise ValueError("Requires the separate development bank")
    with np.load(bank) as data:
        truth, noise, negatives = [torch.from_numpy(data[k]).double() for k in ("truth","noise","contrasts")]
    bench = LocationFinding(cfg)
    model = build_policy("moe-sboed", cfg, bench)
    model.load_state_dict(state["state_dict"])
    model.eval()
    horizon = cfg["horizon"]
    h = model.start_history(noise)
    actions, observations = [], []
    for t in range(horizon):
        previous = h
        a = bench.feasible(model.design_logits(h,t), actions, horizon)
        y = bench.propagate(truth, None, a)[0] + bench.sigma * noise[:, t:t+1]
        h = model.update_history(h, torch.cat((bench.encode_action(a), y / bench.obs_scale), -1), t)
        actions.append(a)
        observations.append(y)
    variational = (log_density(model.posterior(h,horizon),truth) - log_prior(truth)).numpy()
    with np.load(args.run_dir / "development" / str(state["update"]) / "development_evaluation.npz") as data:
        import json
        receipt = json.loads(str(data["receipt"]))
        if receipt["protocol"]["bank_sha256"] != sha(bank):
            raise ValueError("Saved scores belong to another bank")
        saved = data["scores"]
    mean, chol, logits = model.posterior(previous, horizon-1)
    view = component_summary(mean, chol).asinh()
    remaining = mean.new_full((len(truth),1), 1/horizon)
    features = torch.stack([e.design_features(torch.cat((view[:,k], remaining), -1))
                            for k,e in enumerate(model.experts)], 1)
    alternatives = {"soft": actions[-1], "uniform_design":bench.feasible(model.head(features.mean(1)), actions[:-1], horizon)}
    for k in range(4):
        alternatives[f"expert{k+1}"] = bench.feasible(model.head(features[:,k]), actions[:-1],horizon)
    # One perturbed action after the same 29 observations. Reuse latent, noise and
    # contrast cloud for every intervention. The positive truth occurs exactly once.
    cases, contrasts, batch = 512, 32768, 8
    gains = {name: [] for name in alternatives}
    for i in range(0,cases,batch):
        idx = slice(i,i+batch)
        positive = truth[idx]
        particles = torch.cat((positive[:,None], negatives[None,:contrasts].expand(len(positive),-1,-1)),1)
        log_w = particles.new_zeros(particles.shape[:2])
        def ll(action, observed):
            signal = bench.propagate(particles, None, action[:,None])[0]
            return -.5 * ((observed[:,None] - signal) / bench.sigma).squeeze(-1).square()
        for a, y in zip(actions[:-1], observations[:-1]):
            log_w += ll(a[idx],y[idx])
        log_w = log_w.log_softmax(1)
        for name, options in alternatives.items():
            a = options[idx]
            y = bench.propagate(positive,None,a)[0] + bench.sigma * noise[idx,-1:]
            last = ll(a,y)
            gains[name].append((last[:,0] - torch.logsumexp(log_w + last,1)).numpy())
    gains = {k: np.concatenate(x) for k,x in gains.items()}
    out = allocate_run(args.experiments,"posterior_decision_region_audit",horizon,["moe-sboed"])
    put_json(out / "results.json", dict(checkpoint=sha(checkpoint), bank=sha(bank),
        full_cases=len(saved), development_spce=summary(saved), posterior_gain=summary(variational),
        spce_minus_posterior_gain=summary(saved-variational),
        last_stage_cases=cases, last_stage_negatives=contrasts, last_stage_gain={k:summary(v) for k,v in gains.items()},
        paired_vs_soft={k:summary(v-gains["soft"]) for k,v in gains.items()},
        last_gate_mean=logits.softmax(-1).mean(0).tolist()))
    print("OUTPUT",out,flush=True)
    print((out / "results.json").read_text(),flush=True)


if __name__ == "__main__":
    main()

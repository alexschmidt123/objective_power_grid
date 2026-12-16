"""Score inherited pathways on the production bank after the training queue exits."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path.home() / "Documents/objective_power_grid/experiments"
STUDY = ROOT / "v6_shared_prefix_spce_seed101_1216"
FROZEN = ROOT / "v6_original_shared_train10k_seed101_1214/labpc_eval_1215"
BANK = ROOT / "_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation"
os.chdir(FROZEN / "source")
sys.path[:0] = [str(STUDY), str(FROZEN), str(FROZEN / "source")]
from evaluate_fixed_weights import FixedMixture
from train import channel_bank, configuration, contrast_scores, new, trajectory


def read(path):
    return json.loads(path.read_text())


@torch.inference_mode()
def evaluate(horizon):
    run = Path((STUDY / f"T{horizon}/full-run").read_text().strip())
    assert (STUDY / f"T{horizon}/done").exists()
    receipt = read(run / "paired_results.json")
    checkpoint = run / "checkpoint.pt"
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert digest == receipt["checkpoint_sha256"] and receipt["horizon"] == horizon
    cfg, base = configuration(run / "config.yaml")
    arrays, protocol = channel_bank(base, cfg, BANK, horizon)
    assert protocol == receipt["protocol"]
    assert (cfg["seed"], protocol["cases"], protocol["contrasts"]) == (101, 2000, 1000000)
    truth, noise, bank = [torch.as_tensor(a, device="cuda", dtype=torch.float64) for a in arrays]
    model, _ = new(cfg, base, horizon, False, "cuda", FixedMixture)
    model.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=True), strict=True)
    model.eval().requires_grad_(False)
    model.phase = "joint"
    out = Path(__file__).resolve().parent / f"T{horizon}"
    out.mkdir(exist_ok=True)
    def sync_now():
        torch.cuda.synchronize()
        return time.perf_counter()
    summary = {}
    for name, weights in [("uniform", [.25] * 4), *[(f"e{i+1}", [float(i == j) for j in range(4)]) for i in range(4)]]:
        rollout = scoring = 0.
        curves = []
        model.fixed_weights = truth.new_tensor(weights)
        for start in range(0, len(truth), 16):
            t0 = sync_now()
            path = trajectory(model, truth[start:start+16], noise[start:start+16, :horizon])
            gates = torch.stack([record["g"] for record in path["records"]])
            assert torch.equal(gates, model.fixed_weights.expand_as(gates))
            t1 = sync_now()
            curves.append(contrast_scores(model.model.benchmark, path, bank, protocol["chunk"], "cuda")[0].numpy())
            t2 = sync_now()
            rollout += t1 - t0
            scoring += t2 - t1
        scores = np.concatenate(curves)
        assert scores.shape == (2000, horizon) and np.isfinite(scores).all()
        if name == "uniform":
            saved = np.load(run / "same_checkpoint_uniform_curves.npy", allow_pickle=False)
            np.testing.assert_allclose(scores, saved, rtol=0, atol=1e-9)
        row = dict(eig=float(scores[:, -1].mean()), mcse=float(scores[:, -1].std(ddof=1)/np.sqrt(len(scores))),
                   rollout_seconds=rollout, scoring_seconds=scoring)
        summary[name] = row
        if name != "uniform":
            with (out / f"{name}.npy").open("xb") as fp:
                np.save(fp, scores, allow_pickle=False)
        print(horizon, name, row, flush=True)
    with (out / "results.json").open("x") as fp:
        json.dump(dict(checkpoint_sha256=digest, seed=101, horizon=horizon, protocol=protocol,
                       gpu=torch.cuda.get_device_name(), results=summary), fp, indent=2)


if __name__ == "__main__":
    with (STUDY / "queue.lock").open("r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        for h in (15, 30):
            evaluate(h)

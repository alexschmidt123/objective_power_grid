"""Compare terminal seed-101 policy receipts with existing paired baseline vectors."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.research.moe_sboed.v6.evaluate import PROTOCOL, require_originals
from src.research.moe_sboed.v6.train import put_json, sha

CONFIG = Path("configs/moe_sboed/v6/scientific_roles_seed101.yaml")
BASELINES = {"Random": "Random", "Fixed": "Fixed", "vsOED": "vsoed", "DAD": "dad",
             "RL-sBOED": "rl_sboed", "ScoreBED": "scorebed"}


def read(path):
    return json.loads(path.read_text())


def summary(scores):
    mean = float(scores.mean())
    mcse = float(scores.std(ddof=1) / np.sqrt(len(scores)))
    return dict(mean=mean, case_mcse=mcse, case_ci95=[mean - 1.96 * mcse, mean + 1.96 * mcse])


def validate(scores, mean, lock):
    if (scores.shape != (lock["cases"],) or not np.isfinite(scores).all()
            or abs(scores.mean() - mean) > 1e-9):
        raise ValueError("Invalid case vector or saved mean")


def baselines(root, lock):
    registry = read(PROTOCOL.with_name("CHECKPOINT_MANIFEST.json"))
    values = {}
    for name, folder in BASELINES.items():
        path = root / folder / "seed101"
        receipt = read(path / "RESULTS.json")
        if receipt["protocol"] != lock or receipt["seed"] != 101:
            raise ValueError(f"Saved {name} protocol differs")
        if name in ("Random", "Fixed"):
            digest, mean = receipt["scores_sha256"], receipt["EIG"]
            if receipt["method"] != name or receipt["status"] != "COMPLETE":
                raise ValueError(f"Invalid {name} receipt")
        else:
            entry = next(r for r in registry if r["method"] == name and r["seed"] == 101)
            digest, mean = entry["scores_sha256"], receipt["mean"]
        file = path / "scores.npy"
        if sha(file) != digest:
            raise ValueError(f"Saved {name} score hash differs")
        values[name] = np.load(file, allow_pickle=False)
        validate(values[name], mean, lock)
    return values


def main():
    parser = argparse.ArgumentParser()
    for name in ("study", "saved", "bank"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    lock = read(PROTOCOL)["evaluation"]
    cfg = yaml.safe_load(CONFIG.read_text())
    if any(cfg["evaluation"][k] != lock[k] for k in ("cases", "contrasts", "bank_sha256", "uniforms_sha256", "scorer_sha256")):
        raise ValueError("Training config and baseline protocol disagree")
    require_originals(args.bank, lock)
    refs = baselines(args.saved, lock)
    if args.preflight:
        print("Verified original bank, routing randomness, scorer and six saved seed-101 baseline vectors", flush=True)
        return
    rows, vectors, gaps = {}, {}, {}
    for i, method in enumerate(("moe-sboed", "moe-sboed-uniform")):
        run = Path((args.study / f"{i}.path").read_text().strip())
        with np.load(run / "canonical_evaluation.npz", allow_pickle=False) as data:
            receipt = json.loads(str(data["receipt"]))
            scores = data["scores"]
        manifest = read(run / "manifest.json")
        if (receipt["protocol"] != lock or receipt["method"] != method or receipt["seed"] != 101
                or receipt["checkpoint_sha256"] != sha(run / "checkpoint.pt")
                or manifest["config_sha256"] != sha(CONFIG) or manifest["loaded_checkpoints"] != []):
            raise ValueError(f"Incompatible {method} run")
        validate(scores, receipt["eig_nats"], lock)
        rows[method] = dict(**receipt, run=str(run), budget=read(run / "budget.json"),
                            design_timing=read(run / "design_timing.json"))
        vectors[method] = scores
        gaps[method] = {name: summary(scores - baseline) for name, baseline in refs.items()}
    learned, uniform = vectors.values()
    put_json(args.study / "results.json", dict(protocol=lock, arms=rows, paired_to_baselines=gaps,
             learned_minus_uniform=summary(learned - uniform), training_seeds=[101],
             baseline_seed101={k: summary(v) for k, v in refs.items()}))


if __name__ == "__main__":
    main()

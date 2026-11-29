"""Summarize the four terminal policies and their separate development curves."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from src.research.moe_sboed.v6.evaluate import PROTOCOL, require_originals
from src.research.moe_sboed.v6.train import put_json, sha
from tools.moe_sboed.v6.scientific_role_report import baselines, read, summary, validate


def main():
    parser = argparse.ArgumentParser()
    for name in ("study", "saved", "bank", "dev"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    lock = read(PROTOCOL)["evaluation"]
    require_originals(args.bank, lock)
    references = baselines(args.saved, lock)
    dev_hash = sha(args.dev / "development_validation_bank.npz")
    rows, vectors, paired, missing = {}, {}, {}, {}
    for i, init in enumerate(("independent", "identical")):
        suffix = "_identical" if i else ""
        config = Path(f"configs/moe_sboed/v6/posterior_mixture{suffix}_seed101.yaml")
        cfg = yaml.safe_load(config.read_text())
        if (cfg["development"]["bank_sha256"] != dev_hash or dev_hash == lock["bank_sha256"]
                or any(cfg["evaluation"][k] != lock[k] for k in
                       ("cases", "contrasts", "bank_sha256", "scorer_sha256", "uniforms_sha256"))):
            raise ValueError("Invalid study banks")
        if args.preflight:
            continue
        for j, method in enumerate(("moe-sboed", "moe-sboed-uniform")):
            key = f"{init}/{method}"
            try:
                run = Path((args.study / f"{2*i+j}.path").read_text().strip())
                with np.load(run / "canonical_evaluation.npz", allow_pickle=False) as data:
                    scores = data["scores"]
                    receipt = json.loads(str(data["receipt"]))
                manifest = read(run / "manifest.json")
                if (receipt["protocol"] != lock or receipt["method"] != method or receipt["seed"] != 101
                        or sha(run / "checkpoint.pt") != receipt["checkpoint_sha256"]
                        or manifest["expert_initialization"] != init or sha(config) != manifest["config_sha256"]
                        or manifest["loaded_checkpoints"] != []):
                    raise ValueError(f"Incompatible result for {key}")
                validate(scores, receipt["eig_nats"], lock)
                curve = []
                for update in cfg["training"]["development_updates"]:
                    if update > receipt["completed_updates"]:
                        curve.append(dict(update=update, status="not_reached"))
                        continue
                    d = run / "development" / str(update)
                    with np.load(d / "development_evaluation.npz", allow_pickle=False) as data:
                        point = json.loads(str(data["receipt"]))
                        validate(data["scores"], point["eig_nats"], lock)
                    if (point["completed_updates"] != update or point["protocol"]["bank_sha256"] != dev_hash
                            or point["checkpoint_sha256"] != sha(d / "checkpoint.pt")):
                        raise ValueError(f"Incorrect milestone for {key}")
                    curve.append(dict(update=update, eig=point["eig_nats"], mcse=point["case_mcse_nats"],
                                      calibration=read(d / "posterior_calibration.json")))
                rows[key] = dict(**receipt, run=str(run), development=curve, budget=read(run / "budget.json"),
                                 calibration=read(run / "posterior_calibration.json"),
                                 online=read(run / "design_timing.json"))
                vectors[key] = scores
                paired[key] = {k: summary(scores - v) for k, v in references.items()}
            except FileNotFoundError as exc:
                missing[key] = str(exc)
    if args.preflight:
        print("Verified both configs, both banks, frozen scorer and six saved baseline vectors")
        return
    for a, x in vectors.items():
        for b, y in vectors.items():
            if a < b:
                paired[a][b] = summary(x-y)
    put_json(args.study / "results.json", dict(arms=rows, missing=missing, paired=paired,
             baseline_seed101={k: summary(v) for k,v in references.items()}, training_seeds=[101]))


if __name__ == "__main__":
    main()

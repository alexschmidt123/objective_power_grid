"""Evaluate every nonempty expert subset on one completed, frozen joint-actor BA run."""
import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from tools.moe_sboed.v6.native_collaborative import CONFIG, build, evaluate, save, settings


def subsets():
    return [indices for k in range(4, 0, -1) for indices in itertools.combinations(range(4), k)]


def estimate(values):
    return dict(mean=float(values.mean()), case_mcse=float(values.std(ddof=1) / math.sqrt(len(values))))


def summarize(cases):
    full = cases[(0, 1, 2, 3)]
    rows = []
    for k in range(1, 5):
        # The same cases occur under every mask. Average within case before taking the MCSE.
        group = [v for mask, v in cases.items() if len(mask) == k]
        averaged = np.stack(group).mean(axis=0)
        rows.append(dict(active=k, subsets=len(group), eig=estimate(averaged),
                         minus_all_four=estimate(averaged - full)))
    return rows


def run(args):
    folder = args.run
    status = json.loads((folder/'status.json').read_text())
    cfg = json.loads((folder/'config.json').read_text())
    if (status['status'] != 'completed' or status['completed_updates'] != cfg['updates']
            or status['failed_validation_updates'] or not status['frozen_evaluation_completed']):
        raise ValueError(f"Validated completed checkpoint required: {folder.name}, "
                         f"{status['status']} at update {status['completed_updates']}")
    manifest = json.loads((folder/'manifest.json').read_text())
    if not cfg.get('joint_actor') or manifest['method'] != 'moe-sboed':
        raise ValueError("Expected a learned joint-actor V6 checkpoint")

    _, base, native = settings(CONFIG.with_name('native_joint_actor.yaml'))
    original = json.loads((folder/'evaluation.json').read_text())
    reference = np.load(folder/'canonical_curves.npy', allow_pickle=False)
    checkpoint = folder/'actor.pt'
    a, _ = build(cfg, cfg['horizon'], False)
    a.actor_net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cuda'), strict=True)
    a.actor_net.eval().requires_grad_(False)
    args.output.mkdir(parents=True, exist_ok=False)
    cases = {}
    results = []
    start = time.monotonic()
    for indices in subsets():
        a.actor_net.set_active_experts(indices)
        active = [i+1 for i in indices]
        cell = args.output / ('experts-' + '-'.join(map(str, active)))
        cell.mkdir()
        evaluate(a, cfg, base, native, args, cell)
        evaluation = json.loads((cell/'evaluation.json').read_text())
        if any(evaluation[key] != original[key] for key in ('protocol','deployment_seed','deployment_sigma')):
            raise ValueError('Frozen evaluation protocol or deployment randomness changed')
        curves = np.load(cell/'canonical_curves.npy', allow_pickle=False)
        if len(indices) == 4:
            np.testing.assert_allclose(curves, reference, rtol=0, atol=1e-9)
        cases[indices] = curves[:, -1]
        results.append(dict(active=active, eig=estimate(cases[indices]),
                            minus_all_four=estimate(cases[indices] - cases[(0,1,2,3)])))
    save(args.output/'sensitivity.json', dict(
        source_run=str(folder.resolve()), actor_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        horizon=cfg['horizon'], seed=cfg['seed'], protocol=original['protocol'],
        evaluation_seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name(),
        posterior_validation_mode=status['posterior_validation_mode'],
        posterior_validation_checks=status['validation_checks'],
        inference_only=True, individual_masks=results, by_expert_count=summarize(cases)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('run', 'bank-dir', 'output'):
        parser.add_argument('--'+flag, type=Path, required=True)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.device('cuda'):
        run(args)

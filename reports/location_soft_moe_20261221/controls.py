"""Inference-only controls and synchronized learned-policy latency after training."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.soft_moe import LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new
from tools.moe_sboed.v6.staged_training import channel_bank


def tick():
    torch.cuda.synchronize()
    return perf_counter()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    for key in ('config', 'bank', 'run'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    run = args.run
    meta = json.loads((run / 'manifest.json').read_text())
    h = meta['horizon']
    cfg, base = configuration(args.config)
    net, _ = new(cfg, base, h, cfg['mixing'] == 'uniform', 'cuda', LocationSoftMoE)
    checkpoint = run / 'checkpoint.pt'
    net.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True))
    net.eval()
    arrays, protocol = channel_bank(base, cfg, args.bank, h)
    truth, noise, contrasts = [torch.as_tensor(a, dtype=torch.float64, device='cuda') for a in arrays]
    report = dict(checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  protocol=protocol, arms={})
    net.control = 'primary'
    episode, design = [], []
    for i in range(33):
        state = net.initial(1)
        history = []
        start = tick()
        for t in range(h):
            if t == h - 1:
                last = tick()
            action, _ = net.step(state, history, t)
            if t == h - 1:
                design_seconds = tick() - last
            y = net.model.mean(truth[i:i+1], action) + net.model.sigma * noise[i:i+1, t]
            state = net.observe(state, net.model.token(action, y))
            history.append(action)
        elapsed = tick() - start
        if i:
            episode.append(elapsed)
            design.append(design_seconds)
    report.update(batch1_episode_median_ms=float(np.median(episode)*1000),
                  batch1_last_design_median_ms=float(np.median(design)*1000))
    learned = np.load(run/'canonical_curves.npy')[:, -1]
    ev = json.loads((run/'evaluation.json').read_text())
    assert ev["protocol"] == protocol and len(learned)==2000
    assert abs(learned.mean()-ev["eig"])<1e-9 and len(contrasts)==1000000
    assert meta['initialization']['inherited_checkpoints']==0
    probe = trajectory(net, truth[:16], noise[:16,:h])
    replay = contrast_scores(net.model.benchmark, probe, contrasts, 16384, 'cuda')[0][:,-1].cpu().numpy()
    report['replay_error']=float(np.max(np.abs(replay-learned[:16])))
    assert report['replay_error']<1e-9
    w=np.load(run/'gates_and_response_rms.npy')[:,:,:4]
    assert np.allclose(w.sum(-1),1) and np.isfinite(w).all()
    report['routing']=dict(mean=w.mean((0,1)).tolist(),within_stage_sd=float(w.std(0).mean()),
        one_hot=float((w.max(-1)==1).mean()),dominant=float((w.max(-1)>.99).mean()))
    if net.uniform:
        assert np.all(w==.25)
    for arm in (() if net.uniform else ('uniform','shuffled','e1','e2','e3','e4')):
        started=tick()
        net.control = arm
        curves = []
        for i in range(0, len(truth), 16):
            path = trajectory(net, truth[i:i+16], noise[i:i+16, :h])
            curves.append(contrast_scores(net.model.benchmark, path, contrasts, 16384, 'cuda')[0].numpy())
        scores = np.concatenate(curves)
        np.save(run / ('inference_' + arm + '.npy'), scores)
        terminal = scores[:, -1]
        delta=learned-terminal
        report['arms'][arm] = dict(wall_seconds=tick()-started,learned_minus_arm=float(delta.mean()),
                                  paired_case_se=float(delta.std(ddof=1)/len(delta)**.5),eig=float(terminal.mean()), case_mcse=float(terminal.std(ddof=1)/len(terminal)**.5))
    (run / 'inference_controls.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

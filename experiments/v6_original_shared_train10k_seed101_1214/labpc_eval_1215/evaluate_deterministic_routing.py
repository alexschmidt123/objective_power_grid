"""Supplementary deployment of a frozen shared-feature V6 with zero router noise."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import channel_bank, configuration, new, trajectory


@torch.inference_mode()
def deterministic_path(net, theta, observation_noise, sigma):
    if net.training or net.phase != 'joint' or net.uniform or not net.shared_features:
        raise ValueError('Expected a frozen learned shared-feature V6 in joint evaluation mode')
    if any(p.requires_grad for p in net.parameters()):
        raise ValueError('Freeze the checkpoint before deployment')
    # The original policy accepts positive sigma and explicit innovations. Zero
    # innovations give softmax(U mu(history)) at every newly generated history.
    zero_innovations = theta.new_zeros((len(theta), net.horizon, net.basis.shape[1]))
    return trajectory(net, theta, observation_noise, zero_innovations, sigma)


def summary(scores):
    return [float(scores.mean()), float(scores.std(ddof=1) / math.sqrt(len(scores)))]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('paired', type=Path, help='Original same-checkpoint evaluation directory')
    parser.add_argument('bank', type=Path)
    parser.add_argument('output', type=Path, help='New supplementary results directory')
    args = parser.parse_args()
    ref = json.loads((args.paired / 'result.json').read_text())
    h = ref['horizon']
    cfg, base = configuration(args.run / 'config.yaml')
    cp = args.run / 'checkpoint.pt'
    ck_hash = hashlib.sha256(cp.read_bytes()).hexdigest()
    if ck_hash != ref['checkpoint_sha256'] or cfg['seed'] != ref['seed']:
        raise ValueError('Checkpoint or seed differs from the paired reference')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    net, _ = new(cfg, base, h, False, device, CollaborativeSoft)
    net.load_state_dict(torch.load(cp, map_location=device, weights_only=True), strict=True)
    net.eval().requires_grad_(False)
    net.phase = 'joint'
    arrays, protocol = channel_bank(base, cfg, args.bank, h)
    if protocol != ref['protocol'] or (protocol['cases'], protocol['contrasts']) != (2000, 1000000):
        raise ValueError('Frozen evaluation protocol differs')
    truth, noise, bank = [torch.as_tensor(x, device=device, dtype=torch.float64) for x in arrays]
    with np.load(args.paired / 'score_curves.npz') as original:
        learned, uniform = original['learned'][:, -1], original['uniform'][:, -1]
    args.output.mkdir(exist_ok=False)
    curves, gates = [], []
    for i in range(0, len(truth), 16):
        path = deterministic_path(net, truth[i:i+16], noise[i:i+16, :h], cfg['deployment_sigma'])
        curves.append(contrast_scores(net.model.benchmark, path, bank, 16384, device)[0].numpy())
        gates.append(torch.stack([r['g'] for r in path['records']], dim=1).cpu().numpy())
    curves, gates = np.concatenate(curves), np.concatenate(gates)
    terminal = curves[:, -1]
    np.testing.assert_allclose(gates.sum(-1), 1., atol=1e-12, rtol=0.)
    if not np.isfinite(curves).all() or not (gates > 0).all():
        raise ValueError('Nonfinite score or invalid mixture')
    np.savez_compressed(args.output / 'deterministic_trajectories.npz', curves=curves, gates=gates)
    result = dict(deployment='softmax_of_router_mean_logits', status='supplementary',
                  horizon=h, seed=cfg['seed'], checkpoint_sha256=ck_hash, protocol=protocol,
                  deterministic_eig_and_mcse=summary(terminal),
                  paired_minus_stochastic=summary(terminal-learned),
                  paired_minus_uniform=summary(terminal-uniform))
    (args.output / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    main()

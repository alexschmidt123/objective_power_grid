"""Paired same-checkpoint diagnostic on fresh cases, with one common 20-step prefix."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new
from tools.moe_sboed.v6.staged_deployment import route_noise


def segment(net, state, actions, observations, truth, noise, eps, sigma, start, end, uniform):
    # observe() returns new state tensors. Copy the lists before each adaptive branch.
    actions, observations = list(actions), list(observations)
    for t in range(start, end):
        x, _ = net.step(state, actions, t, eps[:, t], sigma, force_uniform=uniform)
        y = net.model.mean(truth, x) + net.model.sigma * noise[:, t]
        actions.append(x)
        observations.append(y)
        state = net.observe(state, net.model.token(x, y))
    return state, actions, observations


@torch.inference_mode()
def main(checkpoint, output):
    device = 'cuda'
    seed, horizon, switch, cases = 42126731, 30, 20, 2000
    cfg, base = configuration(Path('configs/moe_sboed/v6/collaborative_shared_features_crossfit_credit.yaml'))
    net, _ = new(cfg, base, horizon, False, device, CollaborativeSoft)
    net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    net.eval()
    gen = torch.Generator().manual_seed(seed)
    truth = net.model.prior((cases,), gen).to(device)
    noise = torch.randn(cases,horizon,1,generator=gen,dtype=torch.float64).to(device)
    bank = net.model.prior((1000000,), gen).to(device)
    arms = [[], []]
    for i in range(0, cases, 16):
        th, obs = truth[i:i+16], noise[i:i+16]
        eps = route_noise(seed+1, i, len(th), horizon, device)
        args = (th,obs,eps,cfg['deployment_sigma'])
        prefix = segment(net, net.initial(len(th)), [], [], *args, 0, switch, False)
        for fixed in (False, True):
            _, ds, ys = segment(net, *prefix, *args, switch, horizon, fixed)
            full, _ = contrast_scores(net.model.benchmark, dict(truth=th, actions=ds, observations=ys),
                                      bank, 16384, device)
            arms[int(fixed)].append(full)
    learned, fixed = map(torch.cat, arms)
    torch.testing.assert_close(learned[:,:switch], fixed[:,:switch], rtol=0, atol=0)
    delta = fixed[:,-1] - learned[:,-1]
    result = dict(cases=cases, contrasts=len(bank), fresh_seed=seed, common_prefix=switch,
                  learned=learned[:,-1].mean().item(), late_uniform=fixed[:,-1].mean().item(),
                  late_uniform_minus_learned=delta.mean().item(), paired_mcse=(delta.std()/cases**.5).item(),
                  checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  simulated_observations=cases*(switch+2*(horizon-switch)))
    with output.open('x') as f:
        print(json.dumps(result,indent=2,allow_nan=False),file=f)
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    main(args.checkpoint,args.output)

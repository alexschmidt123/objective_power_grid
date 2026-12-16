"""Same-checkpoint single-decision diagnostic on fresh location-finding histories."""
import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.results.run_directory import allocate_run
from tools.moe_sboed.v6.information_experts import configuration, new
from tools.moe_sboed.v6.staged_deployment import route_noise


def nll(particles, action, observation, sigma):
    x, y = action
    ax, ay, bx, by = particles
    signal = np.log(.1 + 1 / (.0001 + (ax-x)**2 + (ay-y)**2)
                    + 1 / (.0001 + (bx-x)**2 + (by-y)**2))
    return (.5 / sigma**2) * (observation - signal)**2


def prefix_nll(particles, actions, observations, sigma):
    energy = np.zeros(particles.shape[1])
    for action, obs in zip(actions, observations):
        energy += nll(particles, action, obs, sigma)
    return energy


def terminal_scores(bank, prefix_energy, actions, obs, truth, prefix_actions, prefix_obs, sigma):
    """The omitted likelihood mass relative to the truth is bounded by L exp(-48)."""
    true_prefix = prefix_nll(truth.T, prefix_actions, prefix_obs, sigma)
    result = np.empty(len(truth))
    for row, (xs, ys, th) in enumerate(zip(actions, obs, truth)):
        true_energy = true_prefix[row] + prefix_nll(th[:, None], xs, ys, sigma)[0]
        threshold = true_energy + 48
        keep = np.flatnonzero(prefix_energy < threshold)
        values = prefix_energy[keep]
        # Observation order only affects pruning of nonnegative squared residuals.
        for stage in np.argsort(-ys):
            values += nll(bank[:, keep], xs[stage], ys[stage], sigma)
            active = values < threshold
            keep, values = keep[active], values[active]
        log_ratio = np.logaddexp.reduce(true_energy-values, initial=-np.inf)
        result[row] = math.log1p(bank.shape[1]) - np.logaddexp(0, log_ratio)
    return result


def verify_scorer(net, bank, actions, observations, truth):
    bank = bank[:, :191]
    actions, observations, truth = actions[:3], observations[:3], truth[:3]
    torch_bank = torch.from_numpy(bank.T.copy())
    data = dict(truth=torch.from_numpy(truth), actions=torch.from_numpy(actions).unbind(1),
                observations=torch.from_numpy(observations[..., None]).unbind(1))
    reference, _ = contrast_scores(net.model.benchmark, data, torch_bank, 97, 'cpu')
    got = terminal_scores(bank, np.zeros(bank.shape[1]), actions, observations, truth,
                          [], [], net.model.sigma)
    np.testing.assert_allclose(got, reference[:, -1].numpy(), atol=1e-10, rtol=0)


def posterior_draws(rng, samples, count, prefix_x, prefix_y, sigma):
    bank = rng.standard_normal((4, samples))
    loss = prefix_nll(bank, prefix_x, prefix_y, sigma)
    weight = np.exp(loss.min()-loss)
    weight /= weight.sum()
    return bank[:, rng.choice(samples, count, p=weight)].T, 1 / np.sum(weight**2)


def checkpoint(directory, horizon, seed):
    cfg, base = configuration(directory/'config.yaml')
    manifest = json.loads((directory/'manifest.json').read_text())
    status = json.loads((directory/'status.json').read_text())
    assert (manifest['method'], manifest['horizon'], manifest['seed'], manifest['estimator']) == (
        'moe-sboed', horizon, seed, 'spce')
    assert status['status']=='completed' and status['completed_updates']==20000
    assert cfg['quadratic_routing'] and manifest['initialization']['inherited_checkpoints']==0
    net, _ = new(cfg, base, horizon, False, 'cpu', CollaborativeSoft)
    net.load_state_dict(torch.load(directory/'checkpoint.pt', map_location='cpu', weights_only=True))
    return net.eval(), cfg


@torch.inference_mode()
def audit(args):
    spec = yaml.safe_load(args.config.read_text())
    assert spec['diagnostic']=='soft_mixture_audit'
    seed, horizon = args.seed, args.horizon
    assert seed in spec['seeds']
    cut = spec['prefix_lengths'][horizon]
    cases, reps = spec['histories_per_checkpoint'], spec['continuations_per_history']
    assert reps % 2 == 0
    torch.set_num_threads(1)
    directory = args.records / f'{seed}-{0 if horizon==15 else 2}'
    net, cfg = checkpoint(directory, horizon, seed)
    fresh = spec['fresh_seed']
    rng = np.random.default_rng([fresh, horizon, seed])
    gen = torch.Generator().manual_seed(fresh + 1000*horizon + seed)
    sigma = net.model.sigma
    bank = np.random.default_rng([fresh, horizon, 0]).standard_normal((4, spec['contrast_count']))
    # Shared contrast bank across seeds within a horizon, independent of posterior simulation.
    out = allocate_run(args.experiments, args.config.stem, horizon, ['moe-sboed'])
    shutil.copyfile(args.config, out/'config.yaml')
    started = time.monotonic()
    print(out, flush=True)
    truth = net.model.prior((cases,), gen)
    noise = torch.randn(cases, cut, generator=gen, dtype=torch.float64)
    route_seed = cfg['deployment_seed']
    case_offset = fresh + 1000*seed + 10*horizon
    eps = route_noise(route_seed, case_offset, cases, horizon, 'cpu')
    state = net.initial(cases)
    xs, ys = [], []
    for t in range(cut):
        x, _ = net.step(state, xs, t, eps[:, t], cfg['deployment_sigma'])
        y = net.model.mean(truth, x) + sigma*noise[:, t:t+1]
        state = net.observe(state, net.model.token(x, y))
        xs.append(x); ys.append(y[:, 0])
    _, info = net.step(state, xs, cut, eps[:, cut], cfg['deployment_sigma'])
    preference = (net.router(info['inputs']) @ net.basis.T).numpy()
    weights = torch.full((4,4), (1-spec['favorite_weight'])/3, dtype=torch.float64)
    weights.diagonal().fill_(spec['favorite_weight'])
    values, effective = [], []
    for i in range(cases):
        prefix_x = torch.stack(xs, 1)[i].numpy()
        prefix_y = torch.stack(ys, 1)[i].numpy()
        energy = prefix_nll(bank, prefix_x, prefix_y, sigma)
        halves = [posterior_draws(rng, spec['posterior_particles_per_half'], reps//2,
                                  prefix_x, prefix_y, sigma) for _ in range(2)]
        effective.append([v[1] for v in halves])
        th = torch.from_numpy(np.concatenate([v[0] for v in halves])).repeat_interleave(4, 0)
        branch_state = tuple(z[i:i+1].expand(len(th), *z.shape[1:]) for z in state)
        history = [z[i:i+1].expand(len(th), -1) for z in xs]
        branch_eps = route_noise(route_seed, case_offset*100 + i*reps, reps, horizon, 'cpu').repeat_interleave(4, 0)
        branch_noise = torch.randn(reps, horizon-cut, generator=gen, dtype=torch.float64).repeat_interleave(4, 0)
        branch_ys = []
        for t in range(cut, horizon):
            gates = (lambda _: weights.repeat(reps, 1)) if t==cut else None
            x, _ = net.step(branch_state, history, t, branch_eps[:, t], cfg['deployment_sigma'], intervention=gates)
            y = net.model.mean(th, x) + sigma*branch_noise[:, t-cut:t-cut+1]
            history.append(x); branch_ys.append(y[:, 0])
            branch_state = net.observe(branch_state, net.model.token(x, y))
        actions = torch.stack(history[cut:], 1).numpy()
        observations = torch.stack(branch_ys, 1).numpy()
        if i==0:
            full_x = torch.stack(history, 1).numpy()
            full_y = np.concatenate((np.broadcast_to(prefix_y,(len(th),cut)), observations), 1)
            verify_scorer(net, bank, full_x, full_y, th.numpy())
        scores = terminal_scores(bank, energy, actions, observations, th.numpy(), prefix_x, prefix_y, sigma)
        values.append(scores.reshape(reps, 4))
    np.savez_compressed(out/'paired.npz', scores=values, preferences=preference, posterior_ess=effective)
    receipt = dict(seed=seed, horizon=horizon, prefix=cut, cases=cases, continuations=reps, branches=4,
                   posterior_draw_bank_size=spec['posterior_particles_per_half'],
                   checkpoint_sha256=hashlib.sha256((directory/'checkpoint.pt').read_bytes()).hexdigest(),
                   fresh_contrast_sha256=hashlib.sha256(bank).hexdigest(), elapsed_seconds=time.monotonic()-started,
                   simulator_interactions=cases*(cut + reps*4*(horizon-cut)), device='Mac CPU', precision='float64')
    (out/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('--moe-sboed-v6', '--soft-mixture-audit'):
        p.add_argument(flag, action='store_true', required=True)
    p.add_argument('--method', required=True, choices=['moe-sboed'])
    for arg in ('config','records','experiments'):
        p.add_argument('--'+arg, type=Path, required=True)
    for arg in ('horizon','seed'):
        p.add_argument('--'+arg, type=int, required=True)
    audit(p.parse_args())

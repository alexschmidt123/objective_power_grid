"""Single-decision interventions on new histories of the frozen T=30 learned policy."""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration, new


DIGEST = 'eef59c72986fd23640b8ad43ef686a751ab103f3a8dda5ed6c759ea65ae5f4a8'
STEPS = (5, 15, 25)
ARMS = ['uniform', 'E1', 'E2', 'E3', 'E4', 'router_mean_logits', 'router_deployed']
DTYPE = torch.float64


def normal(rng, *shape):
    return torch.randn(*shape, dtype=DTYPE, generator=rng)


def generate_prefix(net, stage, rng):
    truth = net.model.prior((1,), rng)
    state = net.initial(1)
    actions, obs = [], []
    for t in range(stage - 1):
        x, _ = net.step(state, actions, t, normal(rng, 1, 3), .15)
        y = net.model.mean(truth, x) + net.model.sigma * normal(rng, 1, 1)
        state = net.observe(state, net.model.token(x, y))
        actions.append(x)
        obs.append(y)
    return truth, state, actions, obs


def posterior_ensemble(net, truth, actions, obs, rng, bank_size, draws):
    # Random positive and iid negatives define a finite prior ensemble.
    # Conditional on this unordered set, the prefix likelihood gives exact index weights.
    bank = torch.cat([truth, net.model.prior((bank_size - 1,), rng)])
    chunks = []
    for particles in bank.split(32768):
        logw = torch.zeros(len(particles), dtype=DTYPE)
        for x, y in zip(actions, obs):
            logw += net.model.log_channel(particles, x, y)
        chunks.append(logw)
    weights = torch.cat(chunks).softmax(0)
    selected = torch.multinomial(weights, draws, replacement=True, generator=rng)
    ids, counts = selected.unique(return_counts=True)
    return bank[ids], (counts.to(DTYPE) / draws).log(), float(1 / weights.square().sum())


def one_history(net, stage, case, nprior, nposterior, futures):
    rng = torch.Generator().manual_seed(610151730 + stage * 10000 + case)
    truth, initial, actions, obs = generate_prefix(net, stage, rng)
    particles, logw, ess = posterior_ensemble(net, truth, actions, obs, rng, nprior, nposterior)
    _, rec = net.step(initial, actions, stage-1, torch.zeros(1,3,dtype=DTYPE), .15)
    preference = rec['g'][0]
    draws = torch.multinomial(logw.exp(), futures, replacement=True, generator=rng)
    truths = particles[draws]
    noise = normal(rng, futures, 31-stage, 1)
    eps = normal(rng, futures, 31-stage, 3)
    values, positions = [], []
    for arm in range(len(ARMS)):
        state = tuple(v.expand(futures, *v.shape[1:]).contiguous() for v in initial)
        past = [x.expand(futures,-1) for x in actions]
        logs = torch.zeros(futures,len(particles),dtype=DTYPE)
        for k in range(31-stage):
            override = None
            if k == 0 and arm < 6:
                mix = torch.full((4,),.25,dtype=DTYPE)
                if 1 <= arm <= 4:
                    mix *= .9
                    mix[arm-1] += .1
                elif arm == 5:
                    mix = preference
                def override(g):
                    return mix.expand_as(g)
            x, _ = net.step(state,past,stage-1+k,eps[:,k],.15,override)
            if k == 0:
                positions.append(x.clone())
            y = net.model.mean(truths,x) + net.model.sigma * noise[:,k]
            logs += net.model.log_channel(particles[None],x[:,None],y[:,None])
            state = net.observe(state,net.model.token(x,y))
            past.append(x)
        scores = logs[torch.arange(futures),draws] - torch.logsumexp(logs + logw,dim=1)
        assert torch.isfinite(scores).all()
        values.append(scores)
    values = torch.stack(values,dim=1)
    shifts = (torch.stack(positions)-positions[0]).norm(dim=-1).mean(1)
    return dict(step=stage,case=case,prefix_particle_ess=ess,unique_suffix_particles=len(logw),
                preference=preference.tolist(),design_shift=shifts.tolist(),suffix_scores=values.tolist())


def estimate(values):
    a = np.asarray(values,dtype=float)
    return {'mean':float(a.mean()),'mcse_across_histories':float(a.std(ddof=1)/math.sqrt(len(a)))}


def summarize(rows):
    score = np.asarray([r['suffix_scores'] for r in rows])
    delta = score - score[:,:,[0]]
    arm_gains = delta.mean(axis=1)
    effects = delta[:,:,1:5]
    halves = [part.mean(axis=1) for part in np.split(effects,2,axis=1)]
    def pick(a, indices):
        return a[np.arange(len(a)),indices]
    # Each winning arm is evaluated on independent future draws at the same prefix.
    adaptive = (pick(halves[1],halves[0].argmax(1))+pick(halves[0],halves[1].argmax(1)))/2
    favorite = np.asarray([np.argmax(r['preference']) for r in rows])
    selected = pick(arm_gains[:,1:5],favorite)
    avg = effects.mean(axis=(1,2))
    ess = np.asarray([r['prefix_particle_ess'] for r in rows])
    return dict(histories=len(rows),prefix_ess_median=float(np.median(ess)),prefix_ess_below_10=float((ess<10).mean()),
                arm_minus_uniform={name:estimate(arm_gains[:,i]) for i,name in enumerate(ARMS)},
                learned_favorite_minus_mean_expert_tilt=estimate(selected-avg),
                crossfit_favorite_minus_mean_expert_tilt=estimate(adaptive-avg),
                crossfit_favorite_minus_learned_favorite=estimate(adaptive-selected),
                crossfit_favorite_minus_each_fixed_tilt=[estimate(adaptive-arm_gains[:,i]) for i in range(1,5)],
                expert_choice_split_half_agreement=float(np.mean(halves[0].argmax(1)==halves[1].argmax(1))),
                mean_immediate_design_shift=np.mean([r['design_shift'] for r in rows],axis=0).tolist())


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    cfg,base=configuration(args.config)
    assert cfg['deployment_sigma']==.15
    net,_=new(cfg,base,30,False,'cpu',CollaborativeSoft)
    if not args.smoke or args.checkpoint:
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()==DIGEST
        net.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True),strict=True)
    net.eval().requires_grad_(False)
    net.phase='joint'
    settings=(2,256,128,4) if args.smoke else (32,1000000,16384,32)
    cases,bank,posterior,futures=settings
    rows=[]
    start=time.monotonic()
    for stage in STEPS:
        for case in range(cases):
            rows.append(one_history(net,stage,case,bank,posterior,futures))
        print(f'Finished {cases} prefixes at step {stage}',flush=True)
    report=dict(smoke=args.smoke,checkpoint_sha256=DIGEST if args.checkpoint else None,
                steps=STEPS,arms=ARMS,histories_per_stage=cases,prefix_particles=bank,
                resampled_posterior_size=posterior,futures_per_history=futures,
                stages={s:summarize([r for r in rows if r['step']==s]) for s in STEPS},
                elapsed_seconds=time.monotonic()-start,raw=rows)
    with args.output.open('x') as stream:
        json.dump(report,stream,allow_nan=False)


if __name__=='__main__':
    main()

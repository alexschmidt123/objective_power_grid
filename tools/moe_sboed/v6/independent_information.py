"""Locked direct information-design experiment with score-function gate optimization."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
import yaml

from src.research.location_baseline_study import locked_draws, sha, save
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.evaluate import require_originals, PROTOCOL
from src.research.moe_sboed.v6.information_router import InformationRouter, LocationModel
from src.research.moe_sboed.v6.information_training import trajectory, gradients, prefix_scores, expert_credit
from src.results.run_directory import allocate_run


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.monotonic()


def locked(cfg, directory):
    for name in ('training','benchmark'):
        if sha(Path(cfg[name+'_lock'])) != cfg[name+'_lock_sha256']:
            raise ValueError('Wrong '+name+' lock')
    base=yaml.safe_load(Path(cfg['training_lock']).read_text())
    lock=json.loads(PROTOCOL.read_text())['evaluation']
    files=require_originals(directory,lock)
    native=yaml.safe_load(Path(cfg['benchmark_lock']).read_text())
    protocol=native['research']['journal_protocol']['final_evaluation']
    arrays,digest=locked_draws(files['bank_sha256'],protocol)
    if cfg['horizon']==30:
        with np.load(files['bank_sha256']) as data:
            arrays=[data['truth'],data['noise'][:,:,None],data['contrasts']]
        digest=lock['bank_sha256']
    if cfg['horizon'] not in (15,30) or cfg['seed']!=101 or (lock['cases'],lock['contrasts'])!=(2000,1000000):
        raise ValueError('Incompatible horizon or evaluation protocol')
    return base,arrays,dict(**lock,view_sha256=digest,view_horizon=cfg['horizon'])


def make(cfg,base,uniform,device):
    torch.manual_seed(cfg['seed'])
    model=LocationModel(base)
    return InformationRouter(model,cfg['horizon'],uniform,cfg['width'],cfg['posterior_components'],
                             cfg['nodes_per_component']).double().to(device)


def training_step(net, cfg, base, opts, step, device):
    s=base['training']
    batch,micro=s['batch_size'],s['microbatch_size']
    # Distinct streams preserve common truth, noise and exploration across every cell.
    streams=[torch.Generator(device=device).manual_seed(cfg['seed']+100003*step+o)
             for o in (0,1000000007,2000000011,3000000019)]
    sigma=cfg['router_sigma_start']+(cfg['router_sigma_end']-cfg['router_sigma_start'])*(step-1)/(s['updates']-1)
    for op in opts:
        op.zero_grad(set_to_none=True)
    blocks=[]
    for start in range(0,batch,micro):
        n=min(batch-start,micro)
        theta=net.model.prior((n,),streams[0])
        noise=torch.randn(n,net.horizon,net.model.obs_dim,generator=streams[1],device=device,dtype=torch.float64)
        eps=torch.randn(n,net.horizon,len(net.experts)-1,generator=streams[2],device=device,dtype=torch.float64)
        negatives=net.model.prior((n,s['contrasts']),streams[3]) if cfg['estimator']=='spce' else None
        blocks.append((theta,noise,eps,negatives))
    # Preserve the exact draws and 500-episode peer groups while executing
    # a single vectorized rollout/backward for the 2,000-episode update.
    theta,noise,eps,negatives=[torch.cat(col) if col[0] is not None else None for col in zip(*blocks)]
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    totals=gradients(net,theta,noise,eps,sigma,cfg['estimator'],negatives,peer_group=micro,timing=events)
    events[-1].synchronize()
    phase_seconds=[events[k].elapsed_time(events[k+1])/1000 for k in range(3)]
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),math.inf,error_if_nonfinite=True)
    expert_norm=[sum(float(p.grad.detach().square().sum()) for p in e.parameters())**.5 for e in net.experts]
    for op in opts:
        op.step()
        if step%s['decay_every']==0:
            for group in op.param_groups:
                group['lr']*=s['lr_decay']
    return dict(score=totals[0],prefix_nll=totals[1],router_loss=totals[2],
                sigma=sigma,gradient_norm=norm.item(),expert_gradient=expert_norm,phase_seconds=phase_seconds)


@torch.no_grad()
def evaluate(net, arrays, device, force=False):
    truth,noise,contrasts=[torch.as_tensor(x,dtype=torch.float64,device=device) for x in arrays]
    curves=[]
    for i in range(0,len(truth),16):
        p=trajectory(net,truth[i:i+16],noise[i:i+16],force_uniform=force)
        score,_=contrast_scores(net.model.benchmark,p,contrasts,16384,device)
        curves.append(score.numpy())
    return np.concatenate(curves)


def diagnostics(net,cfg,out,device):
    n=48
    rng=torch.Generator(device=device).manual_seed(818201)
    truth=net.model.prior((n,),rng)
    noise=torch.randn(n,net.horizon,net.model.obs_dim,generator=rng,device=device,dtype=torch.float64)
    neg=net.model.prior((n,2000),rng) if cfg['estimator']=='spce' else None
    p=trajectory(net,truth,noise)
    score=prefix_scores(net,p,cfg['estimator'],neg)
    c=expert_credit(p['records'],score[:,-1])
    def array(x): return x.detach().cpu().numpy()
    data={'on_policy_credit':array(c)}
    with torch.no_grad():
        l,m,sd=net.belief.parameters_at(p['belief_states'])
        pit=(l.exp().unsqueeze(-1)*torch.special.ndtr((truth[:,None,None]-m)/sd)).sum(-2)
        data['posterior_pit']=array(pit)
        data['log_density']=array(net.belief.log_density(p['belief_states'],truth[:,None]))
        # The same exogenous histories are presented to every trained policy.
        state=net.initial(n)
        histories=[]
        reference_rng=torch.Generator(device=device).manual_seed(820123)
        gates=[];queries=[];responses=[];contributions=[]
        width=net.width
        W=net.fusion[0].weight[:,-len(net.experts)*width:].reshape(-1,len(net.experts),width)
        for t in range(net.horizon):
            _,r=net.step(state,histories,t)
            gates.append(r['g']);queries.append(r['commands'])
            responses.append(torch.cat(r['responses'],-1))
            contributions.append(torch.einsum('bew,hew->beh',r['slots'],W).norm(dim=-1))
            # Common normalized Gaussian reference designs from a separate fixed stream.
            x=net.model.feasible(torch.randn(n,net.model.design_dim,device=device,generator=reference_rng,dtype=truth.dtype),histories)
            state=net.observe(state,net.model.token(x,net.model.mean(truth,x)+net.model.sigma*noise[:,t]))
            histories.append(x)
        for k,v in [('gates',gates),('commands',queries),('responses',responses),('fusion_slot_norm',contributions)]:
            data[k]=array(torch.stack(v,1))
    np.savez_compressed(out/'specialization.npz',**data)
    gates=data['gates']
    with torch.no_grad():
        single=net.initial(1)
        for i in range(max(1,net.horizon//2)):
            single=net.observe(single,net.model.token(histories[i][:1],p['observations'][i][:1]))
        clock()
        start=clock()
        for _ in range(25):
            net.step(single,[x[:1] for x in histories[:net.horizon//2]],net.horizon//2)
        design_latency=(clock()-start)/25
        start=clock()
        for _ in range(3): trajectory(net,truth[:1],noise[:1])
        episode_latency=(clock()-start)/3
    return dict(heldout_log_density=float(data['log_density'].mean()),
        marginal_90_coverage=float(((data['posterior_pit']>.05)&(data['posterior_pit']<.95)).mean()),
        mean_gate=gates.mean((0,1)).tolist(),same_stage_sd=gates.std(0).mean(0).tolist(),
        per_history_entropy=float(-(gates*np.log(gates)).sum(-1).mean()),
        utilization_entropy=float(-(gates.mean((0,1))*np.log(gates.mean((0,1)))).sum()),
        mean_credit=data['on_policy_credit'].mean((0,1)).tolist(),query_counts_per_episode=query_counts(net),
        synchronized_single_design_seconds=design_latency,single_episode_with_simulator_seconds=episode_latency)


def query_counts(net):
    # Number of forward mean vectors / directional Jacobians at quadrature nodes.
    k=len(net.belief.prior_nodes); t=net.horizon
    return dict(discrimination_means=t*k,directional_scores=t*k,
                prospective_means=(t-1)*3*k,prospective_log_likelihoods=(t-1)*2*k)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--independent-information',action='store_true',required=True)
    ap.add_argument('--moe-sboed-v6',action='store_true',required=True)
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--method',choices=('moe-sboed','moe-sboed-uniform'),required=True)
    ap.add_argument('--bank-dir',type=Path,required=True)
    ap.add_argument('--experiments',type=Path,required=True)
    ap.add_argument('--profile',action='store_true',help='Full-size fresh cost pilot; stops after five updates')
    ap.add_argument('--receipt',type=Path,required=True)
    ap.add_argument('--charged-seconds',type=float,default=0.)
    args=ap.parse_args()
    from src.research.v6_retirement import check_training
    cfg=yaml.safe_load(args.config.read_text())
    check_training(args.config, cfg)
    start=clock()
    base,arrays,protocol=locked(cfg,args.bank_dir)
    device=torch.device('cuda')
    net=make(cfg,base,args.method.endswith('uniform'),device)
    if not torch.cuda.is_available(): raise RuntimeError('Requires an allocated GPU')
    s=base['training']; total=s['updates']
    out=allocate_run(args.experiments,args.config.stem+('_profile' if args.profile else ''),net.horizon,[args.method])
    with args.receipt.open('x') as f: f.write(str(out.resolve())+'\n')
    (out/'config.yaml').write_bytes(args.config.read_bytes())
    opts=[torch.optim.Adam(group,lr=lr,betas=tuple(s['adam_betas'])) for group,lr in
          [(net.design_parameters(),s['learning_rate']),(net.belief.parameters(),cfg['posterior_lr'])]]
    if not net.uniform: opts.append(torch.optim.Adam(net.router.parameters(),lr=cfg['router_lr'],betas=tuple(s['adam_betas'])))
    manifest=dict(config=cfg,protocol=protocol,training=s,method=args.method,job=os.environ.get('SLURM_JOB_ID'),
        revision=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),device=torch.cuda.get_device_name(),
        parameters={k:sum(p.numel() for p in module.parameters() if p.requires_grad) for k,module in net.named_children()},
        initial_weights='fresh',prior_training_seconds=args.charged_seconds,profile=args.profile)
    save(out/'manifest.json',manifest)
    times=[]; phase_totals=np.zeros(3); tick=clock()
    for step in range(1,(5 if args.profile else total)+1):
        before=clock()
        if step>1 and before-start+args.charged_seconds+max(times[-5:])+cfg['evaluation_reserve_seconds']>=s['limit_seconds']:
            break
        row=training_step(net,cfg,base,opts,step,device)
        phase_totals+=row['phase_seconds']
        times.append(clock()-before)
        if step<6 or step%25==0:
            with (out/'learning.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(update=step,seconds=times[-1],**row),allow_nan=False)+'\n')
        if step%s['checkpoint_every']==0:
            torch.save(net.state_dict(),out/'checkpoint.tmp')
            (out/'checkpoint.tmp').replace(out/'checkpoint.pt')
    elapsed=clock()-tick
    updates=len(times)
    torch.save(net.state_dict(),out/'terminal.pt')
    restored=make(cfg,base,net.uniform,device)
    restored.load_state_dict(torch.load(out/'terminal.pt',map_location=device,weights_only=True))
    measure=clock()
    eval_arrays=[arrays[0][:16],arrays[1][:16],arrays[2][:256]] if args.profile else arrays
    curves=evaluate(restored,eval_arrays,device)
    scoring=clock()-measure
    np.save(out/('smoke_curves.npy' if args.profile else 'canonical_curves.npy'),curves)
    info=diagnostics(restored,cfg,out,device)
    if not net.uniform and not args.profile:
        np.save(out/'forced_uniform_first64.npy',evaluate(restored,[arrays[0][:64],arrays[1][:64],arrays[2]],device,True))
    episodes=updates*s['batch_size']
    result=dict(status='cost_pilot' if args.profile else ('complete' if updates==total else 'time_limited'),
        updates=updates,episodes=episodes,training_seconds=elapsed,allocation_scope_seconds=clock()-start,
        eval_seconds=scoring,training_phase_seconds=dict(zip(('design','posterior','router'),phase_totals)),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),design_updates=updates,
        posterior_updates=updates,router_updates=0 if net.uniform else updates,
        simulator_observations=episodes*net.horizon,posterior_labels=episodes*net.horizon,
        query_counts={k:episodes*v for k,v in query_counts(net).items()},
        reward_likelihoods=episodes*net.horizon*(s['contrasts']+1) if cfg['estimator']=='spce' else 0,
        measured_step_seconds=float(np.median(times[1:])),projected_training_seconds=float(np.median(times[1:])*total),
        eval_cases=len(curves),eval_contrasts=len(eval_arrays[2]),eig=float(curves[:,-1].mean()),
        case_mcse=float(curves[:,-1].std(ddof=1)/math.sqrt(len(curves))),diagnostics=info)
    save(out/'results.json',result)
    print(out,result['status'],updates,result['projected_training_seconds'],flush=True)


if __name__=='__main__':
    main()

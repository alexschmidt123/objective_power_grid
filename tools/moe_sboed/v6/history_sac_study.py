"""Train and score versioned soft history SAC under a named budget and frozen bank."""
import argparse
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import time

import numpy as np
import torch
import yaml

from src.research.benchmarks import LocationFinding
from src.research.engine import rollout
from src.research.location_baseline_study import locked_draws, save, sha
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.evaluate import PROTOCOL, require_originals
from src.research.moe_sboed.v6.history_sac import increments, expert_gradients
from src.research.moe_sboed.v6.pure_history_sac import policy_types
from src.research.native_rl_reference import Replay, native_history
from src.results.run_directory import allocate_run


def now(device):
    if device.type=='cuda':
        torch.cuda.synchronize()
    return time.monotonic()


def verify(config, directory):
    cfg=yaml.safe_load(config.read_text())
    for prefix in ('v6','location'):
        if sha(Path(cfg[prefix+'_lock'])) != cfg[prefix+'_sha256']:
            raise ValueError(f'{prefix} configuration hash mismatch')
    base=yaml.safe_load(Path(cfg['v6_lock']).read_text())
    native=yaml.safe_load(Path(cfg['location_lock']).read_text())
    journal=native['research']['journal_protocol']
    lock=json.loads(PROTOCOL.read_text())['evaluation']
    files=require_originals(directory,lock)
    if (cfg['horizon'] not in (15,30) or cfg['seed']!=101 or
        (lock['cases'],lock['contrasts'],lock['sigma'])!=(2000,1000000,.5) or
        native['location_finding']['design_bounds']!=[-4,4] or
        base['evaluation']['bank_sha256']!=lock['bank_sha256']):
        raise ValueError('Incompatible benchmark or evaluation protocol')
    # Verify the actual frozen T15 view, even when the requested horizon is 30.
    view,digest=locked_draws(files['bank_sha256'],journal['final_evaluation'])
    if cfg['horizon']==30:
        with np.load(files['bank_sha256']) as data:
            view=[data['truth'],data['noise'][:,:,None],data['contrasts']]
        digest=lock['bank_sha256']
    return cfg,base,journal,view,dict(parent=lock,view_sha256=digest,
                                      policy_rng_base=journal['final_evaluation']['policy_rng_base'])


def schedule(cfg,base,choice,smoke):
    if smoke:
        return dict(batch=4,capacity=512,replay_batch=8,warmup=1,steps=2,
                    episodes=12,updates=6,contrasts=16,seconds=300,checkpoint_every=2)
    s=dict(batch=100,capacity=1000000,replay_batch=4096,warmup=100000,steps=64)
    v=base['training']
    if choice!=cfg['production_schedule'] or cfg['allocation_seconds']!=v['limit_seconds']:
        raise ValueError('Production budget differs from the approved V6 envelope')
    s.update(episodes=v['updates']*v['batch_size'],updates=v['updates'],contrasts=v['contrasts'],
             seconds=cfg['allocation_seconds']-cfg['terminal_scoring_reserve_seconds'],
             allocation_seconds=cfg['allocation_seconds'],checkpoint_every=v['checkpoint_every'])
    return s


def transitions(r,h):
    reward=increments(r['info'])
    n=len(reward)
    obs=torch.stack(r['features'],1).reshape(n*h,-1).float()
    nxt=torch.stack(r['features'][1:]+[r['final_features']],1).reshape_as(obs).float()
    act=torch.stack(r['actions'],1).reshape(n*h,2).float()/4
    terminal=torch.zeros_like(reward)
    terminal[:,-1]=1
    return torch.cat((obs,act,reward.reshape(-1,1),terminal.reshape(-1,1),nxt),1).float()


def checkpoint(out,p,algo,h,uniform,updates):
    # Inference and analysis checkpoints deliberately exclude replay and optimizer state.
    for name,payload in [('actor',dict(state=p.state_dict(),horizon=h,uniform=uniform,updates=updates,
                                             version=p.version if hasattr(p,'version') else 'soft_history_sac_v1')),
                         ('critics',[q.state_dict() for q in algo._qfs])]:
        tmp=out/(name+'.tmp')
        torch.save(payload,tmp)
        tmp.replace(out/(name+'.pt'))


def train(out,h,seed,s,p,algo,b,device):
    replay=Replay(s['capacity'],1+4*h)
    episodes=updates=collections=0
    start=now(device)
    next_log=0
    next_save=s['checkpoint_every']
    while episodes<s['episodes'] and (s['updates'] is None or updates<s['updates']):
        if now(device)-start>=s['seconds']:
            break
        count=min(s['batch'],s['episodes']-episodes)
        collections+=1
        with torch.no_grad():
            r=rollout(b,p,h,count,seed+104729*collections,s['contrasts'])
            replay.add(transitions(r,h))
            batch_eig=r['info'][:,-1].mean().item()
        episodes+=count
        if replay.count>=s['warmup']:
            for _ in range(s['steps']):
                if s['updates'] is not None and updates>=s['updates']:
                    break
                if now(device)-start>=s['seconds']:
                    break
                algo.collect_stats=updates>=next_log
                loss,q_losses,entropy=algo.optimize_policy(replay.sample(s['replay_batch'],h))
                algo._update_targets()
                updates+=1
                if not all(torch.isfinite(v).all() for v in [loss,*q_losses,entropy,algo._log_alpha]):
                    raise FloatingPointError(f'Nonfinite native update {updates}')
                if algo.collect_stats:
                    row=dict(updates=updates,episodes=episodes,collection=collections,
                             train_spce=batch_eig,alpha=algo._log_alpha.exp().item(),
                             sampled_action_entropy=entropy.item(),actor_gradients=expert_gradients(p.native),
                             seconds=now(device)-start,**algo.metrics)
                    with (out/'learning.jsonl').open('a') as stream:
                        stream.write(json.dumps(row,allow_nan=False)+'\n')
                    next_log=updates+min(100,s['checkpoint_every'])
            algo._target_entropy-=algo._ent_anneal_rate
        if updates>=next_save:
            checkpoint(out,p,algo,h,p.native.uniform,updates)
            next_save=updates+s['checkpoint_every']
    elapsed=now(device)-start
    checkpoint(out,p,algo,h,p.native.uniform,updates)
    done=episodes==s['episodes'] or updates==s['updates']
    return dict(status='schedule_complete' if done else 'time_ceiling',episodes=episodes,
                collections=collections,updates=updates,critic_updates=2*updates,temperature_updates=updates,
                interactions=episodes*h,replay_samples=updates*s['replay_batch'],simulator_observations=episodes*h,
                likelihood_evaluations=episodes*h*(1+s['contrasts']),training_seconds=elapsed)


@torch.inference_mode()
def evaluation(b,p,h,arrays,device,rng_base,smoke=False):
    truth,noise,bank=[torch.as_tensor(a,device=device,dtype=torch.double) for a in arrays]
    if smoke:
        truth,noise,bank=truth[:16],noise[:16],bank[:256]
    nodes=range(0,len(truth),16)
    scores=[]
    online=scoring=0.
    for i in nodes:
        start=now(device)
        r=rollout(b,p,h,len(truth[i:i+16]),rng_base+i*97451,0,
                  truth=truth[i:i+16],noise=noise[i:i+16],method='rl_sboed')
        online+=now(device)-start
        start=now(device)
        curve,_=contrast_scores(b,r,bank,16384,device)
        scores.append(curve.numpy())
        scoring+=now(device)-start
    scores=np.concatenate(scores)
    if not np.isfinite(scores).all() or scores.max()>math.log1p(len(bank))+1e-8:
        raise ValueError('Invalid frozen scores')
    return scores,dict(scoring_seconds=scoring,batched_rollout_seconds=online,
                       episodes_per_second=len(scores)/online,eig=float(scores[:,-1].mean()),
                       mcse=float(scores[:,-1].std(ddof=1)/math.sqrt(len(scores))))


@torch.inference_mode()
def diagnostics(out,cfg,b,p,algo,device,smoke):
    h=cfg['horizon']
    n=8 if smoke else cfg['common_diagnostic_histories']
    # The behavior draws, actions and observations are shared across trained arms.
    r=rollout(b,None,h,n,cfg['diagnostic_seed'],0,method='random')
    data={}
    networks=[('actor',p.native),('critic1',algo._qfs[0]),('critic2',algo._qfs[1])]
    for name,net in networks:
        gates,attn,similarity,diversity=[],[],[],[]
        for t in range(h):
            x,m=native_history(r['features'][t],h)
            action=r['actions'][t].float()/4 if net.critic else None
            _,g,f,a=net.components(x,m,action)
            norm=torch.nn.functional.normalize(f,dim=-1)
            gates.append(g.cpu().numpy())
            attn.append(a.cpu().numpy())
            similarity.append((norm@norm.transpose(1,2)).mean(0).cpu().numpy())
            diversity.append(torch.cdist(f,f).mean(0).cpu().numpy())
        for label,values in [('gates',gates),('attention',attn),('cosine',similarity),('distance',diversity)]:
            data[name+'_'+label]=np.stack(values)
    data['actions']=torch.stack(r['actions']).cpu().numpy()
    data['observations']=torch.stack(r['observations']).cpu().numpy()
    np.savez_compressed(out/'diagnostics.npz',**data)
    # Action-only latency includes native normalization, sampling and feasibility.
    f=r['features'][h//2][:1]
    for _ in range(5):
        p.sample(f)
    start=now(device)
    for _ in range(50):
        p.sample(f)[0].mul(4)
    design=(now(device)-start)/50
    rollout(b,p,h,1,811,0)
    start=now(device)
    for i in range(8):
        rollout(b,p,h,1,820+i,0)
    return dict(design_seconds=design,episode_seconds=(now(device)-start)/8)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--moe-sboed-v6',action='store_true',required=True)
    ap.add_argument('--history-sac',action='store_true',required=True)
    for arg in ('config','bank-dir','experiments'):
        ap.add_argument('--'+arg,type=Path,required=True)
    ap.add_argument('--method',choices=('moe-sboed','moe-sboed-uniform','dense-sac'),required=True)
    ap.add_argument('--schedule',choices=('v6-envelope',))
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--receipt',type=Path)
    args=ap.parse_args()
    cfg,base,journal,arrays,protocol=verify(args.config,args.bank_dir)
    if (args.method=='dense-sac') != (cfg['version']=='dense_history_sac_v1'):
        raise ValueError('Dense method and configuration must match')
    s=schedule(cfg,base,args.schedule,args.smoke)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not args.smoke and device.type!='cuda':
        raise RuntimeError('Full training requires an allocated GPU')
    h,seed=cfg['horizon'],cfg['seed']
    out=allocate_run(args.experiments,args.config.stem+('_smoke' if args.smoke else ''),h,[args.method])
    print('OUTPUT',out,flush=True)
    if args.receipt:
        args.receipt.write_text(str(out.resolve())+'\n')
    (out/'config.yaml').write_bytes(args.config.read_bytes())
    variant=cfg['version']
    deployment_type,algorithm_type=policy_types(variant)
    report=dict(version=variant,method=args.method,horizon=h,seed=seed,smoke=args.smoke,schedule=s,
                schedule_name=args.schedule,protocol=protocol,job=os.environ.get('SLURM_JOB_ID'),
                hardware=torch.cuda.get_device_name() if device.type=='cuda' else 'CPU',revision=
                subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    save(out/'manifest.json',report)
    with torch.device(device):
        torch.manual_seed(seed)
        np.random.seed(seed)
        b=LocationFinding(base)
        uniform=args.method.endswith('-uniform')
        p=deployment_type(h,uniform)
        algo=algorithm_type(p,device)
        report['actor_parameters']=sum(v.numel() for v in p.parameters())
        report['critic_parameters_each']=[sum(v.numel() for v in q.parameters()) for q in algo._qfs]
        report['trainable_actor_parameters']=sum(v.numel() for v in p.parameters() if v.requires_grad)
        report['trainable_critic_parameters_each']=[sum(v.numel() for v in q.parameters() if v.requires_grad) for q in algo._qfs]
        report['training']=train(out,h,seed,s,p,algo,b,device)
        save(out/'training.json',report['training'])
        if report['training']['updates']==0:
            raise RuntimeError('Budget expired before any SAC updates')
        p.eval()
        # Score a freshly loaded actor. The rollout has no reference to the critic.
        deployed=deployment_type(h,uniform).eval()
        state=torch.load(out/'actor.pt',map_location=device,weights_only=True)
        deployed.load_state_dict(state['state'])
        curves,report['evaluation']=evaluation(b,deployed,h,arrays,device,protocol['policy_rng_base'],args.smoke)
        np.save(out/'canonical_curves.npy' if not args.smoke else out/'smoke_curves.npy',curves)
        if not uniform and not args.smoke and args.method!='dense-sac':
            deployed.native.uniform=True
            forced_inputs=[arrays[0][:64],arrays[1][:64],arrays[2]]
            forced,report['forced_uniform_first64']=evaluation(
                b,deployed,h,forced_inputs,device,protocol['policy_rng_base'])
            np.save(out/'forced_uniform_first64.npy',forced)
            delta=curves[:64,-1]-forced[:,-1]
            report['forced_uniform_first64']['learned_minus_forced']=float(delta.mean())
            report['forced_uniform_first64']['paired_mcse']=float(delta.std(ddof=1)/8)
            deployed.native.uniform=False
        report['timing']=diagnostics(out,cfg,b,deployed,algo,device,args.smoke)
        report['checkpoint_sha256']=sha(out/'actor.pt')
        report['cpu_seconds_process']=time.process_time()
        report['max_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report['peak_gpu_bytes']=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
    save(out/'results.json',report)
    print('COMPLETE',report['training']['status'],report['evaluation'],flush=True)


if __name__=='__main__':
    main()

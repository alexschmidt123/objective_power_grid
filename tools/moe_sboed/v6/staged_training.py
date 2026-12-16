"""Fresh staged direct-information training with a fixed episode and GPU ledger."""
import argparse, hashlib, json, math, os, random, time
from pathlib import Path
import numpy as np
import torch,yaml
from src.results.run_directory import allocate_run
from src.research.moe_sboed.v6.channel_coordination import ChannelPolicy, GaussianLocationChannel, compare_routes
from src.research.moe_sboed.v6.information_router import LocationModel
from src.research.moe_sboed.v6.information_training import trajectory,prefix_scores,posterior_loss
from src.research.moe_sboed.v6.staged_information import StagedInformation
from tools.moe_sboed.v6.independent_information import locked,sha
from tools.moe_sboed.v6.staged_deployment import route_noise
from src.research.location_evaluation import contrast_scores

class Location(LocationModel):
    def jacobian(self,theta,action):
        off=theta.unflatten(-1,(-1,2))-action.unsqueeze(-2)
        inv=(off.square().sum(-1)+1e-4).reciprocal()
        return (-2*off*inv.square().unsqueeze(-1)/(.1+inv.sum(-1))[...,None,None]).flatten(-2).unsqueeze(-2)

def phase_at(u,c):
    for phase,key in [('posterior','posterior_only'),('provisional','provisional'),('expert','expert_preparation'),('joint','joint')]:
        if u<=c[key]:return phase,u
        u-=c[key]
    raise ValueError('Outside schedule')

def setup(net,phase):
    if isinstance(net,ChannelPolicy):
        net.configure(phase)
        return
    net.phase='provisional' if phase=='posterior' else phase
    net.belief.requires_grad_(False);net.router.requires_grad_(False)
    for module in (net.encoder,net.context,net.provisional):module.requires_grad_(phase in ('provisional','joint'))

def random_tokens(net,truth,noise,rng):
    m=net.model; shape=(len(truth),net.horizon,m.design_dim)
    # Broad coverage across the whole feasible box, independently of theta.
    u=torch.rand(shape,device=truth.device,dtype=truth.dtype,generator=rng).clamp(1e-12,1-1e-12)
    x=m.feasible(torch.logit(u),[])
    return m.token(x,m.mean(truth[:,None],x)+m.sigma*noise)

def streams(device,seed):
    return [torch.Generator(device=device).manual_seed(seed+v) for v in (0,1000000007,2000000011,3000000019,4000000037)]

def norm(params):
    return torch.stack([p.grad.detach().square().sum() for p in params if p.grad is not None]).sum().sqrt()

def update(net,c,mode,u,opts,device,*,batch=None,micro=None):
    B=batch or c['batch_size'];chunk=micro or c['microbatch']
    phase,index=phase_at(u,c);setup(net,phase)
    for opt in opts.values():opt.zero_grad(set_to_none=True)
    gen=streams(device,c['seed']+100003*u)
    sigma=(c['router_sigma_start']+(c['router_sigma_end']-c['router_sigma_start'])*(index-1)/max(1,c['joint']-1)) if phase=='joint' else 0.
    routing=phase=='joint' and not net.uniform
    channel = isinstance(net,ChannelPolicy)
    chosen_stage = random.Random(c['seed']+701023*u).randrange(net.horizon) if routing and channel else None
    blocks=[];score_sum=nll_sum=0.
    def draw(n):
        truth=net.model.prior((n,),gen[0])
        noise=torch.randn(n,net.horizon,net.model.obs_dim,device=device,dtype=truth.dtype,generator=gen[1])
        eps=torch.randn(n,net.horizon,3,device=device,dtype=truth.dtype,generator=gen[2]) if routing else None
        neg=net.model.prior((n,c['contrasts']),gen[3]) if mode=='spce' and phase!='posterior' else None
        return truth,noise,eps,neg
    draws=[draw(min(100,B-i)) for i in range(0,B,100)]
    batch_draws=[None if v[0] is None else torch.cat(v) for v in zip(*draws)]
    for start in range(0,B,chunk):
        n=min(chunk,B-start);frac=n/B
        theta,noise,eps,neg=[v[start:start+n] if v is not None else None for v in batch_draws]
        if phase=='posterior':
            with torch.no_grad():
                half=n//2
                broad=random_tokens(net,theta[:half],noise[:half],gen[4])
                on=trajectory(net,theta[half:],noise[half:])['tokens']
                tokens=torch.cat((broad,on))
        else:
            net.belief.requires_grad_(False)
            path=trajectory(net,theta,noise,eps,sigma)
            scores=prefix_scores(net,path,mode,neg)
            if routing and channel:
                credit = compare_routes(net,path,eps,sigma,chosen_stage,mode,neg)
                inputs = path['records'][chosen_stage]['inputs'].detach()
                net.router.requires_grad_(True)
                mean_logits = net.router(inputs)
                direction = eps[:,chosen_stage]*credit[:,None]*(net.horizon/sigma)
                (-(mean_logits*direction).sum()/B).backward()
                net.router.requires_grad_(False)
            elif routing:
                r=path['records'];ss=scores.detach()
                returns=ss[:,-1:]-torch.cat((torch.zeros_like(ss[:,:1]),ss[:,:-1]),1)
                blocks.append((torch.stack([row['inputs'].detach() for row in r],1),torch.stack([row['v'].detach() for row in r],1),returns))
            terminal=scores[:,-1].mean()
            (-terminal*frac).backward()
            tokens=path['tokens'].detach()
            score_sum+=float(terminal.detach())*frac
        net.belief.requires_grad_(True)
        # Retain exploratory coverage without additional simulated episodes.
        # Use an independently sampled fixed-size bank from the last preparation batch.
        if phase=='posterior':
            if index==c['posterior_only'] or not hasattr(net,'rehearsal'):
                if start==0: net.rehearsal=[]
                net.rehearsal.append((tokens.detach().clone(),theta.detach().clone()))
        elif getattr(net,'rehearsal',None):
            if isinstance(net.rehearsal,list):
                net.rehearsal=tuple(map(torch.cat,zip(*net.rehearsal)))
            history,latent=net.rehearsal
            idx=torch.randint(len(latent),(n//5,),device=theta.device,generator=gen[4])
            if len(idx):
                tokens=torch.cat((tokens[len(idx):],history[idx]))
                theta=torch.cat((theta[len(idx):],latent[idx]))
        fit=posterior_loss(net,dict(tokens=tokens,truth=theta))
        (fit*frac).backward();nll_sum+=float(fit.detach())*frac
    if blocks:
        net.router.requires_grad_(True)
        states,fixed,ret=map(torch.cat,zip(*blocks))
        peer=math.gcd(B,500)
        if peer<2:peer=B
        grp=ret.reshape(-1,peer,net.horizon)
        advantage=ret-((grp.sum(1,keepdim=True)-grp)/(peer-1)).reshape_as(ret)
        for start in range(0,B,chunk):
            sl=slice(start,start+chunk)
            lp=-.5*((fixed[sl]-net.router(states[sl]))/sigma).square().sum(-1)
            (-(lp*advantage[sl]).sum()/B).backward()
    groups={'posterior':list(net.belief.parameters())}
    if phase!='posterior':groups['design']=net.design_parameters()
    if routing:groups['router']=list(net.router.parameters())
    raw={};clipped={}
    module_norms={}
    if u<=5 or u%25==0:
        for name,mod in list(net.named_children())+[(f'expert{j+1}',e) for j,e in enumerate(net.experts)]:
            ps=[p for p in mod.parameters() if p.grad is not None]
            if ps:module_norms[name]=float(norm(ps))
    for key,params in groups.items():
        raw[key]=float(torch.nn.utils.clip_grad_norm_(params,c['group_gradient_cap'],error_if_nonfinite=True))
        clipped[key]=float(norm(params));opts[key].step()
    if u%c['decay_every']==0:
        for opt in opts.values():
            for g in opt.param_groups:g['lr']*=c['lr_decay']
    return dict(update=u,phase=phase,score=score_sum if phase!='posterior' else None,nll=nll_sum,
                sigma=sigma,raw_norm=raw,clipped_norm=clipped,raw_modules=module_norms)

def new(cfg,base,h,uniform,device):
    torch.manual_seed(cfg['seed'])
    if cfg['architecture']=='channel_coordination':
        net = ChannelPolicy(GaussianLocationChannel(base),h,uniform,cfg)
    else:
        net = StagedInformation(Location(base),h,uniform,cfg)
    net = net.double().to(device)
    opts={k:torch.optim.Adam(p,lr=cfg['learning_rate'],betas=tuple(cfg['betas'])) for k,p in
          [('design',net.design_parameters()),('posterior',net.belief.parameters()),('router',net.router.parameters())] if k!='router' or not uniform}
    return net,opts

@torch.no_grad()
def development(net,c,mode):
    dev=next(net.parameters()).device
    gs=streams(dev,c['validation_seed'])
    n=c['validation_cases'];m=net.model
    th=m.prior((n,),gs[0]);noise=torch.randn(n,net.horizon,m.obs_dim,generator=gs[1],device=dev,dtype=th.dtype)
    eps=route_noise(c['validation_seed']+1,0,n,net.horizon,dev)
    p=trajectory(net,th,noise,eps,c['deployment_sigma'])
    common=random_tokens(net,th,noise,gs[4])
    result={}
    for name,tokens in [('on_policy',p['tokens']),('common',common)]:
        hs,_=net.belief.encoder(tokens);lw,mu,sd=net.belief.parameters_at(hs)
        q=net.belief.log_density(hs,th[:,None]);gain=q-m.log_prior(th)[:,None]
        w=lw.exp()[...,None]
        tr=(w*(sd.square()+(mu-(w*mu).sum(-2,keepdim=True)).square())).sum((-1,-2))
        pit=(w*torch.special.ndtr((th[:,None,None]-mu)/sd)).sum(-2)
        coverage=((pit>.05)&(pit<.95)).double().mean((0,2))
        result[name]=dict(log_density=q.mean(0).tolist(),nll=-float(q.mean()),gain=gain.mean(0).tolist(),
                          terminal_gain_se=float(gain[:,-1].std()/math.sqrt(n)),coverage90=coverage.tolist(),
                          trace=tr.mean(0).tolist(),prior_trace=m.latent_dim)
    if mode=='spce':
        neg=m.prior((n,c['contrasts']),gs[3])
        result['provisional_or_joint_score']=float(prefix_scores(net,p,mode,neg)[:,-1].mean())
    else:result['provisional_or_joint_score']=result['on_policy']['gain'][-1]
    return result

def useful(result,c):
    lo,hi=c['validation_coverage']
    return all(r['gain'][-1]-1.96*r['terminal_gain_se']>c['minimum_terminal_ba_gain'] and lo<=r['coverage90'][-1]<=hi for r in (result['on_policy'],result['common']))

def count_updates(cfg,h,mode,uniform,completed):
    n=np.array([cfg[k] for k in ('posterior_only','provisional','expert_preparation','joint')])
    done=np.minimum(n,np.maximum(0,completed-np.r_[0,n.cumsum()[:-1]])).astype(int).tolist()
    B=cfg['batch_size'];n0,n1,n2,n3=done
    # Per complete expert trajectory. Empty history uses the single prior rule.
    d=4; nodes=2*d*(1+(h-1)*cfg['components']);future_nodes=2*d*(1+(h-2)*cfg['components'])
    expert_episodes=(n2+n3)*B
    counts = dict(posterior_only=n0,provisional=n1,expert_preparation=n2,joint=n3,router_updates=0 if uniform else n3,
                design_updates=n1+n2+n3,posterior_updates=completed,fresh_training_episodes=B*completed,
                realized_observations=B*completed*h,posterior_prefix_labels=B*completed*h,
                contrastive_likelihoods=B*(n1+n2+n3)*h*(cfg['contrasts']+1) if mode=='spce' else 0,
                ba_prefix_scores=B*(n1+n2+n3)*h if mode=='variational_ba' else 0,
                discrimination_means=expert_episodes*3*nodes,fisher_jacobians=expert_episodes*nodes,
                prospective_means=expert_episodes*6*future_nodes,prospective_likelihoods=expert_episodes*9*future_nodes)
    if cfg['architecture']=='channel_coordination':
        for key in ('discrimination_means','fisher_jacobians','prospective_means','prospective_likelihoods'):
            del counts[key]
        counts['history_only_design_updates']=counts.pop('provisional')
    return counts

def synchronize(device):
    if torch.device(device).type=='cuda':torch.cuda.synchronize()

def channel_bank(base, cfg, directory, horizon):
    """The standalone run needs only public benchmark code/configuration and frozen draws."""
    from src.research.location_baseline_study import locked_draws
    native = yaml.safe_load(Path(cfg['benchmark_lock']).read_text())
    view = native['research']['journal_protocol']['final_evaluation']
    lock = base['evaluation']
    bank = directory/'development_validation_bank.npz'
    arrays, digest = locked_draws(bank,view)
    if view['parent_sha256'] != lock['bank_sha256'] or view['scorer_sha256'] != lock['scorer_sha256']:
        raise ValueError('Benchmark and study locks disagree')
    if sha(directory/'routing_uniforms.npy') != lock['uniforms_sha256']:
        raise ValueError('Routing reference hash differs')
    if horizon==30:
        with np.load(bank,allow_pickle=False) as source:
            arrays = [source['truth'],source['noise'][:,:,None],source['contrasts']]
        digest = lock['bank_sha256']
    return arrays, dict(cases=lock['cases'], contrasts=lock['contrasts'], horizon=30, sigma=0.5,
                        chunk=view['contrast_chunk'], bank_sha256=lock['bank_sha256'],
                        scorer_sha256=lock['scorer_sha256'], uniforms_sha256=lock['uniforms_sha256'],
                        view_sha256=digest,view_horizon=horizon)


def main():
    ap=argparse.ArgumentParser()
    for k in ('config','bank-dir','experiments','receipt'):ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--estimator',choices=['spce','variational_ba'],required=True);ap.add_argument('--horizon',type=int,choices=[15,30],required=True)
    ap.add_argument('--method',choices=['moe-sboed','moe-sboed-uniform'],required=True)
    ap.add_argument('--staged-information',action='store_true');ap.add_argument('--moe-sboed-v6',action='store_true')
    ap.add_argument('--profile',action='store_true');ap.add_argument('--charged-seconds',type=int,default=0)
    a=ap.parse_args();cfg=yaml.safe_load(a.config.read_text())
    from src.research.v6_retirement import check_training
    check_training(a.config, cfg)
    for name in ('benchmark','training'):
        assert sha(Path(cfg[name+'_lock']))==cfg[name+'_lock_sha256']
    base=yaml.safe_load(Path(cfg['training_lock']).read_text())
    uniform=a.method.endswith('uniform');device='cuda'
    if not torch.cuda.is_available():raise RuntimeError('Requires an allocated GPU')
    net,opts=new(cfg,base,a.horizon,uniform,device)
    folder=allocate_run(a.experiments,a.config.stem+'_'+a.estimator+('_profile' if a.profile else ''),a.horizon,[a.method])
    with a.receipt.open('x') as f:f.write(str(folder)+'\n')
    (folder/'config.yaml').write_bytes(a.config.read_bytes())
    def save(name,obj):(folder/name).write_text(json.dumps(obj,indent=2,allow_nan=False))
    total=sum(cfg[k] for k in ('posterior_only','provisional','expert_preparation','joint'))
    save('manifest.json',dict(mode=a.estimator,horizon=a.horizon,method=a.method,allocation=count_updates(cfg,a.horizon,a.estimator,uniform,total),
                              lock=sha(a.config),gpu=torch.cuda.get_device_name(),deployment_sigma=cfg['deployment_sigma'],seed=cfg['deployment_seed']))
    start=time.monotonic()
    # The 100-episode RNG blocks and 500-peer router baseline are invariant
    # to physical execution chunking. Profile the largest viable grouping.
    paired_profile=a.receipt.parent/('profile-'+a.receipt.name.split('-')[-1])
    physical_chunks={}
    if not a.profile:
        profile_folder=Path(paired_profile.read_text().strip())
        physical_chunks=json.loads((profile_folder/'profile.json').read_text())['physical_chunks']
    if a.profile:
        durations={};start_at=1
        for key in ('posterior_only','provisional','expert_preparation','joint'):
            times=[]
            for j in range(3):
                synchronize(device);t=time.monotonic()
                phase=phase_at(start_at,cfg)[0]
                for size in (2000,1000,500,250,100):
                    if size>physical_chunks.get(phase,2000):continue
                    try:
                        update(net,cfg,a.estimator,start_at+j,opts,device,micro=size)
                        physical_chunks[phase]=size
                        break
                    except torch.cuda.OutOfMemoryError:
                        if size==100:raise
                        for op in opts.values():op.zero_grad(set_to_none=True)
                        torch.cuda.empty_cache()
                synchronize(device);times.append(time.monotonic()-t)
            durations[key]=times;start_at+=cfg[key]
        save('profile.json',dict(seconds=durations,physical_chunks=physical_chunks,projected_seconds=sum(cfg[k]*max(v[1:]) for k,v in durations.items()),
                                 peak_allocated=torch.cuda.max_memory_allocated(),wall_seconds=time.monotonic()-start,
                                 model_queries=dict(getattr(net,'calls',{}))))
        return
    max_step=0.;done=0;training_seconds=None;training_calls=None
    def finish(status):
        save('status.json',dict(status=status,completed_updates=done,wall_seconds=time.monotonic()-start,
                                 counts=count_updates(cfg,a.horizon,a.estimator,uniform,done),
                                 offline_seconds=training_seconds if training_seconds is not None else time.monotonic()-start,
                                 charged_profile_seconds=a.charged_seconds,
                                 offline_model_queries=training_calls if training_calls is not None else dict(getattr(net,'calls',{})),
                                 peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated()))
    boundaries=np.cumsum([cfg[k] for k in ('posterior_only','provisional','expert_preparation','joint')])
    for u in range(1,total+1):
        if time.monotonic()-start+a.charged_seconds+max_step+cfg['evaluation_reserve_seconds']>cfg['max_allocation_seconds']:
            finish('budget_stop');return
        t=time.monotonic();row=update(net,cfg,a.estimator,u,opts,device,micro=physical_chunks[phase_at(u,cfg)[0]]);synchronize(device)
        row['seconds']=time.monotonic()-t;max_step=max(max_step,row['seconds']);done=u
        if u<=5 or u%25==0:
            with (folder/'learning.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        if u in boundaries or u%100==0:
            torch.save(net.state_dict(),folder/'weights.tmp');(folder/'weights.tmp').replace(folder/'checkpoint.pt')
        if u in boundaries:
            result=development(net,cfg,a.estimator);save(f'validation-{u}.json',result)
            if a.estimator=='variational_ba' and u in boundaries[:2] and not useful(result,cfg):
                finish('BA_validation_failed');return
    torch.save(net.state_dict(),folder/'terminal.pt')
    synchronize(device);training_seconds=time.monotonic()-start;training_calls=dict(getattr(net,'calls',{}))
    if isinstance(net,ChannelPolicy):
        arrays,protocol=channel_bank(base,cfg,a.bank_dir,a.horizon)
    else:
        _,arrays,protocol=locked(dict(cfg,horizon=a.horizon),a.bank_dir)
    truth,noise,bank=[torch.as_tensor(x,device=device) for x in arrays];curves=[];heldout_tokens=[]
    online_seconds=0.;scorer_seconds=0.
    with torch.inference_mode():
        for i in range(0,len(truth),16):
            synchronize(device);tick=time.monotonic()
            eps=route_noise(cfg['deployment_seed'],i,16,a.horizon,device)
            path=trajectory(net,truth[i:i+16],noise[i:i+16],eps,cfg['deployment_sigma'])
            synchronize(device);online_seconds+=time.monotonic()-tick
            if i<cfg['validation_cases']:heldout_tokens.append(path['tokens'].cpu().numpy())
            tick=time.monotonic()
            curves.append(contrast_scores(net.model.benchmark,path,bank,16384,device)[0].numpy())
            synchronize(device);scorer_seconds+=time.monotonic()-tick
    x=np.concatenate(curves);np.save(folder/'canonical_curves.npy',x)
    np.savez_compressed(folder/'posterior_audit_cases.npz',tokens=np.concatenate(heldout_tokens),truth=truth[:cfg['validation_cases']].cpu().numpy())
    save('evaluation.json',dict(eig=float(x[:,-1].mean()),mcse=float(x[:,-1].std(ddof=1)/math.sqrt(len(x))),protocol=protocol,online_rollout_seconds=online_seconds,
                                scorer_seconds=scorer_seconds,rollout_batch=16))
    finish('completed')
if __name__=='__main__':main()

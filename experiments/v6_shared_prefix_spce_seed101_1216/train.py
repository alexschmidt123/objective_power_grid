"""Independent two-phase training and locked evaluation of the 128-feature V6."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.checkpoint import checkpoint

from src.results.run_directory import allocate_run
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.information_experts import InformationExperts, LocationQueries, grouped_credit
from src.research.moe_sboed.v6.information_training import prefix_scores, trajectory
from tools.moe_sboed.v6.staged_deployment import route_noise
from tools.moe_sboed.v6.staged_training import channel_bank, development, random_tokens, streams, useful

CONFIG = Path('configs/moe_sboed/v6/prior_optimized_queries.yaml')


def configuration(config=CONFIG):
    cfg = yaml.safe_load(config.read_text())
    for key in ('training','benchmark'):
        if hashlib.sha256(Path(cfg[key+'_lock']).read_bytes()).hexdigest() != cfg[key+'_lock_sha256']:
            raise ValueError('Benchmark or schedule lock changed')
    return cfg, yaml.safe_load(Path(cfg['training_lock']).read_text())


def new(cfg, base, horizon, uniform, device, policy_type=InformationExperts):
    torch.manual_seed(cfg['seed'])
    net = policy_type(LocationQueries(base),horizon,uniform,cfg).double().to(device)
    groups = dict(design=net.design_parameters(), posterior=list(net.belief.parameters()))
    if not uniform:
        groups['router'] = list(net.router.parameters())
    opts = {key:torch.optim.Adam(params,lr=cfg['learning_rate'],betas=tuple(cfg['betas']))
            for key,params in groups.items()}
    return net,opts


def group_stages(seed, horizon, count):
    """Each group has uniform marginal stage probability, with balanced coverage."""
    rng = random.Random(seed)
    if horizon < 1 or count < 0:
        raise ValueError('Expected positive horizon and nonnegative group count')
    stages = []
    while len(stages) < count:
        stages.extend(rng.sample(range(horizon), min(horizon, count - len(stages))))
    return stages


def terminal_design_score(net, path, mode, negatives):
    if mode == 'variational_ba':
        return prefix_scores(net, path, mode)[:, -1]
    if mode != 'spce':
        raise ValueError('Unsupported terminal design estimator')
    return spce_design_scores(net, path, negatives)[0]


def spce_design_scores(net, path, negatives, prefix_stage=None, *, factual_split=None):
    """Score the terminal and optional prefix using one contrast set and likelihood pass."""
    if negatives is None or negatives.size(1) == 0:
        raise ValueError('Terminal sPCE requires prior contrasts')
    if prefix_stage is not None and not 0 < prefix_stage < len(path['actions']):
        raise ValueError('Design prefix must be strictly inside the trajectory')
    particles = torch.cat((path['truth'][:, None], negatives), 1)
    def log_likelihood(x, y):
        return net.model.benchmark.log_likelihood(y[:, None], net.model.mean(particles, x[:, None]))
    def score_from_relative(relative):
        log_odds = relative.logsumexp(-1)
        return math.log(particles.size(1)) - torch.logaddexp(torch.zeros_like(log_odds), log_odds)

    relative = 0.
    prefix = None
    for t, (x, y) in enumerate(zip(path['actions'], path['observations']), start=1):
        ll = checkpoint(log_likelihood, x, y, use_reentrant=False)
        relative = relative + (ll[:, 1:] - ll[:, :1])
        if factual_split is not None:
            # Absolute evidences must survive for the likelihood ratio between routes.
            # Keep only the two detached sums, outside checkpoint recomputation.
            stage, before_route, from_route = factual_split
            before = (t - 1 < stage)[:, None]
            with torch.no_grad():
                before_route.add_(before * ll)
                from_route.add_((~before) * ll)
        if t == prefix_stage:
            prefix = score_from_relative(relative)
    return score_from_relative(relative), prefix



def posterior_loss(net, path):
    # The deterministic prefix weights sum to one and do not depend on theta or y.
    # Every prefix still receives a proper conditional log-density objective.
    states, _ = net.belief.encoder(path['tokens'].detach())
    nll = -net.belief.log_density(states, path['truth'].detach()[:,None])
    steps = torch.arange(1, nll.shape[1]+1, device=nll.device, dtype=nll.dtype)
    return ((steps/steps.sum())*nll).sum(-1).mean()


@torch.no_grad()
def broad_posterior_history(net, cfg, step, device):
    generators = streams(device, cfg['posterior_broad_seed'] + cfg['seed'] + 100003 * step)
    count = cfg['posterior_broad_batch']
    truth = net.model.prior((count,), generators[0])
    noise = torch.randn(count, net.horizon, net.model.obs_dim, device=device,
                        dtype=truth.dtype, generator=generators[1])
    tokens = random_tokens(net, truth, noise, generators[4])
    net.calls['posterior_only_episodes'] += count
    net.calls['posterior_only_simulator_interactions'] += count * net.horizon
    return dict(truth=truth, tokens=tokens)


def episode_counts(cfg, horizon, updates):
    design = cfg['batch_size'] * updates
    broad = cfg.get('posterior_broad_batch', 0) * updates
    return dict(design_episodes=design, posterior_only_episodes=broad, episodes=design + broad,
                observations=(design + broad) * horizon)


def training_contrasts(cfg, update):
    if update > cfg['uniform_updates']:
        return cfg.get('joint_contrasts', cfg['contrasts'])
    return cfg['contrasts']


def direct_likelihood_count(cfg, horizon, updates):
    early = min(cfg['uniform_updates'], updates)
    joint = updates - early
    particles = early * (cfg['contrasts'] + 1) + joint * (training_contrasts(cfg, updates) + 1)
    return cfg['batch_size'] * horizon * particles


def update(net,cfg,opts,u,mode,device,micro):
    prefix_stage = cfg.get('design_prefix_stage')
    if cfg.get('design_prefix_sampling') == 'balanced_interior':
        # Every interior step appears once per block. The schedule is independent
        # of the simulator, contrast bank, router exploration and observed scores.
        block, slot = divmod(u - 1, net.horizon - 1)
        schedule = random.Random(cfg['design_prefix_seed'] + block)
        prefix_stage = schedule.sample(range(1, net.horizon), net.horizon - 1)[slot]
    prefix_weight = cfg.get('design_prefix_weight', 0.)
    if prefix_stage is not None or prefix_weight:
        if (mode != 'spce' or prefix_stage is None or not 0 < prefix_stage < net.horizon
                or not 0 < prefix_weight < 1):
            raise ValueError('A weighted prefix requires sPCE, an interior stage and a weight in (0,1)')
    prefix_total = 0.
    batch = cfg['batch_size']
    broad_weight = cfg.get('posterior_broad_loss_weight', 0.)
    if cfg.get('posterior_broad_batch', 0):
        if mode != 'variational_ba' or not 0 < broad_weight < 1:
            raise ValueError('Broad posterior supervision requires BA and a valid mixture weight')
    elif broad_weight:
        raise ValueError('Broad posterior supervision requires fresh posterior-only histories')
    group = min(batch,cfg['credit_group'])
    if micro % group or batch % group:
        raise ValueError('Microbatch boundaries must preserve episode groups')
    contrasts = training_contrasts(cfg, u) if mode == 'spce' else 0
    joint = u>cfg['uniform_updates']
    net.phase = 'joint' if joint else 'uniform'
    routed = joint and not net.uniform
    progress = max(0,u-cfg['uniform_updates']-1)/max(1,cfg['joint_updates']-1)
    sigma = (1-progress)*cfg['router_sigma_start']+progress*cfg['router_sigma_end']
    stages = group_stages(cfg['seed']+701023*u,net.horizon,batch//group)
    gen = streams(device,cfg['seed']+100003*u)
    for opt in opts.values():
        opt.zero_grad(set_to_none=True)
    task_update = None
    if cfg.get('architecture') == 'collaborative_soft_v6':
        from tools.moe_sboed.v6.collaborative_soft import TaskUpdate
        task_update = TaskUpdate(net, cfg, u)
    total = nll = 0.
    log_saturation = mode == 'spce' and (u <= 5 or u % 25 == 0)
    saturated = 0
    for i in range(0,batch,micro):
        n=min(micro,batch-i)
        draws=[]
        for _ in range(n//group):
            theta = net.model.prior((group,),gen[0])
            noise = torch.randn(group,net.horizon,net.model.obs_dim,dtype=theta.dtype,device=device,generator=gen[1])
            eps = torch.randn(group,net.horizon,3,dtype=theta.dtype,device=device,generator=gen[2])
            neg = net.model.prior((group,contrasts),gen[3]) if mode=='spce' else None
            draws.append((theta,noise,eps,neg))
        theta,noise,eps,neg = [torch.cat(v) if v[0] is not None else None for v in zip(*draws)]
        net.belief.requires_grad_(False)
        net.router.requires_grad_(False)
        path=trajectory(net,theta,noise,eps,sigma)
        sampled = [stages[(i+j)//group] for j in range(n)] if routed else None
        factual_split = None
        if sampled is not None and mode == 'spce' and cfg.get('reuse_factual_likelihoods'):
            shape = (n, contrasts+1)
            factual_split = (torch.tensor(sampled, device=device), theta.new_zeros(shape), theta.new_zeros(shape))
        if prefix_stage is None and factual_split is None:
            score = design_objective = terminal_design_score(net, path, mode, neg)
        else:
            score, prefix = spce_design_scores(net, path, neg, prefix_stage, factual_split=factual_split)
            design_objective = score
            if prefix_stage is not None:
                design_objective = (1 - prefix_weight) * score + prefix_weight * prefix
                prefix_total += prefix.detach().sum().item() / batch
        if log_saturation:
            # Under the training contrast set, exp(score) / (L+1) is the
            # normalized likelihood of the true particle at the terminal stage.
            saturated += (score.detach() > math.log(.99*(contrasts+1))).sum().item()
        if routed:
            credit=grouped_credit(net,path,eps,sigma,sampled,mode,neg,
                                  factual_log_sums=None if factual_split is None else factual_split[1:],
                                  remaining_entropy=cfg.get('router_remaining_entropy', False))
            index=torch.tensor(sampled,device=device)
            rows=torch.arange(n,device=device)
            state=torch.stack([r['inputs'].detach() for r in path['records']],1)[rows,index]
            net.router.requires_grad_(True)
            mean=net.router(state)
            direction=eps[rows,index]*credit[:,None]*(net.horizon/sigma)
            (-(mean*direction.detach()).sum()/batch).backward()
            net.router.requires_grad_(False)
        if task_update is not None:
            task_update.accumulate(path, i)
        (-design_objective.sum()/batch).backward()
        total+=score.detach().sum().item()/batch
        net.belief.requires_grad_(True)
        fit=posterior_loss(net,path)
        (fit*(1-broad_weight)*n/batch).backward()
        nll+=fit.detach().item()*n/batch
    if broad_weight:
        broad_fit = posterior_loss(net, broad_posterior_history(net, cfg, u, device))
        (broad_weight * broad_fit).backward()
        broad_nll = broad_fit.detach().item()
    task_stats = task_update.apply() if task_update is not None else None
    norms={}
    for name,opt in opts.items():
        if name=='router' and not routed:
            continue
        params=opt.param_groups[0]['params']
        norms[name]=float(torch.nn.utils.clip_grad_norm_(params,cfg['group_gradient_cap'],error_if_nonfinite=True))
        opt.step()
    if u%cfg['decay_every']==0:
        for opt in opts.values():
            for g in opt.param_groups:
                g['lr']*=cfg['lr_decay']
    row = dict(update=u,phase=net.phase,spce_or_ba=total,posterior_nll=nll,raw_gradient_norm=norms)
    if prefix_stage is not None:
        row['prefix_stage'] = prefix_stage
        row['prefix_spce'] = prefix_total
        row['design_objective'] = (1 - prefix_weight) * total + prefix_weight * prefix_total
    if broad_weight:
        row.update(posterior_on_policy_nll=nll, posterior_broad_nll=broad_nll,
                   posterior_nll=(1-broad_weight)*nll + broad_weight*broad_nll)
    if mode == 'spce':
        row['training_contrasts'] = contrasts
    if task_stats is not None:
        row['auxiliary'] = task_stats
    if log_saturation:
        row['terminal_true_particle_mass_above_99pct_fraction'] = saturated / batch
    return row


def clock():
    torch.cuda.synchronize()
    return time.monotonic()


def main(config=CONFIG, policy_type=InformationExperts, route_flag='--routing-specialization', additional_configs=()):
    ap=argparse.ArgumentParser()
    ap.add_argument('--horizon',choices=(15,30),type=int,required=True)
    routing = ap.add_mutually_exclusive_group()
    routing.add_argument('--uniform', action='store_true')
    if policy_type is not InformationExperts:
        ap.add_argument(route_flag, action='store_true', help=argparse.SUPPRESS)
        ap.add_argument('--moe-sboed-v6', action='store_true', help=argparse.SUPPRESS)
        ap.add_argument('--config', type=Path, default=config)
        routing.add_argument('--method', choices=('moe-sboed', 'moe-sboed-uniform'))
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--receipt',type=Path,required=True)
    ap.add_argument('--experiments',type=Path,required=True)
    ap.add_argument('--bank-dir',type=Path,required=True)
    ap.add_argument('--charged-seconds',type=int,default=0)
    ap.add_argument('--estimator',choices=('spce','variational_ba'),default='spce')
    args=ap.parse_args()
    if policy_type is not InformationExperts:
        allowed = {path.resolve() for path in (config, *additional_configs)}
        if args.config.resolve() not in allowed:
            ap.error(f'Unexpected config for this policy: {args.config}')
        config = args.config
        if args.method is not None:
            args.uniform = args.method == 'moe-sboed-uniform'
    start=clock()
    cfg,base=configuration(config)
    if args.horizon not in cfg.get('study_horizons', (15,30)):
        ap.error(f'Unsupported horizon for {config}')
    if args.estimator not in cfg.get('estimators', ('spce', 'variational_ba')):
        ap.error(f'Unsupported estimator for {config}')
    net,opts=new(cfg,base,args.horizon,args.uniform,'cuda',policy_type)
    setup_seconds=clock()-start
    full=cfg['uniform_updates']+cfg['joint_updates']
    method='moe-sboed-uniform' if args.uniform else 'moe-sboed'
    folder=allocate_run(args.experiments,config.stem+'_'+args.estimator+('_profile' if args.profile else ''),args.horizon,[method])
    with args.receipt.open('x') as f:
        f.write(str(folder)+'\n')
    def save(name,data):
        (folder/name).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    (folder/'config.yaml').write_bytes(config.read_bytes())
    save('manifest.json',dict(method=method,estimator=args.estimator,horizon=args.horizon,seed=cfg['seed'],
                              initialization=net.initialization_receipt, setup_seconds=setup_seconds,
                              parameters={n:sum(p.numel() for p in m.parameters()) for n,m in net.named_children()},
                              gpu=torch.cuda.get_device_name(),dtype='float64',prior_allocation_seconds=args.charged_seconds))
    if args.profile:
        # Measure complete logical batches through the actual optimizer at each phase.
        timings={}
        chunks={}
        for phase,u in [('uniform',1),('joint',cfg['uniform_updates']+1)]:
            if cfg[phase+'_updates'] == 0:
                continue
            for micro in (2000,1000,500,200,100):
                try:
                    times=[]
                    for k in range(3):
                        tick=clock()
                        update(net,cfg,opts,u+k,args.estimator,'cuda',micro)
                        times.append(clock()-tick)
                    chunks[phase]=micro
                    timings[phase]=times
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro==100:
                        raise
                    for opt in opts.values():
                        opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        projection=setup_seconds+sum(cfg[p+'_updates']*max(times[1:]) for p,times in timings.items())
        save('profile.json',dict(seconds=timings,physical_chunks=chunks,projected_seconds=projection,
                                 wall_seconds=clock()-start,model_queries=dict(net.calls),
                                 peak_gpu_bytes=torch.cuda.max_memory_allocated()))
        return
    profile=args.receipt.with_name(args.receipt.name.replace('full-','profile-'))
    chunks=json.loads((Path(profile.read_text().strip())/'profile.json').read_text())['physical_chunks']
    validation_updates=cfg.get('validation_updates',(1000,6000,cfg['uniform_updates'],full))
    validation_cfg=dict(cfg, contrasts=cfg.get('validation_spce_contrasts',cfg['contrasts']))
    for u in range(1,full+1):
        tick=clock()
        row=update(net,cfg,opts,u,args.estimator,'cuda',chunks['joint' if u>cfg['uniform_updates'] else 'uniform'])
        row['seconds']=clock()-tick
        if u<=5 or u%25==0:
            with (folder/'learning.jsonl').open('a') as f:
                f.write(json.dumps(row,allow_nan=False)+'\n')
        if u in validation_updates:
            result=development(net,validation_cfg,args.estimator)
            save(f'validation-{u}.json',result)
            if args.estimator=='variational_ba' and not useful(result,cfg):
                save('status.json',dict(status='BA_validation_failed',completed_updates=u,model_queries=dict(net.calls),
                                        **episode_counts(cfg,args.horizon,u)))
                return
        if u%100==0:
            torch.save(net.state_dict(),folder/'checkpoint.tmp')
            (folder/'checkpoint.tmp').replace(folder/'checkpoint.pt')
    offline=clock()-start
    save('training.json',dict(seconds=offline,**episode_counts(cfg,args.horizon,full),
                             contrastive_likelihoods=direct_likelihood_count(cfg,args.horizon,full) if args.estimator=='spce' else 0,
                             design_updates=full,posterior_updates=full,router_updates=0 if args.uniform else cfg['joint_updates'],
                             model_queries=dict(net.calls),peak_gpu_bytes=torch.cuda.max_memory_allocated()))
    arrays,protocol=channel_bank(base,cfg,args.bank_dir,args.horizon)
    truth,noise,bank=[torch.as_tensor(x,device='cuda',dtype=torch.float64) for x in arrays]
    if (len(truth),len(bank))!=(2000,1000000):
        raise ValueError('Incompatible evaluation draws')
    curves=[]
    statistics=[]
    rollout=scoring=0.
    net.phase='joint'
    with torch.inference_mode():
        for i in range(0,len(truth),16):
            tick=clock()
            eps=route_noise(cfg['deployment_seed'],i,16,args.horizon,'cuda')
            path=trajectory(net,truth[i:i+16],noise[i:i+16,:args.horizon],eps,cfg['deployment_sigma'])
            rollout+=clock()-tick
            statistics.append(torch.stack([torch.cat((r['g'],torch.stack(
                [v.square().mean(-1).sqrt() for v in r['responses']],-1)),1) for r in path['records']],1).cpu().numpy())
            tick=clock()
            curves.append(contrast_scores(net.model.benchmark,path,bank,16384,'cuda')[0].numpy())
            scoring+=clock()-tick
    scores=np.concatenate(curves)
    np.save(folder/'canonical_curves.npy',scores)
    np.save(folder/'gates_and_response_rms.npy',np.concatenate(statistics))
    save('evaluation.json',dict(eig=float(scores[:,-1].mean()),mcse=float(scores[:,-1].std(ddof=1)/math.sqrt(len(scores))),
                                protocol=protocol,rollout_seconds=rollout,scoring_seconds=scoring,batch=16))
    wall_seconds=clock()-start
    charged_seconds=args.charged_seconds+wall_seconds
    save('status.json',dict(status='completed',completed_updates=full,wall_seconds=wall_seconds,
                            charged_seconds=charged_seconds,
                            runtime_label='over-4-hour' if charged_seconds>14400 else 'within-4-hour'))


if __name__=='__main__':
    from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
    main(Path(__file__).resolve().with_name('shared_prefix_spce_10k.yaml'), CollaborativeSoft,
         route_flag='--shared-feature-coordination')

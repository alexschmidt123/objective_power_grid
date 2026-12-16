"""Fresh native Collaborative V6 runs. Training is offline; deployment is feed-forward."""
import argparse
import hashlib
import json
import math
import os
import resource
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn
import yaml

from src.results.run_directory import allocate_run
from src.research.benchmarks import LocationFinding
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.native_collaborative import RoutedNative
from src.research.upstream_vsoed import Logger
from src.research.vendor.vsoed import POST_APPROX
from src.research.vendor.vsoed.models import SOURCE
from src.research.vendor.vsoed.utils import set_random_seed
from tools.moe_sboed.v6.information_experts import configuration
from tools.moe_sboed.v6.staged_deployment import route_noise
from tools.moe_sboed.v6.staged_training import channel_bank, streams, useful

CONFIG = Path('configs/moe_sboed/v6/native_collaborative.yaml')


def save(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(path)


def digest(module):
    h = hashlib.sha256()
    for k,v in module.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def settings(config=CONFIG):
    cfg, base = configuration(config)
    native = yaml.safe_load(Path(cfg['benchmark_lock']).read_text())
    profile = native['research']['journal_protocol']['native_vsoed_profile']
    return dict(cfg,**profile),base,native


def mixture_components(gmm, inputs):
    features = gmm.feature_net(inputs)
    shape = (len(inputs), gmm.n_mixture, gmm.n_theta)
    means = gmm.mu_net(features).sigmoid().reshape(shape)
    means = means * (gmm.mu_bounds[:, 1] - gmm.mu_bounds[:, 0]) + gmm.mu_bounds[:, 0]
    scales = gmm.sigma_net(features).sigmoid().reshape(shape) * gmm.max_sigmas + 1e-5
    return gmm.weight_net(features), means, scales


class NormalizedLocationPosterior(POST_APPROX):
    """The native location benchmark uses a single model and diagonal Gaussians."""
    def log_poi_post(self, stage=None, ds_hist=None, ys_hist=None, params=None, inputs=None):
        if stage is None:
            stage = self.stages_incre[-1]
        if inputs is None:
            inputs = self.form_input(stage, ds_hist, ys_hist)
        logw, means, scales = mixture_components(self.poi_post_nets[stage][0], inputs)
        density = torch.distributions.Normal(means, scales)
        components = density.log_prob(params[:, None, :self.n_poi_max]).sum(-1)
        return torch.logsumexp(logw + components, dim=-1)


def build(cfg,h,uniform):
    set_random_seed(cfg['seed'])
    logger = Logger(100)
    model = SOURCE(multimodel=False,include_nuisance=False,include_goal=False)
    posterior_class = NormalizedLocationPosterior if cfg.get('normalized_ba_density', False) else POST_APPROX
    post = posterior_class(n_stage=h,n_design=2,n_obs=1,n_pois=[4],model_weight=0,
        poi_weight=1,goal_weight=0,n_mixture=8,mu_bounds={'poi':[[[-6,6]]*4]},
        max_sigmas={'poi':[[1.]*4]},truncnorm_info={'poi':[None]},prior=model,
        n_incre=h,share_interm_net=False,use_NFs=False,activate=nn.ReLU,
        poi_post_lrs=[cfg['posterior_lr']]*h,poi_post_lr_scheduler_gammas=[cfg['lr_decay']]*h,
        log_every=100,dowel=logger)
    a = RoutedNative(h,4,2,1,model,model,[[-4,4],[-4,4]],model.reward_fun,
        post.reward_fun,post_approx=post,actor_dimns=[256]*3,critic_dimns=[256]*3,activate=nn.ReLU)
    a.install_actor(cfg,uniform)
    logger.algorithm = a
    return a,logger


def train(a,logger,cfg):
    design = [p for p in a.actor_net.parameters() if p.requires_grad]
    actor_opt = torch.optim.Adam(design,lr=cfg['actor_lr'])
    critic_opt = torch.optim.Adam(a.critic_net.parameters(),lr=cfg['critic_lr'])
    actor_opt.register_step_pre_hook(a.tasks.add_gradient)
    if not cfg.get("joint_actor") and not cfg.get("expert_router_cycle"):
        actor_opt.register_step_post_hook(a.apply_route_gradient)
    a.train(n_update=cfg['updates'],n_newtraj=cfg['new_trajectories'],n_batch=cfg['replay_batch'],
        n_buffer_init=cfg['initial_replay'],n_buffer_max=cfg['replay_capacity'],
        buffer_device=next(a.actor_net.parameters()).device,discount=cfg['discount'],
        n_critic_update=cfg['critic_updates'],n_post_approx_update=cfg['posterior_updates'],
        actor_optimizer=actor_opt,critic_optimizer=critic_opt,
        actor_lr_scheduler=torch.optim.lr_scheduler.ExponentialLR(actor_opt,cfg['lr_decay']),
        critic_lr_scheduler=torch.optim.lr_scheduler.ExponentialLR(critic_opt,cfg['lr_decay']),
        lr_target=cfg['target_rate'],design_noise_scale=cfg['exploration'],
        design_noise_decay=cfg['exploration_decay'],transition=cfg['transition'],
        on_policy=False,use_PCE=False,frozen=-1,log_every=100,dowel=logger,save_path=None)


@torch.inference_mode()
def rollout(a,truth,noise,eps,broad=None):
    n,h=len(truth),a.n_stage
    ds=truth.new_zeros(n,h,2)
    ys=truth.new_zeros(n,h,1)
    dtype=next(a.actor_net.parameters()).dtype
    for t in range(h):
        if broad is None:
            x=a.form_actor_input(t,ds[:,:t].to(dtype),ys[:,:t].to(dtype))
            design=a.actor_net.action(x,eps[:,t].to(dtype))
        else:
            design=broad[:,t]
        ds[:,t]=design
        mu,sd=a.prior.deterministic(truth,ds[:,t])
        ys[:,t]=mu+sd*noise[:,t]
    return ds,ys


def deployment_noise(seed,first,n,h,device):
    # The canonical RNG always generates a CPU tensor, including under native CUDA defaults.
    with torch.device('cpu'):
        return route_noise(seed,first,n,h,device)


@torch.inference_mode()
def validate(a,cfg):
    device=next(a.actor_net.parameters()).device
    gs=streams(device,cfg['validation_seed'])
    n,h=cfg['validation_cases'],a.n_stage
    truth=torch.randn(n,4,generator=gs[0],device=device)
    noise=torch.randn(n,h,1,generator=gs[1],device=device)
    eps=deployment_noise(cfg['validation_seed']+1,0,n,h,device)
    broad=8*torch.rand(n,h,2,generator=gs[4],device=device)-4
    result={}
    saved=a.actor_net.sigma
    a.actor_net.sigma=cfg['deployment_sigma']
    try:
        for name,design in [('on_policy',None),('common',broad)]:
            ds,ys=rollout(a,truth,noise,eps,design)
            post=a.post_approx
            x=post.form_input(h-1,ds,ys)
            gain=post.log_poi_post(stage=h-1,params=truth,inputs=x)-a.prior.log_poi_prior(truth)
            gmm=post.poi_post_nets[h-1][0]
            lw,mu,sd=mixture_components(gmm,x)
            pit=(lw.exp()[:,:,None]*torch.special.ndtr((truth[:,None]-mu)/sd)).sum(1)
            coverage=((pit>.05)&(pit<.95)).float().mean()
            result[name]=dict(gain=[gain.mean().item()],terminal_gain_se=gain.std().item()/math.sqrt(n),
                              coverage90=[coverage.item()])
    finally:
        a.actor_net.sigma=saved
    return result


@torch.inference_mode()
def evaluate(a,cfg,base,native,args,folder):
    arrays,protocol=channel_bank(base,cfg,args.bank_dir,a.n_stage)
    device=next(a.actor_net.parameters()).device
    truth,noise,bank=[torch.as_tensor(v,device=device,dtype=torch.float64) for v in arrays]
    assert len(truth)==2000 and len(bank)==1000000
    benchmark=LocationFinding(native)
    a.actor_net.sigma=cfg['deployment_sigma']
    scores=[]
    rollout_time=score_time=0.
    for i in range(0,len(truth),16):
        th=truth[i:i+16]
        torch.cuda.synchronize()
        start=time.monotonic()
        eps=deployment_noise(cfg['deployment_seed'],i,len(th),a.n_stage,device)
        ds,ys=rollout(a,th,noise[i:i+16,:a.n_stage],eps)
        torch.cuda.synchronize()
        rollout_time+=time.monotonic()-start
        start=time.monotonic()
        path=dict(truth=th,actions=ds.unbind(1),observations=ys.unbind(1))
        value=contrast_scores(benchmark,path,bank,16384,device)[0]
        scores.append(value.numpy())
        torch.cuda.synchronize()
        score_time+=time.monotonic()-start
    curves=np.concatenate(scores)
    if curves.shape!=(2000,a.n_stage) or curves.dtype!=np.float64 or not np.isfinite(curves).all():
        raise ValueError('Invalid frozen-evaluation curves')
    np.save(folder/'canonical_curves.npy',curves)
    z=curves[:,-1]
    save(folder/'evaluation.json',dict(protocol=protocol,eig=float(z.mean()),mcse=float(z.std(ddof=1)/math.sqrt(len(z))),
         rollout_seconds=rollout_time,scoring_seconds=score_time,deployment_seed=cfg['deployment_seed'],
         deployment_sigma=0. if a.actor_net.uniform else a.actor_net.sigma))


class TrainingStop(Exception):
    pass


def run(args):
    config = getattr(args, 'config', None)
    cfg,base,native=settings(config) if config else settings()
    cfg['shared_feature_coordination'] = cfg.get('shared_feature_coordination', False) or getattr(args, 'shared_feature_coordination', False)
    cfg['normalized_expert_fusion'] = getattr(args, 'normalized_expert_fusion', False)
    cfg['normalized_ba_density'] = getattr(args, 'normalized_ba_density', False)
    if getattr(args, 'uniform_expert_start', False):
        cfg['uniform_start_updates'] = cfg['guided_updates']
        if not 0 < cfg['uniform_start_updates'] < cfg['updates']:
            raise ValueError('Uniform expert preparation must end before design training finishes')
    undiscounted = cfg.get('undiscounted_design', False) or getattr(args, 'undiscounted_design', False)
    if undiscounted:
        # Only the design critic's Bellman target changes. Preserve expert task four.
        cfg['auxiliary_discount'] = cfg['discount']
        cfg['discount'] = 1.0
    cfg['task_initialized_routing'] = cfg.get('task_initialized_routing', False) or getattr(args, 'task_initialized_routing', False)
    cfg['stage_peer_credit'] = (cfg.get('stage_peer_credit', False) and not args.uniform) or getattr(args, 'stage_peer_credit', False)
    if cfg['stage_peer_credit'] and (args.uniform or not cfg['task_initialized_routing'] or args.shared_expert_critic):
        raise ValueError('Stage peer credit requires the learned task-initialized actor and native critic')
    cfg['critic_route_control'] = (cfg.get('critic_route_control', False) and not args.uniform) or getattr(args, 'critic_route_control', False)
    if cfg['critic_route_control'] and not cfg['stage_peer_credit']:
        raise ValueError('Critic route control uses stage-balanced peer credit.')
    cfg['shared_expert_critic'] = args.shared_expert_critic
    cfg['posterior_validation_mode'] = args.posterior_validation_mode
    method='moe-sboed-uniform' if args.uniform else 'moe-sboed'
    campaign = 'native_collaborative_v6_shared_critic_ba' if args.shared_expert_critic else 'native_collaborative_v6_ba'
    report_only = args.posterior_validation_mode == 'report-only'
    if cfg['task_initialized_routing']:
        campaign += '_task_init_effect_router'
    if cfg['stage_peer_credit']:
        campaign += '_stage_peer_credit'
    if cfg['critic_route_control']:
        campaign += '_critic_control'
    if undiscounted:
        campaign += '_undiscounted_design'
    if 'uniform_start_updates' in cfg:
        campaign += '_uniform_expert_start'
    if cfg['shared_feature_coordination']:
        campaign += '_shared_features'
    if cfg['normalized_expert_fusion']:
        campaign += '_normalized_fusion'
    if cfg['normalized_ba_density']:
        campaign += '_normalized_density'
    if cfg.get('joint_actor'):
        campaign = 'v6_joint_actor_ba'
    if cfg.get('expert_router_cycle'):
        campaign = 'v6_native_ba_interleaved_7_2'
    if args.posterior_validation_mode == 'skip':
        campaign += '_no_posterior_validation'
    if report_only:
        campaign += '_report_only'
    folder=allocate_run(args.experiments,campaign,args.horizon,[method])
    with args.receipt.open('x') as f:
        f.write(str(folder)+'\n')
    start=time.monotonic()
    a,logger=build(cfg,args.horizon,args.uniform)
    save(folder/'config.json',dict(cfg,horizon=args.horizon))
    save(folder/'manifest.json',dict(method=method,seed=cfg['seed'],horizon=args.horizon,
         initialization='fresh actor, critic, posterior, optimizers and replay',
         task_calibration=a.actor_net.calibration,
         actor=digest(a.actor_net),critic=digest(a.critic_net),
         posterior=[digest(n[0]) for n in a.post_approx.poi_post_nets.values()],
         parameters={k:sum(p.numel() for p in m.parameters()) for k,m in a.actor_net.named_children()},
         critic_parameters=sum(p.numel() for p in a.critic_net.parameters()),
         posterior_parameters=sum(p.numel() for nets in a.post_approx.poi_post_nets.values() for p in nets[0].parameters()),
         gpu=torch.cuda.get_device_name(),training_dtype='float32',scoring_dtype='float64',
         git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
         allocated_job=os.getenv('SLURM_JOB_ID'),prior_allocation_seconds=args.charged_seconds))
    checks=0
    failed_checks=[]
    def observe():
        nonlocal checks
        step=a.update
        if step==1 or step%100==0 or step==cfg['updates']:
            with (folder/'learning.jsonl').open('a') as f:
                f.write(json.dumps(dict(update=step,native_reward=a.averaged_reward,
                        **(dict(expert_updates=a.expert_steps, router_updates=a.route_steps)
                           if cfg.get('expert_router_cycle') else {}),
                        **(dict(raw_centered_score_second_moments=a.credit_second_moments.tolist())
                           if hasattr(a, 'credit_second_moments') else {}),
                        **(dict(peer_control_score_second_moments=a.control_second_moments.tolist())
                           if hasattr(a, 'control_second_moments') else {}),
                        router_norm=(float(torch.linalg.vector_norm(torch.stack([
                            p.grad.norm() for p in a.actor_net.router.parameters() if p.grad is not None
                        ]))) if cfg.get('joint_actor') and not args.uniform else a.router_norm),seconds=time.monotonic()-start),allow_nan=False)+'\n')
        if args.posterior_validation_mode != 'skip' and step in cfg['validation_updates']:
            result=validate(a,cfg)
            checks+=1
            save(folder/f'validation-{step}.json',result)
            if not useful(result,cfg):
                failed_checks.append(step)
                if not report_only:
                    raise TrainingStop('BA_validation_failed')
        if time.monotonic()-start+args.charged_seconds>=cfg['max_allocation_seconds']-cfg['evaluation_reserve_seconds']:
            raise TrainingStop('budget_stop')
    logger.journal_callback=observe
    status='completed'
    try:
        train(a,logger,cfg)
    except TrainingStop as exc:
        status=str(exc)
    torch.cuda.synchronize()
    step=a.update
    episodes=cfg['initial_replay']+cfg['new_trajectories']*step
    torch.save(a.actor_net.state_dict(),folder/'actor.pt')
    torch.save(a.critic_net.state_dict(),folder/'critic.pt')
    torch.save({t:nets[0].state_dict() for t,nets in a.post_approx.poi_post_nets.items()},folder/'posterior.pt')
    save(folder/'training.json',dict(seconds=time.monotonic()-start,episodes=episodes,
         simulator_interactions=episodes*a.n_stage,training_contrasts=0,
         auxiliary_hypothesis_likelihoods=a.tasks.query_count,validation_episodes=2*checks*cfg['validation_cases'],
         replay_likelihoods=a.replay_likelihoods,replay_posterior_rows=a.replay_posterior_rows,
         router_probe_head_decodes=a.actor_net.probe_decodes+a.actor_target_net.probe_decodes,
         router_critic_design_rows=a.route_critic_rows,
         uniform_start_updates_completed=min(step,cfg.get('uniform_start_updates',0)),
         design_updates=a.expert_steps,joint_actor_router_updates=step if cfg.get('joint_actor') and not args.uniform else 0,critic_updates=step*cfg['critic_updates'],router_updates=a.route_steps,
         posterior_updates=step*cfg['posterior_updates']*a.n_stage,
         validation_simulator_interactions=2*checks*cfg['validation_cases']*a.n_stage,
         peak_gpu_bytes=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
         process_cpu_seconds=time.process_time(),profile_charge_seconds=args.charged_seconds))
    if status=='completed':
        expected_routes = step - cfg.get('uniform_start_updates',0)
        expected_experts = step
        if cfg.get('expert_router_cycle'):
            expert, router = cfg['expert_router_cycle']
            cycles, tail = divmod(step, expert + router)
            expected_routes = cycles * router + max(0, tail - expert)
            if not args.uniform:
                expected_experts -= expected_routes
        if args.uniform or cfg.get('joint_actor'):
            expected_routes = 0
        assert (step, a.expert_steps, a.route_steps) == (cfg['updates'], expected_experts, expected_routes)
    should_evaluate = status == 'completed' or (report_only and status == 'budget_stop')
    if should_evaluate:
        if not all(p.isfinite().all().item() for p in a.actor_net.parameters()):
            raise FloatingPointError('Nonfinite actor at evaluation checkpoint')
        evaluate(a,cfg,base,native,args,folder)
        if (cfg.get('joint_actor') or cfg.get('expert_router_cycle')) and not args.uniform:
            fixed = folder / 'same_checkpoint_uniform'
            fixed.mkdir()
            a.actor_net.uniform = True
            try:
                evaluate(a,cfg,base,native,args,fixed)
            finally:
                a.actor_net.uniform = False
            learned = np.load(folder/'canonical_curves.npy')[:, -1]
            uniform = np.load(fixed/'canonical_curves.npy')[:, -1]
            difference = learned - uniform
            save(folder/'paired_routing.json', dict(
                cases=len(difference), learned_minus_uniform=float(difference.mean()),
                paired_case_mcse=float(difference.std(ddof=1)/math.sqrt(len(difference)))))
    save(folder/'status.json',dict(status=status,completed_updates=step,wall_seconds=time.monotonic()-start,
         posterior_validation_mode=args.posterior_validation_mode,failed_validation_updates=failed_checks,
         validation_checks=checks,frozen_evaluation_completed=should_evaluate))
    if status!='completed':
        raise SystemExit(3)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--horizon',type=int,required=True,choices=[15,30])
    parser.add_argument('--task-initialized-routing',action='store_true')
    parser.add_argument('--shared-feature-coordination', action='store_true')
    parser.add_argument('--normalized-expert-fusion', action='store_true')
    parser.add_argument('--normalized-ba-density', action='store_true')
    parser.add_argument('--uniform-expert-start', action='store_true')
    parser.add_argument('--undiscounted-design', action='store_true')
    parser.add_argument('--critic-route-control', action='store_true')
    parser.add_argument('--stage-peer-credit', action='store_true')
    routing = parser.add_mutually_exclusive_group()
    routing.add_argument('--uniform', action='store_true')
    routing.add_argument('--method', choices=('moe-sboed', 'moe-sboed-uniform'))
    parser.add_argument('--moe-sboed-v6', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--native-collaborative', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--shared-expert-critic', action='store_true',
                        help='Fit the value head on the four shared actor feature slots.')
    parser.add_argument('--posterior-validation-mode', choices=('enforce', 'report-only', 'skip'), default='enforce',
                        help='Use skip only for explicitly unvalidated joint BA runs; frozen evaluation is independent.')
    parser.add_argument('--bank-dir',type=Path,required=True)
    parser.add_argument('--experiments',type=Path,required=True)
    parser.add_argument('--receipt',type=Path,required=True)
    parser.add_argument('--charged-seconds',type=int,required=True)
    args=parser.parse_args()
    from src.research.v6_retirement import check_training
    joint_config = CONFIG.with_name('native_joint_actor.yaml')
    interleaved_config = CONFIG.with_name('native_ba_interleaved_7_2.yaml')
    if args.config and args.config.resolve() == interleaved_config.resolve():
        cfg, _, _ = settings(interleaved_config)
        check_training(interleaved_config, cfg)
        if (cfg.get('expert_router_cycle') != [7, 2] or cfg.get('joint_actor')
                or args.posterior_validation_mode == 'skip' or args.native_collaborative
                or args.task_initialized_routing or args.shared_feature_coordination
                or args.critic_route_control or args.stage_peer_credit or args.shared_expert_critic
                or args.uniform_expert_start or args.undiscounted_design
                or args.normalized_expert_fusion or args.normalized_ba_density):
            parser.error('The interleaved BA recipe uses the original collaborative actor and critic')
    elif args.config and args.config.resolve() == joint_config.resolve():
        # This entry point is restricted to the single-actor recipe. Historical
        # two-optimizer configurations continue through the retirement guard.
        cfg, _, _ = settings(joint_config)
        check_training(joint_config, cfg)
        if not cfg.get('joint_actor') or not cfg.get('task_initialized_routing'):
            parser.error('Expected the versioned joint BA actor configuration')
        if (args.native_collaborative or args.stage_peer_credit or args.critic_route_control
                or args.uniform_expert_start or args.undiscounted_design or args.shared_expert_critic
                or args.normalized_expert_fusion or args.normalized_ba_density
                or args.shared_feature_coordination or args.posterior_validation_mode == 'report-only'):
            parser.error('Incompatible training options for the joint BA actor')
    else:
        if args.posterior_validation_mode == 'skip':
            parser.error('Skipping posterior validation is limited to the joint BA configuration')
        check_training(args.config or CONFIG, {}, ['--native-collaborative'])
    if args.config and args.config.resolve() not in (CONFIG.with_name('native_shared_features.yaml').resolve(), joint_config.resolve(), interleaved_config.resolve()):
        parser.error('Select the versioned native shared-feature configuration')
    if args.method:
        args.uniform = args.method == 'moe-sboed-uniform'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    with torch.device('cuda'):
        run(args)


if __name__=='__main__':
    main()

"""Frozen-checkpoint deployment attribution on identical full-horizon cases."""
from pathlib import Path
import json
import numpy as np
import torch
from tools.moe_sboed.v6.native_collaborative import build, settings, channel_bank, rollout, deployment_noise
from src.research.benchmarks import LocationFinding
from src.research.location_evaluation import contrast_scores

@torch.inference_mode()
def main():
    root=Path.home()/'objective_power_grid/experiments'
    campaign=root/'v6_ba_critic_control_campaign_1209'
    paths=[Path((campaign/f).read_text().strip()) for f in ('full-2','uniform-reference')]
    cfg=json.loads((paths[0]/'config.json').read_text())
    _,base,native=settings()
    bankdir=root/'_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation'
    arrays,protocol=channel_bank(base,cfg,bankdir,30)
    assert all(protocol==json.loads((p/'evaluation.json').read_text())['protocol'] for p in paths)
    truth,noise,bank=[torch.as_tensor(a,device='cuda',dtype=torch.float64) for a in arrays]
    bench=LocationFinding(native)
    saved=[np.load(p/'canonical_curves.npy') for p in paths]
    out={'truth':truth.cpu().numpy()}
    for name in ('learned','learned_fixed','neutral_noise','learned_mean','independent_uniform'):
        idx=int(name=='independent_uniform')
        cfg=json.loads((paths[idx]/'config.json').read_text())
        a,_=build(cfg,30,bool(idx))
        actor=a.actor_net
        actor.load_state_dict(torch.load(paths[idx]/'actor.pt',weights_only=True))
        actor.eval()
        actor.sigma=0. if name=='learned_mean' else cfg['deployment_sigma']
        if name=='learned_fixed': actor.uniform=True
        if name=='neutral_noise': actor.mean=lambda x:x.new_zeros((*x.shape[:-1],3))
        terminal=a.post_approx.poi_post_nets[29][0]
        terminal.load_state_dict(torch.load(paths[idx]/'posterior.pt',weights_only=True)[29])
        curves=[]; metrics=[]; preferences=[]; posterior=[]
        for i in range(0,len(truth),16):
            th=truth[i:i+16]
            eps=deployment_noise(cfg['deployment_seed'],i,len(th),30,'cuda')
            d,y=rollout(a,th,noise[i:i+16],eps)
            path=dict(truth=th,actions=d.unbind(1),observations=y.unbind(1))
            score=contrast_scores(bench,path,bank,16384,'cuda')[0].numpy()
            curves.append(score)
            if name in ('learned','independent_uniform'):
                diff=th.reshape(-1,1,2,2)-d.unsqueeze(-2)
                dist=diff.square().sum(-1)
                b=1e-4+dist
                derivative=-2*diff/(b.square()*(.1+b.reciprocal().sum(-1,keepdim=True))).unsqueeze(-1)
                g=derivative.flatten(-2)
                fisher=(g.transpose(-1,-2)@g)/.25
                closest=dist.sqrt().amin(1)
                metrics.append(torch.stack([closest.amin(1),closest.amax(1), torch.linalg.eigvalsh(fisher)[:,0]],-1).cpu().numpy())
                post=a.post_approx
                x=post.form_input(29,d.float(),y.float())
                q=post.log_poi_post(stage=29,inputs=x,params=th.float())
                swapped=th.reshape(-1,2,2).flip(1).flatten(1).float()
                qs=post.log_poi_post(stage=29,inputs=x,params=swapped)
                prior=a.prior.log_poi_prior(th.float())
                posterior.append(torch.stack([q-prior,qs-prior],-1).cpu().numpy())
            if name=='learned':
                means=[]
                for t in range(30):
                    x=a.form_actor_input(t,d[:,:t].float(),y[:,:t].float())
                    z=actor.encoder(x); f=torch.stack([e(z) for e in actor.experts],-2)
                    means.append(actor.mean(actor.routing_state(x,z,f)))
                preferences.append(torch.stack(means,1).cpu().numpy())
        scores=np.concatenate(curves)
        assert scores.shape==(2000,30) and np.isfinite(scores).all()
        out[name]=scores
        if metrics:
            out[name+'_geometry']=np.concatenate(metrics)
            out[name+'_posterior']=np.concatenate(posterior)
            delta=scores-saved[idx]
            print(name,'terminal reproduction mean/max error',delta[:,-1].mean(),abs(delta[:,-1]).max(),flush=True)
        if preferences:out['mean_logits']=np.concatenate(preferences)
        print(name,'EIG',scores[:,-1].mean(),flush=True)
        np.savez(Path(__file__).with_name('diagnostic.npz'),**out)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
with torch.device('cuda'):
    main()

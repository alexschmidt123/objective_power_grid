"""Inference-only comparison on fresh simulated cases using one fixed checkpoint."""
import json
from pathlib import Path

import numpy as np
import torch
from tools.moe_sboed.v6.native_collaborative import build, deployment_noise, rollout, settings, channel_bank
from src.research.benchmarks import LocationFinding
from src.research.location_evaluation import contrast_scores


@torch.inference_mode()
def verify():
    torch.set_default_device('cuda')
    horizon, n = 30, 512
    root = Path.home() / 'objective_power_grid/experiments'
    run = Path((root/'v6_ba_critic_control_campaign_1209/full-2').read_text().strip())
    cfg = json.loads((run/'config.json').read_text())
    _, base, native = settings()
    bankdir = root/'_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation'
    arrays, protocol = channel_bank(base,cfg,bankdir,horizon)
    assert protocol == json.loads((run/'evaluation.json').read_text())['protocol']
    bank = torch.as_tensor(arrays[2],dtype=torch.float64)
    old,_ = build(cfg,horizon,False)
    new,_ = build(dict(cfg,relative_route=True),horizon,False)
    state = torch.load(run/'actor.pt',weights_only=True)
    for a in (old,new):
        a.actor_net.load_state_dict(state,strict=True)
        a.actor_net.eval()
        a.actor_net.sigma=cfg['deployment_sigma']
    rng=torch.Generator(device='cuda').manual_seed(91744731)
    truth=torch.randn(n,4,generator=rng,dtype=torch.float64)
    noise=torch.randn(n,horizon,1,generator=rng,dtype=torch.float64)
    eps=deployment_noise(91744732,0,n,horizon,'cuda')
    trajectories=[rollout(a,truth,noise,eps) for a in (old,new)]
    ds,ys=trajectories[0]
    pairs=torch.combinations(torch.arange(4))
    pair=pairs[torch.arange(n)%len(pairs)]
    shifts=[]
    for t in range(15,20):
        x=old.form_actor_input(t,ds[:,:t].float(),ys[:,:t].float())
        measures=[]
        for a in (old,new):
            actor=a.actor_net
            f=torch.stack([expert(actor.encoder(x)) for expert in actor.experts],-2)
            anchor=actor.decision((f*.25).flatten(-2))
            forced=[]
            for idx in pair.T:
                g=torch.full((n,4),.2)
                g.scatter_(1,idx[:,None],.4)
                forced.append(actor.decode((g[:,:,None]*f).flatten(-2),anchor))
            plus,minus=[actor.action(x,sign*eps[:,t].float()) for sign in (1,-1)]
            measures.append(torch.stack([(plus-minus).norm(dim=-1),(forced[0]-forced[1]).norm(dim=-1)],-1))
        shifts.append(torch.stack(measures))
    results=[]
    benchmark=LocationFinding(native)
    for d,y in trajectories:
        cells=[]
        for start in range(0,n,16):
            sl=slice(start,start+16)
            path=dict(truth=truth[sl],actions=d[sl].unbind(1),observations=y[sl].unbind(1))
            cells.append(contrast_scores(benchmark,path,bank,16384,'cuda')[0][:,-1].numpy())
        results.append(np.concatenate(cells))
    shifts=torch.stack(shifts).cpu().numpy()
    delta=results[1]-results[0]
    print(json.dumps(dict(cases=n, seed=91744731, median_shift=np.median(shifts,axis=(0,2)).tolist(),
                          mean_sPCE=[v.mean() for v in results], paired_change=delta.mean(),
                          paired_mcse=delta.std(ddof=1)/np.sqrt(n), bank=protocol['bank_sha256'])))
    np.savez(Path(__file__).with_name('readout-check.npz'),shifts=shifts,scores=results)

verify()

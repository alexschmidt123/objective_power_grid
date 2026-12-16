"""Read-only check of the T=30 router score on independent simulated histories."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from src.research.moe_sboed.v6.channel_coordination import crossfit_entropy_credit, posterior_branch_credit
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration, new


@torch.no_grad()
def audit(net, cfg, sigma):
    rng = torch.Generator().manual_seed(78291345)
    horizon, group = 30, cfg['credit_group']
    rows = []
    for stage in range(horizon):
        stage_rows = []
        # Chunk the likelihood calculation, then fit on the full production group.
        for start in range(0, group, 25):
            n = min(25, group-start)
            theta = net.model.prior((n,),rng)
            noise = torch.randn(n,horizon,1,generator=rng,dtype=theta.dtype)
            eps = torch.randn(n,horizon,3,generator=rng,dtype=theta.dtype)
            neg = net.model.prior((n,cfg['contrasts']),rng)
            path = trajectory(net,theta,noise,eps,sigma)
            def record(prefix, likelihoods, **kwargs):
                raw = posterior_branch_credit(prefix,likelihoods)
                entropy = posterior_branch_credit(prefix,likelihoods,remaining_entropy=True)
                # Signed Gaussian score in mean space, before the common T multiplier.
                w = eps[:,stage].square().sum(-1) / sigma**2
                truth_mass = (prefix + likelihoods[:,0]).softmax(-1)[:,0]
                # The final eight router inputs are the four physical shifts divided by four.
                shifts = path['records'][20]['inputs'][:,-8:].reshape(n,4,2)*4
                span = torch.cdist(shifts,shifts).amax((1,2))
                actions = torch.stack(path['actions'][:20],dim=1)
                coverage = torch.cdist(theta.reshape(n,2,2),actions).amin(-1).amax(-1)
                stage_rows.append(torch.stack((raw,entropy,w,truth_mass,span,coverage),dim=1))
                return raw

            with patch('src.research.moe_sboed.v6.channel_coordination.posterior_branch_credit',record):
                grouped_credit(net,path,eps,sigma,[stage]*n,'spce',neg)
        data = torch.cat(stage_rows)
        old,entropy,w = data[:,:3].T
        revised = crossfit_entropy_credit(old,entropy,w,group)
        scores = torch.stack((old,entropy,revised),dim=1)
        rows.append(torch.cat((w[:,None]*scores.square(),data[:,3:]),dim=1))

    result = {}
    for name,data in [('all',torch.cat(rows)),('final_ten',torch.cat(rows[20:]))]:
        result[name] = dict(episodes=len(data),original_m2=data[:,0].mean().item(),
                            entropy_m2=data[:,1].mean().item(),crossfit_m2=data[:,2].mean().item(),
                            truth_mass_over_99pct=(data[:,3]>.99).double().mean().item())
    data = torch.cat(rows)
    poor = data[data[:,5]>=data[:,5].quantile(.75)]
    result['step21'] = dict(median_probe_span=data[:,4].median().item(),
                            poor_coverage_quartile_median_probe_span=poor[:,4].median().item())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cfg,base = configuration(Path('configs/moe_sboed/v6/collaborative_shared_features.yaml'))
    net,_ = new(cfg,base,30,False,'cpu',CollaborativeSoft)
    print(json.dumps({'initial':audit(net,cfg,cfg['router_sigma_start'])}),flush=True)
    net.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True))
    print(json.dumps({'final':audit(net,cfg,cfg['deployment_sigma']),
                      'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()}),flush=True)

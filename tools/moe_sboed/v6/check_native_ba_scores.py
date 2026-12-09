"""Independent terminal sPCE spot-check for two saved native BA actors (CPU)."""
import argparse
import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import torch

from src.research.location_evaluation import contrast_scores
from tools.moe_sboed.v6.native_collaborative import build


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_observation(theta, action):
    power = 0.1
    for offset in (0, 2):
        dx = theta[..., offset] - action[..., 0]
        dy = theta[..., offset + 1] - action[..., 1]
        power = power + 1.0 / (1e-4 + dx*dx + dy*dy)
    return np.log(power)


def terminal_score(truth, designs, observations, contrasts):
    theta = np.concatenate([truth[None,:], contrasts])
    logs = np.zeros(len(theta), dtype=np.float64)
    for action, obs in zip(designs, observations):
        logs -= 2 * (obs - mean_observation(theta, action))**2
    peak = logs.max()
    return logs[0] - peak - np.log(np.exp(logs-peak).mean())


@torch.inference_mode()
def trajectory(actor, truth, noise, seed):
    h = len(noise)
    eps = torch.randn(h, 3, dtype=torch.float64,
                      generator=torch.Generator().manual_seed(seed)).float()
    designs = np.zeros((h,2))
    ys = np.zeros(h)
    for t in range(h):
        x = np.zeros(h + 3*(h-1), dtype=np.float32)
        x[t] = 1
        x[h:h+2*t] = designs[:t].reshape(-1)
        j = h + 2*(h-1)
        x[j:j+t] = ys[:t]
        designs[t] = actor.action(torch.from_numpy(x[None]), eps[t:t+1])[0].numpy()
        ys[t] = mean_observation(truth, designs[t]) + .5 * noise[t]
    return designs, ys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('learned','uniform','bank'):
        parser.add_argument('--'+arg, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    receipts = [read(p/'evaluation.json') for p in (args.learned,args.uniform)]
    assert receipts[0]['protocol'] == receipts[1]['protocol']
    assert sha(args.bank) == receipts[0]['protocol']['bank_sha256']
    assert receipts[0]['deployment_seed']==receipts[1]['deployment_seed']
    assert [r['deployment_sigma'] for r in receipts]==[.15,0.]
    configs = [read(p/'config.json') for p in (args.learned,args.uniform)]
    diff = {k:[c.get(k) for c in configs] for k in configs[0].keys() | configs[1].keys()
            if configs[0].get(k)!=configs[1].get(k)}
    print('configuration differences',diff)
    manifests=[read(p/'manifest.json') for p in (args.learned,args.uniform)]
    for k in ('actor','critic','posterior'):
        assert manifests[0][k] == manifests[1][k], k
    print('matching initial actor/critic/posteriors',len(manifests[0]['posterior']))
    bank = np.load(args.bank)
    scores=[]
    for i,p in enumerate((args.learned,args.uniform)):
        cfg=configs[i]
        assert manifests[i]['method'] == ('moe-sboed','moe-sboed-uniform')[i]
        a,_=build(cfg,30,bool(i))
        actor=a.actor_net
        actor.load_state_dict(torch.load(p/'actor.pt',map_location='cpu',weights_only=True))
        actor.eval()
        actor.sigma=receipts[i]['deployment_sigma']
        saved=np.load(p/'canonical_curves.npy')[:,-1]
        assert saved.shape==(2000,) and abs(saved.mean()-receipts[i]['eig']) < 1e-12
        scores.append(saved)
        print(manifests[i]['method'],sha(p/'actor.pt'))
        prior=np.asarray(bank['contrasts'],dtype=np.float64)
        for case in (0,999,1999):
            theta=bank['truth'][case].astype(np.float64)
            d,y=trajectory(actor,theta,bank['noise'][case],receipts[i]['deployment_seed']+100003*case)
            val=terminal_score(theta,d,y,prior)
            trajectory_data=dict(truth=torch.from_numpy(theta[None]),actions=torch.from_numpy(d[None]).unbind(1),
                                 observations=torch.from_numpy(y[None,:,None]).unbind(1))
            original=contrast_scores(SimpleNamespace(sigma=.5,calls=0),trajectory_data,torch.from_numpy(prior),
                                     chunk=16384,device='cpu')[0][0,-1].item()
            assert abs(val-original)<1e-9
            print('same trajectory scorer abs error',abs(val-original))
            print(case,'independent',val,'stored',saved[case],'abs_difference',abs(val-saved[case]))
    d=scores[0]-scores[1]
    print('paired mean, MCSE',d.mean(),d.std(ddof=1)/len(d)**.5)


if __name__=='__main__':
    main()

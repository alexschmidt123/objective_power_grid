"""Full canonical retrospective comparison on one frozen actor, case-paired noise."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
import yaml
from tools.moe_sboed.v6.independent_information import locked, make, sha
from tools.moe_sboed.v6.staged_deployment import route_noise
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.location_evaluation import contrast_scores

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    for flag in ('config','archive','bank-dir','out'): p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--shard',type=int,required=True)
    p.add_argument('--staged-diagnostic',action='store_true');p.add_argument('--moe-sboed-v6',action='store_true')
    p.add_argument('--method',choices=['moe-sboed'],required=True)
    a=p.parse_args()
    cfg=yaml.safe_load((a.archive/'config.yaml').read_text())
    rule=yaml.safe_load(a.config.read_text())
    assert cfg['horizon']==30 and cfg['estimator']=='spce' and 0<=a.shard<25
    assert sha(a.archive/'terminal.pt')=='a0b45f937b70caeffd3f99c14884657a822c51f32e9b2c866bf6f8303f697c74'
    base,arrays,protocol=locked(cfg,a.bank_dir)
    device='cpu'
    net=make(cfg,base,False,device)
    net.load_state_dict(torch.load(a.archive/'terminal.pt',weights_only=True,map_location=device));net.eval()
    truth,noise,bank=map(torch.as_tensor,arrays)
    st=a.shard*80; curves={}
    for kind in ('learned','centered'):
        hook=None
        if kind=='centered':
            hook=net.router.register_forward_hook(lambda m,inputs,out:torch.zeros_like(out))
        try:
            rows=[]
            for i in range(st,st+80,16):
                eps=route_noise(rule['deployment_seed'],i,16,30,device)
                path=trajectory(net,truth[i:i+16],noise[i:i+16],eps,rule['deployment_sigma'])
                rows.append(contrast_scores(net.model.benchmark,path,bank,16384,device)[0].numpy())
            curves[kind]=np.concatenate(rows)
        finally:
            if hook: hook.remove()
    assert all(np.isfinite(x).all() for x in curves.values())
    np.savez_compressed(a.out/f'scores-{a.shard:02}.npz', ids=np.arange(st,st+80),**curves)
    if a.shard==0:(a.out/'protocol.json').write_text(json.dumps(protocol,indent=2))
if __name__=='__main__':main()

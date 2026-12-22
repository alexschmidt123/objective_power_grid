"""Frozen diagnostic on new common draws. No optimizer or primary-bank access."""
from pathlib import Path
import hashlib
import json
import sys
import torch
import numpy as np
from src.research.moe_sboed.v6.history_soft_moe import LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.location_evaluation import contrast_scores
from tools.moe_sboed.v6.information_experts import configuration, new, terminal_design_score

study = Path(__file__).parent
primary = json.loads((study/'summary.json').read_text())
job, k = sys.argv[1], 16
from src.research.moe_sboed.v6.expert_gate import LocationExpertGate
assert k in (8,16)
h = 30
torch.set_num_threads(3)


def model(mode='full', initial=False):
    cell = primary['arms'][mode]
    root = Path(cell['path'])
    cfg, base = configuration(root/'config.yaml')
    assert cfg['contrasts'] == 1000*k
    net, _ = new(cfg,base,h,mode=='uniform','cpu',LocationExpertGate if mode in ('adaptive','stage') else LocationSoftMoE)
    if not initial:
        cp = root/'checkpoint.pt'
        assert hashlib.sha256(cp.read_bytes()).hexdigest() == cell['checkpoint']
        net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    return net.eval()


def summary(v):
    return [float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]

import ctypes
import os
from torch.nn.functional import normalize
n = 768
rng = np.random.default_rng(898310)
truth, eps, bank, caltruth, calnoise = [torch.from_numpy(rng.standard_normal(shape)) for shape in
    ((n,4),(n,h,1),(1000000,4),(n,4),(n,h,1))]
scorer = ctypes.CDLL('./score.so')
func = scorer.terminal
buf = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
func.argtypes = [buf]*5+[ctypes.c_int]*3
func.restype = None
threads = int(os.environ['SLURM_CPUS_PER_TASK'])



@torch.inference_mode()
def main():
    net=model('adaptive')
    net.fixed_weights=torch.tensor(primary['arms']['adaptive']['controls']['step_means'],dtype=torch.float64)
    path=trajectory(net,truth,eps)
    x=torch.stack(path['actions'],1)
    y=torch.stack(path['observations'],1)
    result={}
    def score(xx,yy,t):
        z=np.empty(n,dtype=np.float64)
        torch.set_num_threads(threads)
        func(truth.numpy(),bank.numpy(),xx[:,:t].contiguous().numpy(),yy[:,:t].contiguous().numpy(),z,n,len(bank),t)
        torch.set_num_threads(3)
        return z
    ref=contrast_scores(net.model.benchmark,dict(truth=truth[:2],
        actions=[v[:2] for v in path['actions']], observations=[v[:2] for v in path['observations']]),bank,16384,'cpu')[0].numpy()
    prev=score(x,y,5)
    net.control='step_mean'
    for t in range(6,11):
        raw,_=net(path['tokens'][:,:t-1])
        alt=net.model.feasible(raw,path['actions'][:t-1])
        xx,yy=x.clone(),y.clone()
        xx[:,t-1]=alt
        yy[:,t-1]=net.model.mean(truth,alt)+net.model.sigma*eps[:,t-1]
        original,changed=score(x,y,t),score(xx,yy,t)
        np.testing.assert_allclose(ref[:,t-1],original[:2],rtol=0,atol=1e-9)
        result[t]=dict(shift=summary((alt-x[:,t-1]).norm(dim=-1).numpy()),
            original=summary(original-prev),mean=summary(changed-prev),benefit=summary(original-changed))
        print(t,result[t],flush=True)
        prev=original
    (study/f'prefix_{job}.json').write_text(json.dumps(result,indent=2,allow_nan=False))

main()

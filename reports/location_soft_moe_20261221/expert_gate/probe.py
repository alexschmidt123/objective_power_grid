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


def score(net, path):
    y = np.empty(n, dtype=np.float64)
    x = torch.stack(path['actions'],1).contiguous().numpy()
    obs = torch.stack(path['observations'],1).contiguous().numpy()
    # Use the allocated team for the OpenMP likelihood loop.
    torch.set_num_threads(threads)
    func(truth.numpy(),bank.numpy(),x,obs,y,n,len(bank),h)
    torch.set_num_threads(3)
    check = dict(truth=truth[:2],actions=[x[:2] for x in path['actions']],
                 observations=[x[:2] for x in path['observations']])
    ref = contrast_scores(net.model.benchmark,check,bank,16384,'cpu')[0].numpy()[:,-1]
    np.testing.assert_allclose(y[:2],ref,atol=1e-9,rtol=0)
    assert np.isfinite(y).all()
    return y



@torch.inference_mode()
def main():
    a,u = model('adaptive'),model('uniform')
    a.fixed_weights = torch.tensor(primary['arms']['adaptive']['controls']['step_means'],dtype=torch.float64)
    orig = a.forward
    def switch(prefix, **kwargs):
        t = prefix.size(1)+1
        a.control = 'step_mean' if start<=t<=end else 'primary'
        if lo<=t<=hi:
            return u(prefix,**kwargs)
        return orig(prefix,**kwargs)
    a.forward = switch
    runs = [('adaptive',0,0,0,0),('uniform',0,0,1,30),
            ('mean1_5',1,5,0,0),('mean6_10',6,10,0,0),
            ('mean11_30',11,30,0,0),('mean_all',1,30,0,0),
            ('uniform_first10',0,0,1,10),('uniform_last20',0,0,11,30),
            ('stage',0,0,0,0),('full',0,0,0,0)]
    out=dict(seed=898310,n=n,k=len(bank),arms={})
    vals={}
    save={}
    for name,start,end,lo,hi in runs:
        net = model(name) if name in ('stage','full') else a
        path = trajectory(net,truth,eps)
        x = torch.stack(path['actions'],1)
        if name in ('adaptive','uniform'):
            ctrl = trajectory(model(name),truth,eps)
            torch.testing.assert_close(x, torch.stack(ctrl['actions'],1),rtol=0,atol=1e-10)
        if name in ('adaptive','uniform','stage','full'):
            save[name]=x.numpy()
        if name.startswith('mean'):
            torch.testing.assert_close(x[:,:start-1],torch.tensor(save['adaptive'][:,:start-1]))
        if name.startswith('uniform_'):
            torch.testing.assert_close(x[:,:10],torch.tensor(save['uniform' if lo==1 else 'adaptive'][:,:10]))
        y = vals[name] = score(net,path)
        v=dict(eig=summary(y),vs_adaptive=summary(y-vals['adaptive']))
        if 'uniform' in vals:
            v['vs_uniform']=summary(y-vals['uniform'])
        out['arms'][name]=v
        print(name,v,flush=True)
    np.savez_compressed(study/f'probe_{job}.npz',truth=truth.numpy(),**save,**{'y_'+i:v for i,v in vals.items()})
    (study/f'probe_{job}.json').write_text(json.dumps(out,indent=2,allow_nan=False))


main()

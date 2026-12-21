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
job, k = sys.argv[1], int(sys.argv[2])
assert k in (8,16)
h = 30
torch.set_num_threads(3)


def model(mode='full', initial=False):
    cell = primary[str(h)]['k'+str(k)]['arms'][mode]
    root = Path(cell['path'])
    cfg, base = configuration(root/'config.yaml')
    assert cfg['contrasts'] == 1000*k
    net, _ = new(cfg,base,h,mode=='uniform','cpu',LocationSoftMoE)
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
n = 512
rng = np.random.default_rng(489224)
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


def cosine(x):
    x = normalize(x,dim=-1)
    return float(((x@x.transpose(1,2)).sum((1,2))-4).mean()/12)


@torch.inference_mode()
def main():
    full = model()
    baseline = model('uniform')
    # Independent cases establish a fixed per-stage average. Never pool test episodes.
    fixed = []
    def collect(module, args, output):
        d,c = output
        fixed.append((d.mean(0,keepdim=True), c.mean(0,keepdim=True)))
    handle = full.router.register_forward_hook(collect)
    trajectory(full,caltruth,calnoise)
    handle.remove()
    assert len(fixed)==h
    def exchange(module, args, output):
        d,c = output
        t = d.size(1)
        fd,fc = fixed[t-1]
        if mode in ('fixed_D','fixed_both'):
            d = fd.expand_as(d)
        if mode in ('fixed_C','fixed_both'):
            c = fc.expand_as(c)
        if mode == 'shared_D':
            d = d.mean(-1,keepdim=True).expand_as(d)
        if mode in ('equal_D','equal_both'):
            d = torch.full_like(d,1/t)
        if mode in ('equal_C','equal_both'):
            c = torch.full_like(c,.25)
        return d,c
    handle = full.router.register_forward_hook(exchange)
    out = dict(k=k, h=h, seed=489224, cases=n, contrasts=len(bank), steps=[], arms={})
    vals = {}
    for mode in ('full','fixed_C','fixed_D','fixed_both','shared_D','equal_D','equal_C','equal_both','trained_uniform'):
        net = baseline if mode=='trained_uniform' else full
        path = trajectory(net,truth,eps)
        if mode == 'full':
            original = path
            for t,r in enumerate(path['records']):
                d,g,s = r['dispatch'],r['g'],r['slots']
                f = torch.stack(r['responses'],1)
                center = s.mean(1,keepdim=True)
                # For one slot per expert, t=0 is the empty-prefix token.
                cur = net.history_states(path['tokens'][:,:t])[:,-1:]
                out['steps'].append(dict(t=t+1, input_cos=cosine(s), output_cos=cosine(f),
                    slot_spread=float((s-center).norm(dim=-1).mean()/center.norm(dim=-1).mean()),
                    correction=float((s-cur).norm(dim=-1).mean()/cur.norm(dim=-1).mean()),
                    dispatch_tv=float(.5*(d-1/(t+1)).abs().sum(1).mean()),
                    unique_dispatch_tv=float(.5*(d-d.mean(2,keepdim=True)).abs().sum(1).mean()),
                    weight_sd=float(g.std(0).mean()),mean=g.mean(0).tolist()))
        if mode not in ('full','trained_uniform'):
            shifts=[]
            for t in range(h):
                raw,_ = net(original['tokens'][:,:t])
                forced = net.model.feasible(raw,[])
                shifts.append(float((forced-original['actions'][t]).norm(dim=-1).mean()))
        y = vals[mode] = score(net,path)
        v = dict(eig=summary(y),change=summary(y-vals['full']))
        if mode not in ('full','trained_uniform'):
            v['same_history_shift'] = shifts
        out['arms'][mode]=v
        print(mode,v['eig'],v['change'],flush=True)
    handle.remove()
    out['casewise_D_C_interaction'] = summary(vals['full']-vals['fixed_C']-vals['fixed_D']+vals['fixed_both'])
    (study/f'route_effects_{job}.json').write_text(json.dumps(out,indent=2,allow_nan=False))


main()

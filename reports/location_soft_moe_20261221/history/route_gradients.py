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

import torch.nn.functional as F
torch.set_num_threads(6)
n = 512
b = 32
results = dict(k=k,h=h,seed=781608,episodes=n,contrasts=1000*k)
for initial in [False,True]:
    net = model(initial=initial)
    gen = torch.Generator().manual_seed(781608)
    truth = torch.randn(n,4,generator=gen,dtype=torch.double)
    eps = torch.randn(n,h,1,generator=gen,dtype=torch.double)
    grads, scores = [], []
    phi = net.router.phi
    for offset in range(0,n,b):
        # Zero perturbations leave the original rollout intact. The two
        # independent copies give each branch's contribution to dEIG/dPhi.
        dd,cc = [phi.new_zeros((b,*phi.shape),requires_grad=True) for _ in range(2)]
        def split(module,args,output):
            x = args[0]
            x = F.layer_norm(x,(x.size(-1),))
            base = x @ module.phi
            d = (base + x @ dd).softmax(1)
            c = (base + x @ cc).softmax(2)
            if offset == 0:
                torch.testing.assert_close(d,output[0])
                torch.testing.assert_close(c,output[1])
            return d,c
        handle = net.router.register_forward_hook(split)
        path = trajectory(net,truth[offset:offset+b],eps[offset:offset+b])
        handle.remove()
        neg = torch.randn(b,k*1000,4,dtype=torch.double,generator=gen)
        v = terminal_design_score(net,path,'spce',neg)
        gd,gc,gt = torch.autograd.grad(v.sum(),(dd,cc,phi))
        torch.testing.assert_close((gd+gc).sum(0),gt,atol=1e-7,rtol=1e-9)
        grads.append(torch.stack([gd.flatten(1),gc.flatten(1)],1))
        scores.append(v.detach())
        del v,path,neg
    a = torch.cat(grads)
    scores = torch.cat(scores)
    assert torch.isfinite(a).all()
    gd,gc = a.unbind(1)
    truth_mass = scores.exp()/(k*1000+1)
    assert truth_mass.max() <= 1.0000001
    def norm(x):
        return float(x.norm())
    def rms(x):
        return norm(x)/np.sqrt(len(x))
    def cos(x,y):
        return float((x*y).sum()/(x.norm()*y.norm()+1e-60))
    def describe(g):
        norms = g.norm(dim=1)
        # Sum of norms is a measure of gradient magnitude, not a causal effect.
        return dict(rms=rms(g), median=float(norms.median()),mean_norm=norm(g.mean(0)),
                    effective_cases=float(norms.sum()**2/norms.square().sum()),
                    top10_fraction=float(norms.topk(10).values.sum()/norms.sum()))
    result = dict(dispatch=describe(gd),combine=describe(gc),total=describe(gd+gc),
        dispatch_over_combine_rms=rms(gd)/rms(gc),mean_gradient_cosine=cos(gd.mean(0),gc.mean(0)),
        casewise_cosine=cos(gd,gc),over99=float((truth_mass>.99).double().mean()),
        active=int((truth_mass<.99).sum()),score=summary(scores.numpy()))
    print('initial',initial,result,flush=True)
    results['initial' if initial else 'final']=result
(study/f'route_gradients_{job}.json').write_text(json.dumps(results,indent=2,allow_nan=False))

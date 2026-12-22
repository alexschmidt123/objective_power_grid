"""Test the actual mode before profiling. All draws and parameters are disposable."""
import math
import sys
import torch
from tools.moe_sboed.v6.normalized_history import CONFIGS, NormalizedHistoryPolicy
from tools.moe_sboed.v6.information_experts import (
    configuration, new, terminal_design_score, spce_design_scores, update)
from src.research.moe_sboed.v6.information_training import trajectory

device,mode,seed,h = sys.argv[1:]
seed,h = int(seed),int(h)
cfg,base = configuration(CONFIGS[mode])
assert seed == cfg['seed'] and h in cfg['study_horizons'] and cfg['mixing'] == mode
assert cfg['contrasts']==16000 and cfg['joint_updates']==20000
net,opts = new(cfg,base,h,mode=='uniform',device,NormalizedHistoryPolicy)
assert net.control=='primary'
assert net.initialization_receipt['inherited_checkpoints']==0
assert sum(p.numel() for p in net.router.parameters())==(0 if net.uniform else 513)
gen = torch.Generator(device=device).manual_seed(271828+h)
th,eps,neg = [torch.randn(*s,device=device,dtype=torch.float64,generator=gen)
              for s in [(4,4),(4,h,1),(4,16000,4)]]
path = trajectory(net,th,eps)
a = terminal_design_score(net,path,'spce',neg)
b = spce_design_scores(net,path,neg)[0]
torch.testing.assert_close(a,b,rtol=1e-11,atol=1e-9)
params = tuple(net.parameters())
ga = torch.autograd.grad(a.sum(),params,retain_graph=True)
gb = torch.autograd.grad(b.sum(),params)
for x,y in zip(ga,gb):
    torch.testing.assert_close(x,y,rtol=1e-8,atol=1e-7)
smoke = dict(cfg,seed=627181,batch_size=8,credit_group=4,contrasts=257)
rec = update(net,smoke,opts,1,'spce',device,4)
assert all(z>0 and math.isfinite(z) for z in rec['raw_gradient_norm'].values())
print('PASS',device,h,seed,mode,rec['raw_gradient_norm'],flush=True)

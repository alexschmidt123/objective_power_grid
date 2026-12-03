"""Same factual derivative on the earlier version, checked against its saved actions."""
import json,hashlib
from pathlib import Path
import numpy as np
import torch,yaml
from tools.moe_sboed.v6.staged_training import new
from tools.moe_sboed.v6.staged_deployment import route_noise

torch.set_num_threads(1)
q=Path.home()/'channel_information_1201'
bank=Path.home()/'objective_power_grid/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation/development_validation_bank.npz'
with np.load(bank) as b:
    noise=torch.from_numpy(b['noise'][:128].copy())
    theta=torch.from_numpy(b['truth'][:128].copy())
ref=json.loads((Path.home()/'objective_power_grid/reports/v6_channel_coordination_seed101_20261201/RECEIPTS.json').read_text())
out={}
for i in range(4):
    p=Path((q/f'full-{i}').read_text().strip()); h=15 if i<2 else 30
    cfg=yaml.safe_load((p/'config.yaml').read_text());base=yaml.safe_load(Path(cfg['training_lock']).read_text())
    assert hashlib.sha256((p/'terminal.pt').read_bytes()).hexdigest()==ref['runs'][str(i)]['checkpoint_sha256']
    net,_=new(cfg,base,h,bool(i%2),'cpu');net.load_state_dict(torch.load(p/'terminal.pt',weights_only=True,map_location='cpu'))
    net.eval().requires_grad_(False)
    with np.load(p/'posterior_audit_cases.npz') as data:
        orig=data['tokens'][:,:,:2]*net.model.benchmark.action_scale
    grad=[];err=0.
    for start in range(0,128,16):
        sl=slice(start,start+16);state=net.initial(16);xs=[]
        eps=route_noise(cfg['deployment_seed'],start,16,h,'cpu')
        z=noise[sl,0:1].clone().requires_grad_()
        for t in range(h):
            x,_=net.step(state,xs,t,eps[:,t],cfg['deployment_sigma'])
            y=net.model.mean(theta[sl],x)+net.model.sigma*(z if t==0 else noise[sl,t:t+1])
            xs.append(x);state=net.observe(state,net.model.token(x,y))
        v=torch.cat([torch.autograd.grad(x[:,k].sum(),z,retain_graph=True)[0] for k in (0,1)],1)
        grad.extend(v.norm(dim=1).detach().tolist())
        err=max(err,float(np.abs(torch.stack(xs,1).detach().numpy()-orig[sl]).max()))
    out[i]=dict(error=err,first_noise_to_last_design=dict(zip(('q50','q90','q99','max'),map(float,np.quantile(grad,[.5,.9,.99,1])))))
print(json.dumps(out,indent=2))

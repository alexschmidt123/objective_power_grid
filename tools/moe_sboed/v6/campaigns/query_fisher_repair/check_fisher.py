"""CPU-only paired derivative check on fixed historical policies and observations."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch
from tools.moe_sboed.v6.information_experts import configuration,new
from tools.moe_sboed.v6.staged_deployment import route_noise

torch.set_num_threads(1)
old=Path.home()/'information_experts_1202'
src=old/'src/src/research/moe_sboed/v6/information_experts.py'
spec=importlib.util.spec_from_file_location('src.research.moe_sboed.v6.archived_experts',src)
archived=importlib.util.module_from_spec(spec)
spec.loader.exec_module(archived)
ref=json.loads((old/'results/RECEIPTS.json').read_text())
bank=Path.home()/'objective_power_grid/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation/development_validation_bank.npz'
with np.load(bank) as f:
    noise=torch.from_numpy(f['noise'][:128].copy())
    truth=torch.from_numpy(f['truth'][:128].copy())
out={}
for i,c in ref['cells'].items():
    i=int(i);h=c['horizon'];cfg,base=configuration()
    model,_=new(cfg,base,h,bool(i%2),'cpu')
    frozen=archived.InformationExperts(archived.LocationQueries(base),h,bool(i%2),cfg).double()
    checkpoint=Path(c['folder'])/'checkpoint.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==c['checkpoint_sha256']
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    for net in (frozen,model):
        net.load_state_dict(weights)
        net.requires_grad_(False)
    # Isolate the feature encoding: same historical learner, same factual histories
    # and identical physical probes. Production uses the corrected full-box map.
    model.model.query_design=lambda command,history: model.model.feasible(command,history)
    local=[[],[]]
    for i0 in range(0,128,16):
        sl=slice(i0,i0+16);state=frozen.initial(16);history=[]
        eps=route_noise(cfg['deployment_seed'],i0,16,h,'cpu')
        for t in range(h):
            with torch.no_grad():
                x,_=frozen.step(state,history,t,eps[:,t],.15)
                obs=frozen.model.mean(truth[sl],x)+frozen.model.sigma*noise[sl,t:t+1]
            history.append(x)
            if t+1 in (1,h//2,h-1):
                for idx,net in enumerate((frozen,model)):
                    y=obs.detach().requires_grad_()
                    next_state=net.observe(state,net.model.token(x,y))
                    design,record=net.step(next_state,history,t+1,eps[:,t+1],.15)
                    features=record['features'];terms=[]
                    for axis in range(2):
                        partial=torch.autograd.grad(design[:,axis].sum(),features,retain_graph=True)[0]
                        g=torch.autograd.grad((features[:,2]*partial[:,2].detach()).sum(),y,retain_graph=True)[0]
                        terms.append(g)
                    local[idx].append(torch.cat(terms,1).norm(dim=1).detach().numpy())
            with torch.no_grad():
                state=frozen.observe(state,frozen.model.token(x,obs))
    out[i]=[{str(q):float(np.quantile(np.concatenate(v),q)) for q in (.5,.9,.99,1)} for v in local]
print(json.dumps(out,indent=2,allow_nan=False))

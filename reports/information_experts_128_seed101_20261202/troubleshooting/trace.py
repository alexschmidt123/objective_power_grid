"""Factual CPU trace of the first 128 archived evaluation cases. No optimizer or rescoring."""
from pathlib import Path
import math, json, hashlib
import numpy as np
import torch
from tools.moe_sboed.v6.information_experts import configuration,new
from tools.moe_sboed.v6.staged_deployment import route_noise
torch.set_num_threads(1)
q=Path.home()/'information_experts_1202'
ref=json.loads((q/'results/RECEIPTS.json').read_text())
bank=Path.home()/'objective_power_grid/experiments/_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation/development_validation_bank.npz'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(bank)==ref['evaluation_hashes'].splitlines()[0].split()[0]
with np.load(bank) as b:
    th=torch.from_numpy(b['truth'][:128].copy())
    noises=torch.from_numpy(b['noise'][:128].copy())
def summary(v):
    return dict(zip(('q50','q90','q99','max'),map(float,np.quantile(v,[.5,.9,.99,1.]))))
def geometry(x):
    d=np.linalg.norm(x[:,:,None,:]-th.numpy().reshape(-1,1,2,2),axis=-1).min(-1)
    step=np.linalg.norm(x[:,1:]-x[:,:-1],axis=-1)
    return dict(mean_source_distance=float(d.mean()),near_source=float((d<.5).mean()),repeated=float((step<.1).mean()),
                step_distance=summary(step),edge=float((np.abs(x)>3.8).any(-1).mean()),radius=float(np.linalg.norm(x,axis=-1).mean()),
                step1_mean=x[:,0].mean(0).tolist(),initial_near=float((d[:,0]<.5).mean()),terminal_near=float((d[:,-1]<.5).mean()))
out={}
for i,c in ref['cells'].items():
    i=int(i); folder=Path(c['folder']);h=c['horizon']
    assert sha(folder/'checkpoint.pt')==c['checkpoint_sha256']
    cfg,base=configuration();net,_=new(cfg,base,h,i%2==1,'cpu')
    net.load_state_dict(torch.load(folder/'checkpoint.pt',map_location='cpu',weights_only=True))
    net.eval().requires_grad_(False)
    saved=np.load(folder/'gates_and_response_rms.npy',mmap_mode='r')[:128]
    trace=[];actions=[];one_step=[];first_to_last=[];branch_norms=[]
    for start in range(0,128,16):
        truth=th[start:start+16];raw=noises[start:start+16,:h].reshape(16,h,1)
        eps=route_noise(cfg['deployment_seed'],start,16,h,'cpu')
        state=net.initial(16);xs=[];rows=[];ys=[]
        z0=raw[:,0].clone().requires_grad_()
        for t in range(h):
            x,r=net.step(state,xs,t,eps[:,t],cfg['deployment_sigma'])
            xs.append(x); fs=r['features']
            rows.append(torch.cat((r['g'],torch.stack([v.square().mean(-1).sqrt() for v in r['responses']],-1)),1).detach())
            if t in (1,h//2,h-1):
                grads=[];by_role=[]
                for k in range(x.shape[-1]):
                    direct=torch.autograd.grad(x[:,k].sum(),ys[-1],retain_graph=True)[0]
                    grads.append(direct)
                    if t:
                        fx=torch.autograd.grad(x[:,k].sum(),fs,retain_graph=True)[0].detach()
                        pieces=[]
                        for j in range(4):
                            val=(fs[:,j]*fx[:,j]).sum()
                            pieces.append(torch.autograd.grad(val,ys[-1],retain_graph=True)[0])
                        by_role.append(torch.cat(pieces,1))
                one_step.append([t,torch.cat(grads,1).norm(dim=-1).detach().numpy().tolist()])
                branch_norms.append([t,torch.stack(by_role,1).norm(dim=1).detach().numpy().tolist()])
            y=net.model.mean(truth,x)+net.model.sigma*(z0 if t==0 else raw[:,t])
            ys.append(y);state=net.observe(state,net.model.token(x,y))
        last=[torch.autograd.grad(xs[-1][:,k].sum(),z0,retain_graph=True)[0] for k in (0,1)]
        first_to_last.extend(torch.cat(last,1).norm(dim=1).detach().tolist())
        actions.append(torch.stack(xs,1).detach().numpy());trace.append(torch.stack(rows,1).numpy())
    trace=np.concatenate(trace); x=np.concatenate(actions)
    err=np.abs(trace-saved)/(1+np.abs(saved))
    old=Path((Path.home()/'channel_information_1201'/f'full-{i}').read_text().strip())
    with np.load(old/'posterior_audit_cases.npz') as f:
        np.testing.assert_array_equal(f['truth'],th.numpy())
        oldx=f['tokens'][:,:,:2]*net.model.benchmark.action_scale
    curves={}
    for n,path in [('current',folder),('previous',old)]:
        g=np.load(path/'canonical_curves.npy')
        assert g.shape==(2000,h)
        curves[n]=dict(points={k:float(g[:,k-1].mean()) for k in (1,2,5,10,15,h)},last_five_gain=float((g[:,-1]-g[:,-6]).mean()))
    out[i]=dict(curves=curves,current=geometry(x),previous=geometry(oldx),trace_max_rel=float(err.max()),
                trace_case_match_1e6=float((err.max(axis=(1,2))<1e-6).mean()),weight_max_abs=float(np.abs(trace[:,:,:4]-saved[:,:,:4]).max()),
                previous_observation_to_action={},first_noise_to_last_design=summary(first_to_last))
    for t in (1,h//2,h-1):
        g=np.concatenate([v for k,v in one_step if k==t]);roles=np.concatenate([v for k,v in branch_norms if k==t])
        out[i]['previous_observation_to_action'][t+1]=dict(total=summary(g),role=[summary(roles[:,j]) for j in range(4)])
print(json.dumps(out,allow_nan=False,indent=2))

from pathlib import Path
import json,sys,time
import numpy as np
import torch
from tools.moe_sboed.v6.soft_mixture_audit import terminal_scores,verify_scorer
from tools.moe_sboed.v6.information_experts import configuration,new
from tools.moe_sboed.v6.staged_deployment import route_noise
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
D=Path(__file__).parent
seed=int(sys.argv[1]); arm=sys.argv[2]; h=30; n=256
torch.set_num_threads(1)
with torch.inference_mode():
 d=D/f'{seed}-{3 if arm=="control" else 2}'
 cfg,base=configuration(d/'config.yaml')
 net,_=new(cfg,base,h,arm=="control",'cpu',CollaborativeSoft)
 net.load_state_dict(torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=True));net.eval()
 rng=torch.Generator().manual_seed(91413253)
 th=net.model.prior((n,),rng)
 noise=torch.randn(n,h,1,dtype=torch.float64,generator=rng)
 eps=route_noise(cfg['deployment_seed'],914100,n,h,'cpu')
 scores=[];xs=[];ys=[]
 bank=np.random.default_rng(94132857).standard_normal((4,1000000))
 for k in range(0,n,32):
  sl=slice(k,k+32);state=net.initial(32);hist=[];obs=[]
  for t in range(h):
   hook=None
   if arm=="noise":
    g=((cfg['deployment_sigma']*eps[sl,t])@net.basis.T).softmax(-1)
    hook=lambda _:g
   x,_=net.step(state,hist,t,eps[sl,t],cfg['deployment_sigma'],intervention=hook,force_uniform=arm=='fixed')
   y=net.model.mean(th[sl],x)+net.model.sigma*noise[sl,t]
   hist.append(x);obs.append(y[:,0]);state=net.observe(state,net.model.token(x,y))
  actions=torch.stack(hist,1).numpy();outcomes=torch.stack(obs,1).numpy()
  if k==0: verify_scorer(net,bank,actions,outcomes,th[sl].numpy())
  scores.extend(terminal_scores(bank,np.zeros(bank.shape[1]),actions,outcomes,th[sl].numpy(),[],[],net.model.sigma))
 np.save(D/f'{seed}-{arm}.npy',scores)
 print(seed,arm,np.mean(scores),flush=True)

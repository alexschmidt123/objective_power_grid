from pathlib import Path
import torch,numpy as np
from tools.moe_sboed.v6.information_experts import new,configuration
from tools.moe_sboed.v6.staged_deployment import route_noise
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
D=Path(__file__).parent; torch.set_num_threads(1)
with torch.inference_mode():
 for seed in (101,102):
  d=D/f'{seed}-2'
  cfg,base=configuration(d/'config.yaml')
  net,_=new(cfg,base,30,False,'cpu',CollaborativeSoft);net.load_state_dict(torch.load(d/'checkpoint.pt',weights_only=True,map_location='cpu'));net.eval()
  gen=torch.Generator().manual_seed(91413253);th=net.model.prior((256,),gen);noise=torch.randn(256,30,1,generator=gen,dtype=torch.float64)
  eps=route_noise(cfg['deployment_seed'],914100,256,30,'cpu')
  st=net.initial(256);hist=[]; weights=[]; means=[]
  for t in range(30):
   x,r=net.step(st,hist,t,eps[:,t],.15);weights.append(r['g']);means.append((net.router(r['inputs'])@net.basis.T).softmax(-1))
   y=net.model.mean(th,x)+.5*noise[:,t];hist.append(x);st=net.observe(st,net.model.token(x,y))
  w=torch.stack(weights,1);m=torch.stack(means,1)
  tv=lambda a,b:(a-b).abs().sum(-1)/2
  print(seed,[round(float(i.median()),4) for i in [tv(w[:,1:],w[:,:-1]),tv(m[:,1:],m[:,:-1]),tv(m[:,1:],m.mean(0)[None,1:]),tv(w,m)]],m[0,0].tolist(),m[0,15].tolist(),m[0,29].tolist())

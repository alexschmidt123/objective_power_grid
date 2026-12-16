from pathlib import Path
import json, math, sys, torch, numpy as np
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.predictive_innovation import PredictiveInnovationPolicy
from src.research.moe_sboed.v6.information_experts import grouped_credit
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.information_experts import configuration,new
D=Path(__file__).parent;seed=int(sys.argv[1]);torch.set_num_threads(1)
d=D/f'{seed}-2'; cfg,base=configuration(d/'config.yaml')
a,_=new(cfg,base,30,False,'cpu',CollaborativeSoft);b,_=new(cfg,base,30,False,'cpu',PredictiveInnovationPolicy)
state=torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=True);a.load_state_dict(state);b.load_state_dict(state)
g=torch.Generator().manual_seed(76412385)
import src.research.moe_sboed.v6.channel_coordination as cc
original=cc.posterior_branch_credit
def both(prefix,pair,**kwargs):
 return torch.stack([original(prefix,pair),original(prefix,pair,remaining_entropy=True)],1)
cc.posterior_branch_credit=both
result=[]
with torch.inference_mode():
 for batch in range(48):
  n=16
  th=a.model.prior((n,),g); neg=a.model.prior((n,8000),g)
  noise=torch.randn(n,30,1,dtype=torch.float64,generator=g);eps=torch.randn(n,30,3,dtype=torch.float64,generator=g)
  stages=torch.randint(30,(n,),generator=g); rows=torch.arange(n)
  path=trajectory(a,th,noise,eps,.15)
  credits=[grouped_credit(net,path,eps,.15,stages.tolist(),'spce',neg) for net in (a,b)]
  result.append(torch.cat((stages[:,None],eps[rows,stages],torch.cat(credits,1)),1).numpy())
np.save(D/f'{seed}-paired-credits.npy',np.concatenate(result))

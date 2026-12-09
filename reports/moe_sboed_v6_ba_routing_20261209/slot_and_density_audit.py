import json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from tools.moe_sboed.v6.native_collaborative import build,rollout,deployment_noise

@torch.inference_mode()
def main():
 torch.set_num_threads(1)
 root=Path.home()/'objective_power_grid/experiments/v6_ba_critic_control_campaign_1209'
 for run,unif in [('full-2',False),('uniform-reference',True)]:
  p=Path((root/run).read_text().strip()); cfg=json.loads((p/'config.json').read_text())
  a,_=build(cfg,30,unif); ac=a.actor_net; ac.sigma=cfg['deployment_sigma']
  ac.load_state_dict(torch.load(p/'actor.pt',map_location='cpu',weights_only=True))
  post=a.post_approx; gm=post.poi_post_nets[29][0]
  gm.load_state_dict(torch.load(p/'posterior.pt',map_location='cpu',weights_only=True)[29])
  rng=torch.Generator().manual_seed(91744749); n=512
  th=torch.randn(n,4,generator=rng,dtype=torch.float64); no=torch.randn(n,30,1,generator=rng,dtype=torch.float64); eps=deployment_noise(91744750,0,n,30,'cpu'); broad=torch.rand(n,30,2,generator=rng,dtype=torch.float64)*8-4
  for name,route in [('policy',None),('broad',broad)]:
   ds,ys=rollout(a,th,no,eps,route)
   xx=post.form_input(29,ds.float(),ys.float()); feat=gm.feature_net(xx)
   mu=(gm.mu_net(feat).sigmoid().reshape(n,8,4)*(gm.mu_bounds[:,1]-gm.mu_bounds[:,0])+gm.mu_bounds[:,0]).double()
   sd=(gm.sigma_net(feat).sigmoid().reshape(n,8,4)*gm.max_sigmas+1e-5).double()
   raw=torch.logsumexp(gm.weight_net(feat).double() + torch.distributions.Normal(mu,sd).log_prob(th[:,None]).sum(-1),-1)
   old=gm(xx,th.float())
   print(run,name,'floor dominates', (raw<math.log(1e-27)).sum().item(),'/',n,'floor excess mean',float((old-raw).mean()),'minimum raw',raw.min().item())
   if name=='policy':
    scales=[]; angles=[]
    for t in range(15,20):
     x=a.form_actor_input(t,ds[:,:t].float(),ys[:,:t].float()); z=ac.encoder(x)
     h=torch.stack([F.linear(e(z),w) for e,w in zip(ac.experts,ac.decision[0].weight.chunk(4,1))],1)
     scales.append(h.norm(dim=-1)); unit=F.normalize(h,dim=-1)
     angles.append((unit@unit.transpose(1,2))[:,torch.triu_indices(4,4,1)[0],torch.triu_indices(4,4,1)[1]])
    r=torch.cat(scales); print('slot norms mean',r.mean(0).tolist(),'ratio median',(r.max(-1).values/r.min(-1).values).median().item(),'pairwise cosine means',torch.cat(angles).mean(0).tolist())
main()

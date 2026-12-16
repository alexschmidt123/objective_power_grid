"""Check the mixed objective and gradient against an independent full-prefix calculation."""
import math
from pathlib import Path
import torch
from train import configuration,new,trajectory,spce_design_scores,update
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from src.research.moe_sboed.v6.information_training import prefix_scores
from tools.moe_sboed.v6.information_experts import update as original_update

cfg,base=configuration(Path(__file__).with_name('shared_prefix_spce_10k.yaml'))
assert cfg['batch_size']*cfg['joint_updates']==40000000 and cfg['contrasts']==10000
for h in (15,30):
    small=dict(cfg,batch_size=8,contrasts=23,credit_group=2,auxiliary_prefix_batch=4)
    net,opts=new(small,base,h,False,'cuda',CollaborativeSoft)
    old,old_opts=new(small,base,h,False,'cuda',CollaborativeSoft)
    net.phase='joint'
    gen=torch.Generator(device='cuda').manual_seed(1234)
    th=net.model.prior((3,),gen)
    noise=torch.randn(3,h,1,dtype=th.dtype,device='cuda',generator=gen)
    eps=torch.randn(3,h,3,dtype=th.dtype,device='cuda',generator=gen)
    neg=net.model.prior((3,23),gen)
    path=trajectory(net,th,noise,eps,.15)
    t=h//2
    end,mid=spce_design_scores(net,path,neg,t)
    ref=prefix_scores(net,path,'spce',neg)
    obj=.9*end+.1*mid
    expected=.9*ref[:,-1]+.1*ref[:,t-1]
    torch.testing.assert_close(obj,expected,rtol=1e-10,atol=1e-10)
    p=net.head[0].weight
    g,=torch.autograd.grad(obj.sum(),p,retain_graph=True)
    gr,=torch.autograd.grad(expected.sum(),p)
    torch.testing.assert_close(g,gr,rtol=1e-8,atol=1e-9)
    row=update(net,small,opts,1,'spce','cuda',8)
    old_cfg={k:v for k,v in small.items() if not k.startswith('design_prefix_')}
    old_row=original_update(old,old_cfg,old_opts,1,'spce','cuda',8)
    assert 1<=row['prefix_stage']<h and math.isclose(row['design_objective'],.9*row['spce_or_ba']+.1*row['prefix_spce'])
    assert math.isclose(row['spce_or_ba'],old_row['spce_or_ba'],abs_tol=1e-10)
    for group in ['router','belief']:
        for a,b in zip(getattr(net,group).parameters(),getattr(old,group).parameters()):
            torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-10)
    assert not torch.equal(net.head[0].weight,old.head[0].weight)
    print(f'T={h} verified score, design gradient, first joint update and unchanged first router/posterior update.',flush=True)

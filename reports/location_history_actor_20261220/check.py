"""CPU functional checks, using synthetic training draws only."""
import torch
from tools.moe_sboed.v6.information_experts import configuration,new,terminal_design_score,update
from tools.moe_sboed.v6.history_actor import CONFIG,RoutedDesign
from src.research.moe_sboed.v6.information_training import trajectory

torch.set_num_threads(1)
cfg,base=configuration(CONFIG)
for h in (15,30):
    c=dict(cfg,batch_size=12,credit_group=6,contrasts=32,auxiliary_prefix_batch=8)
    net,opts=new(c,base,h,False,'cpu',RoutedDesign)
    assert net.initialization_receipt['inherited_checkpoints']==0
    th=torch.randn(12,4,dtype=torch.double)
    noise=torch.randn(12,h,1,dtype=torch.double)
    neg=torch.randn(12,32,4,dtype=torch.double)
    def objective():
        path=trajectory(net,th,noise)
        return terminal_design_score(net,path,"spce",neg).mean()
    before=[p.detach().clone() for p in [net.router.query[-1].weight,
            net.head[0].weight,net.belief.encoder.token[0].weight]+[e[0].weight for e in net.experts]]
    with torch.no_grad():
        path=trajectory(net,th,noise)
        control=trajectory(net,th,noise,force_uniform=True)
        for a,b,row in zip(path['actions'],control['actions'],path['records']):
            assert (row['g']==.25).all()
            torch.testing.assert_close(a,b,rtol=0,atol=1e-12)
    p=net.router.query[-1].weight
    grad=torch.autograd.grad(objective(),p)[0]
    v=grad/grad.norm()
    orig=p.detach().clone()
    with torch.no_grad():
        step=1e-6
        p.copy_(orig+step*v)
        plus=objective()
        p.copy_(orig-step*v)
        minus=objective()
        p.copy_(orig)
    torch.testing.assert_close((plus-minus)/(2*step),grad.norm(),rtol=2e-4,atol=2e-7)
    result=update(net,c,opts,1,'spce','cpu',6)
    for prev,par in zip(before,[p,net.head[0].weight,net.belief.encoder.token[0].weight]+[e[0].weight for e in net.experts]):
        assert not torch.equal(prev,par)
    with torch.no_grad():
        path=trajectory(net,th,noise)
        control=trajectory(net,th,noise,force_uniform=True)
        w=torch.stack([r['g'] for r in path['records']],1)
        assert torch.allclose(w.sum(-1),torch.ones_like(w[...,0]))
        assert w.std(0).mean()>0
        assert not torch.equal(path['actions'][-1],control['actions'][-1])
        noise2=noise.clone()
        noise2[:,h//2:]+=1
        test=trajectory(net,th,noise2)
        for t in range(h//2+1):
            torch.testing.assert_close(path['actions'][t],test['actions'][t])
    print('PASS',h,result['raw_gradient_norm'],float(w.std(0).mean()),flush=True)

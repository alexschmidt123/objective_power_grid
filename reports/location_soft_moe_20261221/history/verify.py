"""Check terminal values and full path gradients on disposable draws."""
import sys
import time

import torch

from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.soft_moe import CONFIG, UNIFORM, LocationSoftMoE
from tools.moe_sboed.v6.information_experts import (
    configuration, new, spce_design_scores, terminal_design_score, update, development)

device = sys.argv[1]
width = int(sys.argv[2])*1000
assert width in (8000,16000)
assert device in ('cpu', 'cuda')
if device == 'cuda':
    print('GPU', torch.cuda.get_device_name(), 'torch', torch.__version__, flush=True)
for h in [15,30]:
    cfg,base = configuration(CONFIG)
    assert dict(cfg, mixing='uniform') == configuration(UNIFORM)[0]
    assert (cfg['joint_updates'],cfg['contrasts'],cfg['validation_spce_contrasts']) == (20000,width,1000000)
    assert cfg['stop_at_time_limit'] is False
    n,opts = new(cfg,base,h,False,device,LocationSoftMoE)
    unet,_ = new(configuration(UNIFORM)[0],base,h,True,device,LocationSoftMoE)
    assert not list(unet.router.parameters())
    torch.manual_seed(78291+h)
    truth = torch.randn(4,4,device=device,dtype=torch.float64)
    noise = torch.randn(4,h,1,device=device,dtype=torch.float64)
    path = trajectory(n,truth,noise)
    frozen = trajectory(unet,truth,noise)
    torch.testing.assert_close(torch.stack(path['actions']),torch.stack(frozen['actions']))
    for k in (257,width):
        neg = torch.randn(4,k,4,device=device,dtype=torch.float64)
        actual = terminal_design_score(n,path,'spce',neg)
        reference = spce_design_scores(n,path,neg)[0]
        if device == 'cpu':
            # Independently sum each draw's unnormalized log likelihood
            # and include the true draw once in the denominator.
            import math
            draws = torch.cat((truth[:, None], neg), 1)
            ll = 0.
            for x,y in zip(path['actions'],path['observations']):
                mu = n.model.mean(draws,x[:,None])
                ll = ll - .5*((y[:,None]-mu)/n.model.sigma).square().squeeze(-1)
            reference = ll[:,0] - ll.logsumexp(1) + math.log(k+1)
        torch.testing.assert_close(actual,reference,atol=1e-9,rtol=1e-11)
        pars = tuple(n.parameters())
        a = torch.autograd.grad(actual.sum(),pars,retain_graph=True)
        b = torch.autograd.grad(reference.sum(),pars,retain_graph=True)
        for v,w in zip(a,b):
            torch.testing.assert_close(v,w,atol=1e-7,rtol=1e-8)
        print('PASS score and all gradients',h,k,'max_abs_diff',
              float((actual-reference).abs().max()),max(float((v-w).abs().max()) for v,w in zip(a,b)),flush=True)
    if device=='cuda':
        # Use a separate seed. Exercise the full per-case validation width.
        dev = development(n,dict(cfg,validation_seed=198175,validation_cases=4,
                                 contrasts=cfg['validation_spce_contrasts']),'spce')
        assert dev['contrasts']==1000000 and abs(dev['terminal_spce'])<100
        print('PASS independent validation shape',h,dev['contrasts'],flush=True)
    # Disposable gradient checks only. Never load, write or select a checkpoint.
    for mode in ('dispatch', 'combine', 'full'):
        n.router.mixing = mode
        scores = terminal_design_score(n,trajectory(n,truth,noise),'spce',neg)
        grad = torch.autograd.grad(-scores.mean(), n.router.phi)[0]
        assert torch.isfinite(grad).all() and grad.norm() > 0
        print('PASS terminal routing gradient',h,mode,grad.norm().item())
    for net, settings in [(n,cfg),(unet,configuration(UNIFORM)[0])]:
        # One tiny disposable update exercises the real optimizer and logger.
        network, optim = new(settings,base,h,net.uniform,device,LocationSoftMoE)
        smoke = dict(settings,seed=189120,batch_size=8,credit_group=4,contrasts=257)
        record = update(network,smoke,optim,1,'spce',device,4)
        assert record['raw_gradient_norm']['design'] > 0
        actions = trajectory(network,truth,noise)
        w = torch.stack([r['g'] for r in actions['records']],1)
        assert torch.isfinite(w).all()
        if net.uniform:
            assert (w == .25).all()
        else:
            assert w.std(0).mean() > 0
        print('PASS disposable optimizer',settings['mixing'],h,w.std(0).mean().item())
print('PASS',device,width,'paired checks complete',flush=True)

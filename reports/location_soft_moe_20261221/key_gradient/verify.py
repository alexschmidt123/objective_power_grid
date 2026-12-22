"""Check matched initialization, full likelihood gradients and routing dependence."""
import sys
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from src.research.moe_sboed.v6.key_gradient import location_policy
from src.research.moe_sboed.v6.history_soft_moe import LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from tools.moe_sboed.v6.key_gradient import CONFIGS
from src.research.v6_retirement import check_training
from tools.moe_sboed.v6.information_experts import (
    configuration, new, spce_design_scores, terminal_design_score, update, development)


device = sys.argv[1]
assert device in ('cpu', 'cuda')
h, width = 30,16000
old = CONFIGS[2]
base_cfg, base = configuration(old)
unet,_ = new(base_cfg,base,h,True,device,LocationSoftMoE)
assert not list(unet.router.parameters())
torch.manual_seed(391907)
truth = torch.randn(4,4,device=device,dtype=torch.float64)
noise = torch.randn(4,h,1,device=device,dtype=torch.float64)
with torch.no_grad():
    frozen = trajectory(unet,truth,noise)

for config in CONFIGS:
    check_training(config,configuration(config)[0],['--key-gradient'])
assert base_cfg['seed']==int(sys.argv[2])
for config in CONFIGS[:2]:
    cfg,base = configuration(config)
    mode = cfg['mixing']
    assert cfg['seed']==base_cfg['seed'] and cfg['expert_seeds']==base_cfg['expert_seeds']
    print(device,mode,flush=True)
    assert (cfg['joint_updates'],cfg['contrasts'],cfg['validation_spce_contrasts']) == (20000,width,1000000)
    n,opts = new(cfg,base,h,False,device,location_policy)
    assert set(opts)=={'design','router'}
    params = [p for opt in opts.values() for p in opt.param_groups[0]['params']]
    assert len(params)==len(set(params))==len(list(n.parameters()))
    for name,par in unet.named_parameters():
        torch.testing.assert_close(par,n.get_parameter(name),rtol=0,atol=0)
    path = trajectory(n,truth,noise)
    torch.testing.assert_close(torch.stack(path['actions']),torch.stack(frozen['actions']),
                               atol=1e-9,rtol=1e-10)
    assert all((r['g']==.25).all() for r in path['records'])
    torch.manual_seed(911752)
    for k in (257,width):
        neg = torch.randn(4,k,4,device=device,dtype=torch.float64)
        actual = terminal_design_score(n,path,'spce',neg)
        reference = spce_design_scores(n,path,neg)[0]
        if device == 'cpu':
            # Independently sum each draw's unnormalized log likelihood
            # and include the true draw once in the denominator.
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

    # Disposable optimizer check. Both independent policies get identical draws.
    smoke = dict(cfg, seed=191279, batch_size=12, credit_group=4, contrasts=257)
    row = update(n,smoke,opts,1,'spce',device,4)
    assert row['raw_gradient_norm']['router']>0
    assert row['raw_gradient_norm']['design']>0
    assert row['dispatch_tv'] == 0.
    with torch.no_grad():
        torch.manual_seed(103057)
        x = torch.randn(16,12,3,dtype=torch.float64,device=device)
        # Change only observations. Leave design coordinates and step fixed.
        x[..., :2] = x[:1,...,:2].clone()
        raw, rec = n(x)
        w = rec['g']
        assert torch.isfinite(w).all()
        torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]))
        torch.testing.assert_close(n(x[:1])[0],raw[:1],atol=1e-9,rtol=1e-10)
        state = n.history_states(x)[:, -1]
        y = torch.stack(rec['responses'],1)
        logits = n.router.stage_logits[12].expand(len(x),-1)
        if mode == 'adaptive':
            q = F.layer_norm(state,(128,)) @ n.router.query
            logits = logits + torch.einsum('bi,bji->bj',q,y)/math.sqrt(128)
            assert w.std(0).mean()>1e-10
            assert n.router.query.norm()>0
        else:
            assert (w == w[:1]).all()
            assert not hasattr(n.router,'query')
        torch.testing.assert_close(w,logits.softmax(-1))
        torch.testing.assert_close(raw,n.head((w[:,:,None]*y).sum(1)))
        torch.testing.assert_close(n(x,force_uniform=True)[0],n.head(y.mean(1)))
        n.control='shuffled'
        torch.testing.assert_close(n(x)[1]['g'],w.roll(1,0))
        n.fixed_weights=w.mean(0).expand(h,4)
        n.control='step_mean'
        torch.testing.assert_close(n(x)[1]['g'],w.mean(0).expand_as(w))
        for j in range(4):
            n.control='e'+str(j+1)
            torch.testing.assert_close(n(x)[0],n.head(y[:,j]))
        print('PASS identical initialization, control interventions, within-step SD',
              float(w.std(0).mean()), 'router parameters', sum(p.numel() for p in n.router.parameters()),
              flush=True)

    if config == CONFIGS[0]:
        corrected = n
    else:
        # Evaluate the same nonzero weights with and without the key gradient.
        n.load_state_dict(corrected.state_dict())
        n.control=corrected.control='primary'
        raw,rec = corrected(x)
        ref,info = n(x)
        torch.testing.assert_close(raw,ref,rtol=0,atol=0)
        torch.testing.assert_close(rec['g'],info['g'],rtol=0,atol=0)
        for policy in (corrected,n):
            state = torch.randn(5,128,dtype=torch.double,device=device,requires_grad=True)
            resp = torch.randn(5,4,128,dtype=torch.double,device=device,requires_grad=True)
            weight = policy.router(state,resp,8)
            key,query,state_g,stage = torch.autograd.grad(weight[:,1].sum(),
                (resp,policy.router.query,state,policy.router.stage_logits),allow_unused=True,retain_graph=True)
            assert query.norm()>0 and state_g.norm()>0 and stage.norm()>0
            if policy is corrected:
                assert key is None
                direct, = torch.autograd.grad((weight[...,None]*resp).sum(),(resp,))
                torch.testing.assert_close(direct,weight[...,None].expand_as(resp))
            else:
                assert key.norm()>0
        # A second complete update exercises nonzero query and live value gradients.
        row=update(corrected,smoke,opts_corrected,2,'spce',device,4)
        assert all(math.isfinite(z) and z>0 for z in row['raw_gradient_norm'].values())
        print('PASS detached keys only, live values and query, equal nonzero forward, second update')
    if config==CONFIGS[0]:
        opts_corrected=opts

print('PASS expert gates', device,base_cfg['seed'],flush=True)

"""Disposable micro-probes of loss gradients and decay. Never save a trained policy."""
import copy
import time

import numpy as np
import torch
from torch import nn

from src.research.moe_sboed.v6.observed_history import ObservedHistoryMoE
from src.research.moe_sboed.v6.regional_losses import auxiliary_losses, auxiliary_weight, conditional_terms, information_samples, terminal_spce_loss
from tools.moe_sboed.v6.observed_regions import state_from_prefix, rng


def micro_policy(k,horizon,seed):
    torch.manual_seed(seed)
    p=ObservedHistoryMoE("moe-sboed",horizon)
    p.experts=nn.ModuleList(list(p.experts)[:k])
    p.router[-1]=nn.Linear(p.router[-1].in_features,k).double()
    nn.init.zeros_(p.router[-1].weight)
    nn.init.zeros_(p.router[-1].bias)
    return p


def packed(cache,ids,fold):
    outer,inner,noise=zip(*(cache[i][2][fold] for i in ids))
    return tuple(torch.stack(x) for x in (outer,inner,noise))


def readouts(model,bench,cache,ids):
    by_stage={}
    for row,i in enumerate(ids):
        by_stage.setdefault(len(cache[i][0]),[]).append(row)
    positions,values,logits=[],[],[]
    for stage,rows in by_stage.items():
        x=torch.stack([cache[ids[r]][0] for r in rows])
        y=torch.stack([cache[ids[r]][1] for r in rows])
        state=state_from_prefix(model,bench,x,y)
        context,features,_=model.mixture(state,stage)
        values.append(bench.feasible(model.head(context[:,None]+features),x.unbind(1),model.horizon))
        logits.append(model.router(context))
        positions.extend(rows)
    restore=np.argsort(positions)
    return torch.cat(values)[restore],torch.cat(logits)[restore]


def run_probe(bench,base,cfg,data,cache,labels):
    p=cfg["probe"]
    k=p["experts"]
    fit=[i for i,r in labels.items() if r["fit"] and r["stable"]]
    test=[i for i,r in labels.items() if not r["fit"] and r["stable"]]
    result=dict(fit_ids=fit,test_ids=test,trajectories_per_arm=p["batch"]*p["updates"],schedule={},timing={})
    if not cache:
        return result
    # Incremental CPU work for reconstructing histories, forced feasible expert
    # readouts, conditional information, membership CE, and backward. No optimizer.
    ids=(sorted(cache)*16)[:16]
    timing_data=packed(cache,ids,0)
    for count in (1,2,4):
        model=micro_policy(count,base["horizon"],101)
        target=torch.full((len(ids),count),1/count,dtype=torch.double)
        times=[]
        for _ in range(6):
            start=time.perf_counter()
            model.zero_grad(set_to_none=True)
            actions,logits=readouts(model,bench,cache,ids)
            local,router=auxiliary_losses(bench,actions,logits,target,*timing_data)
            (local+router).backward()
            times.append(time.perf_counter()-start)
        result["timing"][str(count)]=dict(batch=len(ids),outer=cfg["outer"],inner=cfg["inner"],
            median_seconds=float(np.median(times[1:])),range_seconds=[min(times[1:]),max(times[1:])])
    if not fit:
        result["persistence_status"]="No stable fit memberships"
        return result
    weights=lambda ids:torch.tensor([labels[i]["target"] for i in ids],dtype=torch.double)
    result["fit_region_mass"]=weights(fit).sum(0).tolist()
    result["test_region_mass"]=weights(test).sum(0).tolist() if test else [0]*k

    @torch.no_grad()
    def measure(model, ids, fold):
        if not ids:
            return None
        w=weights(ids)
        a,l=readouts(model,bench,cache,ids)
        utility=information_samples(*conditional_terms(bench,a,*packed(cache,ids,fold))).mean(-1)
        # Positive advantage means the assigned expert's action has higher
        # conditional information than the equally weighted expert action values.
        adv=(utility*w).sum(1)-utility.mean(1)
        return dict(cases=len(ids),assigned_minus_equal=float(adv.mean()),case_gaps=adv.tolist(),
            router_ce=float(-(w*l.log_softmax(1)).sum(1).mean()),
            router_top_match=float((w.gather(1,l.argmax(1)[:,None])>0).double().mean()))
    start_model=micro_policy(k,base["horizon"],p["seed"])
    for mode in ("fade","constant","off"):
        model=copy.deepcopy(start_model)
        optimizer=torch.optim.Adam(model.parameters(),lr=p["lr"])
        draw=rng(p["seed"]+542)
        gen=np.random.default_rng(p["seed"]+543)
        trace={}
        for step in range(p["updates"]+1):
            if step in (0,p["updates"]//3,2*p["updates"]//3,p["updates"]):
                trace[str(step)]=dict(fit=measure(model,fit,0),holdout=measure(model,test,1))
            if step==p["updates"]:
                break
            b=p["batch"]
            def sample(*shape):
                return torch.randn(*shape,generator=draw,dtype=torch.double)
            loss=terminal_spce_loss(bench,model,sample(b,4),sample(b,p["contrasts"],4),sample(b,base["horizon"]))
            chosen=gen.choice(fit,b,replace=True).tolist()
            lam=auxiliary_weight(mode,step,p["updates"])
            if lam:
                a,l=readouts(model,bench,cache,chosen)
                local,router=auxiliary_losses(bench,a,l,weights(chosen),*packed(cache,chosen,0))
                loss=loss+lam*(local+router)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        result["schedule"][mode]=trace
    return result

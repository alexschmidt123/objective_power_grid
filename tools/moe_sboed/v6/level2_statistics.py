"""Descriptive case-level estimates. Numerical folds and case splits have distinct roles."""
from itertools import combinations

import numpy as np


def interval(x, seed=42):
    x=np.asarray(x,dtype=float)
    if not len(x):
        return None
    means=np.random.default_rng(seed).choice(x,(2000,len(x))).mean(1)
    return dict(mean=float(x.mean()), n=len(x), ci95=np.quantile(means,[.025,.975]).tolist())


def distances(x,y):
    return np.ptp(x[:,None,:]-y[None,:,:],axis=-1)


def medoids(profile,fit,k):
    d=distances(profile[fit],profile[fit])
    group=min(combinations(range(len(fit)),k), key=lambda ids:d[:,ids].min(1).sum())
    return fit[list(group)]


def assignment(profile,centers,radius):
    d=distances(profile,profile[centers])
    mask=(d<=radius)
    return d.argmin(1),mask/np.maximum(mask.sum(1,keepdims=True),1)


def analyze(data,cfg):
    valid=[r for r in data if all(v is not None for v in r["folds"])]
    if not valid:
        return {"usable":0,"error":"No prefix passed the ESS guard"},{}
    raw=np.array([[f["draws"] for f in r["folds"]] for r in valid])
    q=raw.mean(-1)
    a,b=q[:,0],q[:,1]
    stages=np.array([r["stage"] for r in valid])
    index=np.array([r["index"] for r in valid])
    fit=np.flatnonzero(index<4)
    test=np.flatnonzero(index>=4)
    result=dict(usable=len(valid),requested=len(data),stage={},regions={},audit=[])
    radius=cfg["region_radius_nats"]
    for t in cfg["prefix_lengths"]:
        which=np.flatnonzero(stages==t)
        if len(which)<2:
            continue
        idx0,idx1=a[which].argmax(1),b[which].argmax(1)
        # Stage-only control leaves out the recipient history in both folds.
        gains=[]
        for i,j0,j1 in zip(which,idx0,idx1):
            other=which[which!=i]
            gains.append(.5*(b[i,j0]-b[i,a[other].mean(0).argmax()]+a[i,j1]-a[i,b[other].mean(0).argmax()]))
        center_a=a[which]-a[which].mean(1,keepdims=True)
        center_b=b[which]-b[which].mean(1,keepdims=True)
        center_a-=center_a.mean(0)
        center_b-=center_b.mean(0)
        stat=(center_a*center_b).mean()
        rng=np.random.default_rng(cfg["seed"]+t)
        exceed=sum((center_a*center_b[rng.permutation(len(which))]).mean()>=stat for _ in range(1999))
        half=np.array([[f["half"] for f in valid[i]["folds"]] for i in which])
        allrows=[r for r in data if r["stage"]==t]
        initial=[tr[0]["ess"] for r in allrows for tr in r["trials"]]
        ess=[tr[-1]["ess"] for i in which for tr in valid[i]["trials"]]
        kinds=[("defensive" if tr[-1]["defensive"] else str(tr[-1]["count"])) for i in which for tr in valid[i]["trials"]]
        result["stage"][str(t)]=dict(usable=len(which),initial_ess_median=float(np.median(initial)),
            final_ess_min=float(np.min(ess)), final_ess_median=float(np.median(ess)),
            posterior_pairs={k:kinds.count(k) for k in sorted(set(kinds))}, top_agree=int((idx0==idx1).sum()),
            outer_mcse_median=float(np.median(raw[which].std(-1,ddof=1)/np.sqrt(cfg["outer"]))),
            independent_fold_mae=float(np.abs(a[which]-b[which]).mean()),
            median_fold_span=float(np.median(np.ptp(a[which]-b[which],axis=1))),
            inner_halving_mae=float(np.abs(half-q[which]).mean()),
            history_minus_stage=interval(gains),within_stage_profile_permutation_p=float((1+exceed)/2000))
    for i,r in enumerate(valid):
        if "audit" not in r["folds"][0]:
            continue
        folds=[f["audit"] for f in r["folds"]]
        Q=np.array([f["q"] for f in folds]).mean(-1)
        losses=[]
        for f in range(2):
            # Attainable panel competitor selected on the opposite fold.
            losses.append(Q[1-f,Q[f].argmax()]-Q[1-f,q[i,f].argmax()])
        half=np.array([f["half"] for f in folds])
        result["audit"].append(dict(case=r["case"],stage=r["stage"],Q_minus_I_choice_nats=float(np.mean(losses)),
            winner_same_per_fold=(Q.argmax(1)==q[i].argmax(1)).tolist(),
            Q_halving_mae=float(np.abs(Q-half).mean()),Q_fold_mae=float(np.abs(Q[0]-Q[1]).mean()),
            min_terminal_ess_p10=min(f["terminal_ess_p10"] for f in folds)))
    labels={}
    for k in cfg["candidate_k"]:
        if len(fit)<k or not len(test):
            continue
        centers=medoids(a,fit,k)
        near,ma=assignment(a,centers,radius)
        near_b,mb=assignment(b,centers,radius)
        refit,_=assignment(b,medoids(b,fit,k),radius)
        presc=a[centers].argmax(1)[near]
        case_pref=a.argmax(1)
        regret=b[test,case_pref[test]]-b[test,presc[test]]
        stage_gap=[]
        within,between=[],[]
        strict_d=[[],[]]
        for i in test:
            other=fit[stages[fit]==stages[i]]
            if len(other):
                stage_gap.append(b[i,presc[i]]-b[i,a[other].mean(0).argmax()])
        for i,j in combinations(test,2):
            if stages[i]!=stages[j]:
                continue
            distance=float(np.ptp(b[i]-b[j]))
            (within if near[i]==near[j] else between).append(distance)
            if ma[i].sum() and ma[j].sum():
                strict_d[int(not (ma[i]*ma[j]).any())].append(distance)
        replicate_match=(ma==mb).all(1)&(ma.sum(1)>0)
        pair_match=[(near[i]==near[j])==(refit[i]==refit[j]) for i,j in combinations(test,2)]
        result["regions"][str(k)]=dict(centers=[valid[i]["case"] for i in centers],
            train_covered=int((ma[fit].sum(1)>0).sum()),test=len(test),point_covered=int((ma[test].sum(1)>0).sum()),
            stable_covered=int(replicate_match[test].sum()),same_nearest=int((near[test]==near_b[test]).sum()),
            stable_covered_cases=[valid[i]["case"] for i in test if replicate_match[i]],
            train_region_weights=ma[fit].sum(0).tolist(),
            refit_comembership_agreement=float(np.mean(pair_match)) if pair_match else None,
            within_same_stage=dict(n=len(within),mean=float(np.mean(within)) if within else None),
            between_same_stage=dict(n=len(between),mean=float(np.mean(between)) if between else None),
            covered_pairs_within_between=[dict(n=len(g),mean=float(np.mean(g)) if g else None) for g in strict_d],
            independent_transfer_gap=interval(regret),regional_minus_stage=interval(stage_gap))
        if k==cfg["probe"]["experts"]:
            labels={r["case"]:dict(target=ma[i].tolist(),stable=bool(replicate_match[i]),
                                   fit=bool(index[i]<4)) for i,r in enumerate(valid)}
    return result,labels

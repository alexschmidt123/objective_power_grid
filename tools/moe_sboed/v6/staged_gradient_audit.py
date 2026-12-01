"""Matched-value derivative interventions on the previous T30 uniform checkpoint."""
import argparse,json
from pathlib import Path
import torch,yaml
from tools.moe_sboed.v6.independent_information import make
from src.research.moe_sboed.v6.information_training import trajectory,prefix_scores
from src.research.moe_sboed.v6 import information_router as old

def main():
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint',type=Path);ap.add_argument('out',type=Path)
    a=ap.parse_args()
    cfg=yaml.safe_load((a.checkpoint/'config.yaml').read_text())
    assert (cfg['horizon'],cfg['estimator'])==(30,'spce')
    m=make(cfg,yaml.safe_load(Path(cfg['training_lock']).read_text()),True,'cpu')
    m.load_state_dict(torch.load(a.checkpoint/'terminal.pt',weights_only=True,map_location='cpu'))
    m.belief.requires_grad_(False)
    original=m.observe
    original_variance=old.predictive_variance
    def check(seed,cut='none'):
        gen=torch.Generator().manual_seed(seed)
        truth=m.model.prior((32,),gen);noise=torch.randn(32,30,1,generator=gen,dtype=torch.float64)
        neg=m.model.prior((32,256),gen)
        hooks=[]
        for j,expert in enumerate(m.experts):
            if cut in (f'e{j+1}','all_responses') or (j==0 and cut=='skew') or (j==2 and cut=='fisher_square'):
                def trim(module,args):
                    z,x=args
                    if cut in ('skew','fisher_square'):
                        x=torch.cat((x[:,:-1],x[:,-1:].detach()),-1)
                    else:x=x.detach()
                    return z,x
                hooks.append(expert.register_forward_pre_hook(trim))
        if cut=='recurrent':
            def observe(state,token):
                return tuple(x.detach() for x in original(state,token))
            m.observe=observe
        if cut in ('updated_mass','future_signal'):
            def split_variance(values,weights):
                if values.ndim==5:
                    if cut=='updated_mass':weights=weights.detach()
                    else:values=values.detach()
                return original_variance(values,weights)
            old.predictive_variance=split_variance
        try:
            m.zero_grad(set_to_none=True);p=trajectory(m,truth,noise)
            scores=prefix_scores(m,p,'spce',neg)[:,-1]
            for x in p['actions']:x.retain_grad()
            scores.mean().backward()
            modules={n:sum(float(v.grad.square().sum()) for v in group.parameters() if v.grad is not None)**.5 for n,group in m.named_children()}
            return dict(seed=seed,cut=cut,score=float(scores.mean()),norm=sum(x*x for x in modules.values())**.5,modules=modules,
                        stage_action_norm=[float(x.grad.norm()) for x in p['actions']])
        finally:
            m.observe=original
            old.predictive_variance=original_variance
            for h in hooks:h.remove()
    screens=[check(755000+i) for i in range(12)]
    selected=sorted(screens,key=lambda r:r['norm'],reverse=True)[:3]
    runs=[check(r['seed'],c) for r in selected for c in ('e1','e2','e3','e4','skew','fisher_square','all_responses','recurrent','updated_mass','future_signal')]
    for r in runs:assert abs(r['score']-next(s['score'] for s in selected if s['seed']==r['seed']))<1e-12
    a.out.write_text(json.dumps(dict(screens=screens,interventions=runs),indent=2,allow_nan=False))
if __name__=='__main__':main()

"""Collate receipts after the final allocations, including partial and rejected pairs."""
import argparse,json,subprocess
from pathlib import Path
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument('receipts',type=Path)
    a=p.parse_args();d=a.receipts
    decision=json.loads((d/'budget_decision.json').read_text())
    rows={};curves={}
    for i in range(8):
        row=dict(decision=decision['cells'][str(i)],released=i in decision['released'])
        rows[i]=row
        run=d/f'full-{i}'
        if run.exists():
            folder=Path(run.read_text().strip())
            row['path']=str(folder)
            for name in ('status','manifest','evaluation'):
                if (folder/(name+'.json')).is_file():row[name]=json.loads((folder/(name+'.json')).read_text())
            row['development_validation']={v.stem:json.loads(v.read_text()) for v in sorted(folder.glob('validation-*.json'))}
            if (folder/'canonical_curves.npy').exists():curves[i]=np.load(folder/'canonical_curves.npy')[:,-1]
        job=d/f'job-full-{i}'
        if job.exists():
            ident=job.read_text().strip().split(';')[0]
            row['slurm']=subprocess.check_output(['sacct','-X','-P','-n','-j',ident,'-o','JobID,State,ElapsedRaw,ExitCode'],text=True).strip()
    cross={}
    import torch,yaml
    from tools.moe_sboed.v6.staged_training import new
    for i in curves:
        directory=Path(rows[i]['path']);cfg=yaml.safe_load((directory/'config.yaml').read_text())
        base=yaml.safe_load(Path(cfg['training_lock']).read_text())
        net,_=new(cfg,base,(15,30)[i//4],bool(i%2),'cpu')
        net.load_state_dict(torch.load(directory/'terminal.pt',map_location='cpu',weights_only=True))
        with torch.inference_mode():
            for j in curves:
                if i//4!=j//4:continue
                with np.load(Path(rows[j]['path'])/'posterior_audit_cases.npz') as x:
                    hs,_=net.belief.encoder(torch.from_numpy(x['tokens']))
                    th=torch.from_numpy(x['truth'])
                lw,mu,sd=net.belief.parameters_at(hs);w=lw.exp()[...,None]
                truth_density=net.belief.log_density(hs,th[:,None])
                mean=(w*mu).sum(-2,keepdim=True)
                trace=(w*(sd.square()+(mu-mean).square())).sum((-1,-2))
                pit=(w*torch.special.ndtr((th[:,None,None]-mu)/sd)).sum(-2)
                cross[f'posterior{i}_histories{j}']=dict(log_density=truth_density.mean(0).tolist(),
                    gain=(truth_density-net.model.log_prior(th)[:,None]).mean(0).tolist(),
                    nll=-float(truth_density.mean()),coverage90=((pit>.05)&(pit<.95)).double().mean((0,2)).tolist(),
                    trace=trace.mean(0).tolist(),cases=len(th))
    paired={}
    for i in (0,2,4,6):
        if i in curves and i+1 in curves:
            x=curves[i]-curves[i+1];sem=x.std(ddof=1)/np.sqrt(len(x))
            paired[i]=dict(mean=float(x.mean()),ci95=(x.mean()+np.array([-1,1])*1.961152*sem).tolist())
    (d/'study_results.json').write_text(json.dumps(dict(cells=rows,paired_learned_minus_uniform=paired,cross_policy_density=cross),indent=2,allow_nan=False))
    lines=['# Staged information V6','',
           '| Horizon | Estimator | Routing | Status | EIG | MCSE | Design updates |',
           '|---:|---|---|---|---:|---:|---:|']
    for i,r in rows.items():
        status=r.get('status',{});ev=r.get('evaluation',{});counts=status.get('counts',{})
        fallback='allocation or runtime incomplete' if r['released'] else 'pair withheld by cost or profile check'
        lines.append('| '+' | '.join(map(str,[(15,30)[i//4],('sPCE','BA')[(i//2)%2],('learned','uniform')[i%2],
                             status.get('status',fallback),ev.get('eig','—'),ev.get('mcse','—'),counts.get('design_updates','—')]))+' |')
    (d/'STUDY_RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()

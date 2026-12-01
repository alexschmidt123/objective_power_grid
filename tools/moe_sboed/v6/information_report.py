"""Assemble canonical results and plots strictly from recorded job outputs."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t


def caption(h,mode,uniform):
    return f'T{h} {mode} '+('Uniform' if uniform else 'Learned')


def read(p):
    return json.loads(p.read_text())


def diff(a,b):
    delta=a-b
    mean=delta.mean()
    half=student_t.ppf(.975,len(delta)-1)*delta.std(ddof=1)/math.sqrt(len(delta))
    return f'{mean:+.5f} [{mean-half:+.5f}, {mean+half:+.5f}]'


def figures(out,p,cell,title):
    log=[json.loads(line) for line in (p/'learning.jsonl').read_text().splitlines()]
    curves=np.load(p/'canonical_curves.npy')
    x=[v['update'] for v in log]
    name=f'cell-{cell}.pdf'
    with np.load(p/'specialization.npz') as z:
        fig,axes=plt.subplots(3,3,figsize=(12,9),layout='constrained')
        axes=axes.flat
        plots=[('Training return',x,[v['score'] for v in log]),('Prefix posterior NLL',x,[v['prefix_nll'] for v in log]),
               ('Router loss',x,[v['router_loss'] for v in log]),('Expert gradient norm',x,[v['expert_gradient'] for v in log]),
               ('Mean gate',None,z['gates'].mean(0)),('Gate SD within stage',None,z['gates'].std(0)),
               ('Mean full-trajectory credit',None,z['on_policy_credit'].mean(0)),
               ('Fusion preactivation slot norm',None,z['fusion_slot_norm'].mean(0)),
               ('Canonical cumulative EIG (nats)',None,curves.mean(0))]
        for ax,(label,xx,y) in zip(axes,plots):
            ax.plot(x if xx is not None else np.arange(1,len(y)+1),y)
            ax.set_title(label);ax.set_xlabel('Update' if xx is not None else 'Experimental step')
        fig.suptitle(title)
        fig.savefig(out/name);plt.close(fig)
        fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
        for ax,k in zip(axes,('commands','responses')):
            data=z[k]
            ax.plot(data.mean(0))
            ax.set_title(k+' by coordinate');ax.set_xlabel('Experimental step (zero-based)')
        fig.savefig(out/f'queries-{cell}.pdf');plt.close(fig)
        q={k:np.quantile(z[k],[.1,.5,.9],axis=(0,1)).tolist() for k in
           ('commands','responses','gates','on_policy_credit','fusion_slot_norm')}
        q['same_stage_credit_sd']=z['on_policy_credit'].std(0).mean(0).tolist()
        (out/f'distributions-{cell}.json').write_text(json.dumps(q,indent=2)+'\n')
    return curves


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    folder=ap.parse_args().folder
    out=folder/'report';out.mkdir(exist_ok=True)
    costs=read(folder/'cost_decision.json') if (folder/'cost_decision.json').exists() else {}
    rows=['# Independent information-aware MoE-sBOED','',
          '| Method | Estimator | T | Seed | EIG (nats) | MCSE | Training (h) | Status |',
          '|---|---|---:|---:|---:|---:|---:|---|']
    detail=[];paired=[];vectors={};records={}
    for i in range(8):
        h=15 if i<4 else 30
        mode='sPCE' if i%4<2 else 'BA'
        label=caption(h,mode,i%2)
        name='MoE-sBOED'+('-Uniform' if i%2 else '')
        header=f'| {name} | {mode} | {h} | 101 | '
        receipt=folder/f'full-{i}'
        if not receipt.exists() or not (Path(receipt.read_text().strip())/'results.json').exists():
            status=costs.get(str(i),{}).get('production','awaiting feasibility')
            if status=='eligible': status='terminal receipt unavailable; see Slurm'
            rows.append(header+'— | — | — | '+status+' |')
            continue
        p=Path(receipt.read_text().strip())
        r=read(p/'results.json');manifest=read(p/'manifest.json')
        curves=figures(out,p,i,label)
        assert (r['eval_cases'],r['eval_contrasts'])==(2000,1000000)
        assert abs(r['eig']-curves[:,-1].mean())<1e-10
        vectors[i]=curves[:,-1];records[i]=dict(result=r,manifest=manifest,path=str(p))
        rows.append(header+f"{r['eig']:.5f} | {r['case_mcse']:.5f} | {r['training_seconds']/3600:.3f} | {r['status']} ({r['updates']} updates) |")
        detail.extend(['',f'### {label}','',f"Job {manifest['job']}, revision {manifest['revision']}. Raw output at `{p}`.",
            f"Fresh episodes {r['episodes']:,}; posterior updates {r['posterior_updates']:,}; routing updates {r['router_updates']:,}.",
            f"Expert model-query counts {r['query_counts']}. Reward likelihood count {r['reward_likelihoods']:,}.",
            f"GPU phase seconds {r.get('training_phase_seconds')}; peak allocated GPU bytes {r['peak_gpu_bytes']:,}.",
            f"Parameters by trainable component {manifest['parameters']}. Diagnostics {r['diagnostics']}.",
            f'[Learning, EIG, routing and credit](cell-{i}.pdf) · [Commander and responses](queries-{i}.pdf) · [Quantiles](distributions-{i}.json)'])
        forced=p/'forced_uniform_first64.npy'
        if forced.exists():
            paired.append(f'- {label}, learned minus inference-only uniform (64 paired cases): '+diff(vectors[i][:64],np.load(forced)[:,-1]))
        if i%2 and i-1 in vectors:
            paired.append(f'- T{h} {mode}, learned minus independently trained uniform: '+diff(vectors[i-1],vectors[i]))
        if i%4 in (2,3) and i-2 in vectors:
            paired.append(f'- {label}, BA-trained minus sPCE-trained on the common scorer: '+diff(vectors[i],vectors[i-2]))
    ids={p.stem:p.read_text().strip() for p in folder.glob('*.job')}
    jobs=','.join(v.split(';')[0] for v in ids.values() if v.split(';')[0].isdigit())
    if jobs:
        a=subprocess.run(['sacct','-X','-P','-j',jobs,'-o','JobID,State,ExitCode,ElapsedRaw,AllocTRES'],
                         capture_output=True,text=True)
        (out/'slurm.tsv').write_text(a.stdout or a.stderr)
    rows+=['','All terminal results use the original float64 high-contrast sPCE scorer. Intervals condition on seed 101.',
        'An em dash means there is no terminal result available for that cell.',
        '','## Paired differences (nats)','',*paired,'','## Execution','',f'Slurm receipts: {ids}.',
        'Cost projections are based on full-size optimizer steps. Measured job resource-time is in slurm.tsv.',
        '','## Architecture and gradient verification','',Path('docs/independent_information_v6.md').read_text(),
        '','## Per-run diagnostics',*detail]
    (out/'FINAL_REPORT.md').write_text('\n'.join(rows)+'\n')
    (out/'results.json').write_text(json.dumps(dict(cells=records,costs=costs,jobs=ids),indent=2)+'\n')


if __name__=='__main__': main()

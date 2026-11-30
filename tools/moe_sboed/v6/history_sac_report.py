"""Aggregate prespecified soft-history SAC cells, including incomplete cells."""
import argparse
import json
import subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

METHODS=('moe-sboed','moe-sboed-uniform')
NETS=('actor','critic1','critic2')


def entropy(x):
    return -(x*np.log(np.maximum(x,1e-30))).sum(-1)


def inspect(cell,root):
    diagnostic={}
    with np.load(cell/'diagnostics.npz') as data, PdfPages(root/'attention_and_routing.pdf') as pdf:
        for name in NETS:
            g=data[name+'_gates']
            att=data[name+'_attention']
            stage_mean=g.mean(1)
            stage_sd=g.std(1)
            avg=g.mean((0,1))
            diagnostic[name]=dict(mean=avg.tolist(),history_entropy_mean=float(entropy(g).mean()),
                batch_entropy=float(entropy(avg)),stage_mean=stage_mean.tolist(),
                stage_sd=stage_sd.tolist(),between_stage_sd=stage_mean.std(0).tolist(),
                within_stage_sd_mean=stage_sd.mean(0).tolist(),
                quantiles=np.quantile(g,[0,.1,.25,.5,.75,.9,1],axis=(0,1)).tolist(),
                pairwise_cosine=data[name+'_cosine'].mean(0).tolist(),
                pairwise_distance=data[name+'_distance'].mean(0).tolist())
            fig,ax=plt.subplots(2,2,figsize=(8,6),layout='constrained')
            for expert,axis in enumerate(ax.flat):
                img=axis.imshow(att[:,0,expert],vmin=0,vmax=1,aspect='auto',origin='lower')
                axis.set(title=f'{name} expert {expert+1}',xlabel='Prior record index',ylabel='Decision step (zero based)')
            fig.colorbar(img,ax=ax,label='Attention, shared held-out history 0')
            pdf.savefig(fig);plt.close(fig)
            fig,axes=plt.subplots(1,3,figsize=(9,3),layout='constrained')
            for j in range(4):
                axes[0].plot(stage_mean[:,j],label=f'E{j+1}')
                axes[1].plot(stage_sd[:,j])
                axes[2].hist(g[:,:,j].flatten(),bins=np.linspace(0,1,26),histtype='step')
            for ax,title in zip(axes,['Mean by step','Same-step SD','Per-history distribution']):
                ax.set_title(title)
            axes[0].legend(fontsize=7);fig.suptitle(name)
            pdf.savefig(fig);plt.close(fig)
        np.savez_compressed(root/'illustrated_history.npz',designs=data['actions'][:,0],observations=data['observations'][:,0])
    rows=[json.loads(line) for line in (cell/'learning.jsonl').read_text().splitlines()]
    fig,axes=plt.subplots(2,2,figsize=(8,6),layout='constrained')
    x=[r['updates'] for r in rows]
    axes[0,0].plot(x,[r['train_spce'] for r in rows])
    axes[0,0].set_ylabel('Collection terminal sPCE (nats)')
    for name in NETS:
        vals=np.array([r[name] for r in rows])
        axes[0,1].plot(x,vals[:,0],label=name)
        axes[1,0].plot(x,vals[:,1],label=name)
        diagnostic[name]['mean_rl_loss']=float(vals[:,0].mean())
        diagnostic[name]['mean_balance_penalty']=float(vals[:,1].mean())
        diagnostic[name]['mean_abs_rl_loss']=float(np.abs(vals[:,0]).mean())
        key=NETS.index(name)-1
        grads=[r['actor_gradients'] if key<0 else r['critic_gradients'][key] for r in rows]
        diagnostic[name]['mean_sampled_gradient_norm']={k:np.mean([v[k] for v in grads],0).tolist()
                                                        for k in ('experts','attention','router')}
    axes[0,1].set_ylabel('SAC loss');axes[0,1].legend()
    axes[1,0].set_ylabel('Weighted routing penalty')
    axes[1,1].plot(x,[r['alpha'] for r in rows]);axes[1,1].set_ylabel('Entropy temperature')
    for ax in axes.flat: ax.set_xlabel('Gradient updates')
    fig.savefig(root/'learning.pdf');plt.close(fig)
    return diagnostic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    lines=['# Soft history MoE actor–critic','',
           'CPU smoke-test diagnostics. These scores use 16 cases and 256 contrasts.' if args.smoke else
           'Terminal policy estimates use the original 2,000 held-out cases and 1,000,000 contrasts at each horizon.',
           '', '| Method | T | Seed | Full-horizon EIG (nats) | Case MCSE | Training seconds | Actor + twin critic parameters | Status |',
           '|---|---:|---:|---:|---:|---:|---|---|']
    pairs={};records={};curves={}
    for h in (15,30):
        for m in METHODS:
            receipt=args.receipts/(('smoke' if args.smoke else 'full')+f'-{h}-{m}')
            label='V6' if m==METHODS[0] else 'V6-Uniform'
            cell=Path(receipt.read_text().strip()) if receipt.exists() else None
            if cell is None or not (cell/'results.json').exists():
                status='No run receipt' if cell is None else 'Incomplete'
                lines.append(f'| {label} | {h} | 101 | — | — | — | — | {status} |')
                continue
            r=json.loads((cell/'results.json').read_text())
            if (r['smoke'],r['horizon'],r['method'],r['seed'])!=(args.smoke,h,m,101):
                raise ValueError(f'Receipt mismatch at {cell}')
            dest=args.output/f'T{h}-{m}'
            dest.mkdir(exist_ok=True)
            diag=inspect(cell,dest)
            key=f'{h}-{m}'
            records[key]=dict(manifest=r,diagnostics=diag,source=str(cell))
            v=np.load(cell/('smoke_curves.npy' if args.smoke else 'canonical_curves.npy'))
            curves[h,m]=v
            e,tr=r['evaluation'],r['training']
            lines.append(f"| {label} | {h} | 101 | {e['eig']:.4f} | {e['mcse']:.4f} | {tr['training_seconds']:.1f} | {r['actor_parameters']} + 2 × {r['critic_parameters_each'][0]} | {tr['status']} |")
        if all((h,m) in curves for m in METHODS):
            first,second=[curves[h,m] for m in METHODS]
            delta=first[:,-1]-second[:,-1]
            se=delta.std(ddof=1)/np.sqrt(len(delta))
            pairs[h]=dict(mean=delta.mean().item(),mcse=se.item(),interval95=(delta.mean()+np.array([-1,1])*1.96*se).tolist())
            fig,ax=plt.subplots(layout='constrained')
            for m,v in zip(METHODS,(first,second)):
                ax.plot(np.arange(1,h+1),v.mean(0),label=m)
            ax.set(xlabel='Completed experiments',ylabel='Mean cumulative sPCE (nats)');ax.legend()
            fig.savefig(args.output/f'T{h}-information.pdf');plt.close(fig)
    lines+=['','## Paired learned minus uniform','']
    for h,d in pairs.items():
        lo,hi=d['interval95']
        lines.append(f"- T={h} gave {d['mean']:+.4f} nats, paired 95% interval [{lo:+.4f}, {hi:+.4f}].")
    lines+=['','Intervals describe cases at seed 101. Training-seed variability is unmeasured.',
            '', '## Architecture','',
            '```text','observed designs and observations + remaining budget',
            '  actor encoder -> four independent history-attention experts -> soft feature fusion',
            '                -> shared mean/log-std head -> tanh Gaussian -> feasible design',
            '  critic 1 encoder + design -> four attention experts -> soft fusion -> Q1',
            '  critic 2 encoder + design -> four attention experts -> soft fusion -> Q2',
            '  replay -> incremental sPCE -> SAC targets with target critics and temperature',
            '```','',
            'The actor alone chooses designs at deployment. Each critic estimates entropy-regularized return. The reported EIG excludes entropy and load balancing. The trained Uniform policy fixes all three routers at one quarter.',
            '', '## Per-cell diagnostics','']
    for key,v in records.items():
        r=v['manifest'];t=r['training'];a=v['diagnostics']['actor']
        lines.append(f"- {key} · Slurm {r['job']} · {t['episodes']:,} episodes, {t['interactions']:,} interactions, {t['updates']:,} replay updates, {t['likelihood_evaluations']:,} likelihood evaluations. Actor mean weights {np.round(a['mean'],3).tolist()}. Mean within-step SD {np.round(a['within_stage_sd_mean'],3).tolist()}. Actor latency {1000*r['timing']['design_seconds']:.3f} ms. Source `{v['source']}`.")
    lines+=['','Each cell contains learning curves, routing distributions and attention plots for every expert. The JSON includes both critics, raw and weighted losses, gradient norms, feature diversity, timing and source revisions. The NPZ under each run stores per-history weights, attention and the designs and observations used. Training curves use terminal collection sPCE. Only terminal checkpoints receive the primary held-out score.']
    lines += ['','## Reproduction','',
              'From the source revision recorded for each cell, run the following on Sapelo2, supplying the original bank directory, experiment root and receipt directory. The training script takes horizon, method and approved schedule as its first three arguments.',
              '',
              '```bash','python3 -m unittest tools.tests.test_history_sac',
              'sbatch scripts/slurm/history_sac_smoke.sbatch "$BANK" "$EXPERIMENTS" "$RECEIPTS"',
              'bash scripts/slurm/submit_history_sac.sh "$T15_SCHEDULE" "$T30_SCHEDULE" "$BANK" "$EXPERIMENTS" "$RECEIPTS"',
              '```','',
              'The implementation keeps the independent critic ensemble and automatic entropy tuning from the repository SAC/REDQ trainer. It fixes the next-history mask on the next-state actor, sets discount to one and adds a batch-mean load penalty with coefficient 0.01 to each learned router. Uniform uses zero penalty. The terminal canonical scores are lower-bound estimates of full-horizon EIG. Trial scope is one seed and one benchmark.',
              '',
              '[ScaleMoE](https://proceedings.mlr.press/v306/ma26an.html) · [RL-sBOED](https://proceedings.mlr.press/v162/blau22a.html) · [DAD](https://proceedings.mlr.press/v139/foster21a.html)']
    jobids=sorted({str(v['manifest']['job']) for v in records.values() if v['manifest']['job']})
    if not args.smoke:
        jobids=sorted(set(jobids)|{p.read_text().split()[0] for p in args.receipts.glob('job-*-moe-sboed*')})
    if jobids:
        fields='JobID,State,ExitCode,ElapsedRaw,AllocCPUS,AllocTRES,TotalCPU,MaxRSS,TRESUsageInAve'
        account=subprocess.run(['sacct','-P','-j',','.join(jobids),'--format='+fields],
                               capture_output=True,text=True)
        (args.output/'slurm_accounting.tsv').write_text(account.stdout.replace('|','\t'))
        lines+=['','## Slurm accounting','',
                '| Job | State | Exit code | Wall seconds | Allocated GPU-hours | Total CPU time |',
                '|---|---|---|---:|---:|---|']
        for entry in account.stdout.splitlines()[1:]:
            items=entry.split('|')
            if len(items)<9 or items[0] not in jobids:
                continue
            allocation=dict(v.split('=',1) for v in items[5].split(',') if '=' in v)
            gpu_hours=float(items[3] or 0)*int(allocation.get('gres/gpu',0))/3600
            lines.append(f'| {items[0]} | {items[1]} | {items[2]} | {items[3]} | {gpu_hours:.3f} | {items[6]} |')
        lines+=['','Peak resident memory and any recorded GPU utilization appear in slurm_accounting.tsv. Training JSON records peak PyTorch allocation in bytes. Allocated GPU-hours include start-up, scoring and diagnostics.']
    if not args.smoke:
        lines+=['','## Scope and verification','',
                'The approved schedule is a maximum of 20,000 SAC optimizer steps with 2,000 training contrasts, 100 episodes per collection, a 100,000-transition warmup, and 64 replay updates per eligible collection of 100 episodes. Replay batches have 4,096 transitions. The four-hour H100 allocation reserves ten minutes for terminal evaluation and diagnostics. Every learned or uniform checkpoint starts from scratch. No training-seed SD can be estimated.',
                '',
                'The submission wrapper checks for four successful smoke receipts. Each smoke job runs the 15 unit tests before exercising the trainer. Each cell manifest records its source revision and both frozen evaluation hashes.',
                '',
                'For the learned actor, the forced-uniform diagnostic reuses the first 64 primary cases and all contrasts. Its paired difference in statistics.json measures an inference-only routing intervention. The primary control is trained with all actor and critic gates fixed at one quarter.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    (args.output/'statistics.json').write_text(json.dumps(dict(cells=records,paired=pairs),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()

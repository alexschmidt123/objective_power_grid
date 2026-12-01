"""Four matched T30 checkpoints and the residual head attribution audit."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np

from tools.moe_sboed.v6.history_sac_report import inspect

METHODS=('moe-sboed','moe-sboed-uniform')
NAMES=('Residual V6','Residual Uniform','Pure V6','Pure Uniform')


def read(path):
    return json.loads(path.read_text())


def paired(d):
    se=d.std(ddof=1)/np.sqrt(len(d))
    return dict(n=len(d),difference=float(d.mean()),mcse=float(se),
                lower=float(d.mean()-1.96*se),upper=float(d.mean()+1.96*se))


def off_diagonal(matrix):
    return float(np.asarray(matrix)[np.triu_indices(4,1)].mean())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('original',type=Path)
    ap.add_argument('study',type=Path)
    a=ap.parse_args()
    out=a.study/'report'
    out.mkdir(exist_ok=True)
    cells={}; scores={}; audits={}; cases=[]
    lines=['# Does the residual head bypass weaken expert routing?','',
           '| Model | T | Seed | Terminal EIG (nats) | Case MCSE | Training minutes | H100 job |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for i,label in enumerate(NAMES):
        method=METHODS[i%2]
        receipts=a.original if i<2 else a.study
        cell=Path((receipts/f'full-30-{method}').read_text().strip())
        r=read(cell/'results.json')
        audit=read(a.study/('residual' if i<2 else 'pure')/f'30-{method}.json')
        cases.append(audit['history_sha256'])
        if r['smoke'] or (r['seed'],r['horizon'],r['method'],r['training']['updates'])!=(101,30,method,20000):
            raise ValueError(f'Incomplete or mismatched checkpoint {cell}')
        if r['checkpoint_sha256']!=audit['actor_sha256']:
            raise ValueError(f'Checkpoint receipt mismatch {cell}')
        dest=out/label.replace(' ','_')
        dest.mkdir(exist_ok=True)
        diagnostics=inspect(cell,dest)
        v=np.load(cell/'canonical_curves.npy')[:,-1]
        if v.shape!=(2000,) or not np.isclose(v.mean(),r['evaluation']['eig'],rtol=0,atol=1e-10):
            raise ValueError('Invalid EIG vector')
        if i:
            first=cells[NAMES[0]]['manifest']
            assert first['protocol']==r['protocol'] and first['schedule']==r['schedule']
        scores[label]=v; audits[label]=audit
        cells[label]=dict(path=str(cell),manifest=r,diagnostics=diagnostics)
        lines.append(f"| {label} | 30 | 101 | {v.mean():.4f} | {r['evaluation']['mcse']:.4f} | {r['training']['training_seconds']/60:.2f} | {r['job']} |")
    if len(set(cases))!=1:
        raise ValueError('Diagnostic histories differ across checkpoints')
    rr,ru,pp,pu=[scores[k] for k in NAMES]
    diffs={'Residual learned − uniform':rr-ru,'Pure learned − uniform':pp-pu,
           'Pure − residual, learned':pp-rr,'Pure − residual, uniform':pu-ru,
           'Change in learned-routing advantage':(pp-pu)-(rr-ru)}
    comparisons={k:paired(v) for k,v in diffs.items()}
    lines+=['','## Paired contrasts on the canonical bank','',
            '| Comparison | Difference, nats | Paired MCSE | 95% case interval |','|---|---:|---:|---|']
    for k,v in comparisons.items():
        lines.append(f"| {k} | {v['difference']:+.4f} | {v['mcse']:.4f} | [{v['lower']:+.4f}, {v['upper']:+.4f}] |")
    lines+=['','Positive change in learned-routing advantage means removal of the skip increased learned-minus-uniform EIG. All estimates use seed 101 and the same 2,000 truths, noise and decision RNG protocol, frozen likelihood scorer and 1,000,000 contrasts. The intervals are conditional on the trained checkpoints.','',
            '## Forced uniform on the learned residual actor','',
            '| T | Learned EIG, first 64 | Forced EIG, first 64 | Forced − learned, nats (95% interval) | Mean sampled design displacement | 95th percentile |',
            '|---:|---:|---:|---|---:|---:|']
    old=read(a.original/'report/statistics.json')['cells']
    for h in (15,30):
        audit=read(a.study/'residual'/f'{h}-moe-sboed.json')
        e=old[f'{h}-moe-sboed']['manifest']['forced_uniform_first64']
        d=-e['learned_minus_forced'];se=e['paired_mcse']
        design=audit['terms']['design_intervention']
        lines.append(f"| {h} | {e['eig']-d:.4f} | {e['eig']:.4f} | {d:+.4f} [{d-1.96*se:+.4f}, {d+1.96*se:+.4f}] | {design['mean_sampled_design_shift']:.4f} | {design['p95_sampled_design_shift']:.4f} |")
    lines+=['','EIG uses the existing 64-case closed-loop evaluation. The separate action intervention uses 128 archived common histories per stage, with 16 identical Gaussian exploration draws per comparison. Displacement is the Euclidean distance in the physical design box. Holding history fixed isolates the direct effect on the next decision.','',
            '## Path contributions at T=30','',
            'Each affine head was decomposed as Wc + Wm + b on the same saved histories. The path columns give root mean square over histories, stages and output coordinates. Actor rows use Gaussian location and raw log-scale logits before clipping. Critic rows hold the experimental design fixed. Root mean squares can differ from the RMS of their sum because the terms can cancel.','',
            '| Model | Head | Direct Wc RMS | Expert Wm RMS | Bias RMS | Output RMS | Gate intervention RMS |',
            '|---|---|---:|---:|---:|---:|---:|']
    for name,audit in audits.items():
        for n in ('actor_location_logits','actor_raw_log_std','critic1','critic2'):
            z=audit['terms'][n]
            lines.append(f"| {name} | {n} | {z['context_rms']:.4f} | {z['mixture_rms']:.4f} | {z['bias_rms']:.4f} | {z['output_rms']:.4f} | {z['routing_change_rms']:.4f} |")
    lines+=['','## Specialization on identical histories','',
           '| Model | Network | Mean per-history entropy | Within-stage routing SD | Mean pairwise feature distance | Mean pairwise cosine | Mean expert gradient norm | Router gradient norm |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for label,cell in cells.items():
        for net,d in cell['diagnostics'].items():
            g=d['mean_sampled_gradient_norm']
            lines.append(f"| {label} | {net} | {d['history_entropy_mean']:.4f} | {np.mean(d['within_stage_sd_mean']):.4f} | {off_diagonal(d['pairwise_distance']):.4f} | {off_diagonal(d['pairwise_cosine']):.4f} | {np.mean(g['experts']):.4f} | {g['router']:.4f} |")
    lines+=['','Within-stage SD is averaged across stages and experts. Entropy is in nats, with a uniform maximum of 1.3863. Distances compare expert features before the shared head. Gradient norms summarize recorded training updates; the JSON also gives each expert and attention gradient.','',
            '## Computational costs','',
            '| Model | Episodes | Simulator observations | Training likelihoods | Replay draws | Single design (ms) | Peak GPU GiB |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for label,c in cells.items():
        r=c['manifest'];t=r['training']
        lines.append(f"| {label} | {t['episodes']:,} | {t['interactions']:,} | {t['likelihood_evaluations']:,} | {t['replay_samples']:,} | {r['timing']['design_seconds']*1000:.3f} | {r['peak_gpu_bytes']/2**30:.2f} |")
    jobs=','.join(str(c['manifest']['job']) for c in cells.values())
    ledger=subprocess.run(['sacct','-XP','-j',jobs,'--format=JobID,ElapsedRaw,AllocTRES,TotalCPU,State'],capture_output=True,text=True)
    (out/'slurm_accounting.tsv').write_text(ledger.stdout.replace('|','\t'))
    lines+=['','Each job used one H100. Per-job allocation wall time, including terminal evaluation, is in slurm_accounting.tsv. All four used the same stochastic SAC trainer, twin critics, replay cadence, training contrasts and 0.01 learned-router penalty. Each pure network retains context as input to its experts and router. The shared head decodes only the weighted expert features. No baseline or residual checkpoint was retrained.','',
            'The per-model PDFs show attention, routing distributions and learning curves. Per-stage and per-expert diagnostics, resource receipts, and source paths are in results.json.']
    result=dict(cells=cells,attribution=audits,comparisons=comparisons)
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()

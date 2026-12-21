"""Collect complete runs only. A missing control is never imputed."""
import fcntl,json,math,statistics
from pathlib import Path
import numpy as np

study=Path(__file__).resolve().parent
root=study.parents[1]
def read(p):
    return json.loads(p.read_text())
def run(b):
    return Path((b/'full-run').read_text().strip())
def summary(xs):
    return dict(mean=statistics.mean(xs),seed_se=statistics.stdev(xs)/math.sqrt(len(xs)))

def collect():
    result={}
    for h in (15,30):
        rows=[]
        for seed in range(101,106):
            b=study/f'T{h}_seed{seed}'
            if not (b/'full-run').is_file():continue
            d=run(b)
            if not (d/'inference_controls.json').is_file():continue
            base=run(root/f'reports/shared_features_8k_replication_20261216/51101755/T{h}_seed{seed}')
            ev=read(d/'evaluation.json')
            ctl=read(d/'inference_controls.json')
            meta=read(d/'manifest.json')
            assert meta['seed']==seed and meta['horizon']==h
            assert read(d/'status.json')['completed_updates']==20000
            assert ev['protocol']==read(base/'evaluation.json')['protocol']==ctl['protocol']
            diff=np.load(d/'canonical_curves.npy')[:,-1]-np.load(base/'canonical_curves.npy')[:,-1]
            rows.append(dict(seed=seed,eig=ev['eig'],case_se=ev['mcse'],vs_original=float(diff.mean()),
                vs_original_case_se=float(diff.std(ddof=1)/math.sqrt(len(diff))),
                vs_uniform=ctl['arms']['uniform']['learned_minus_arm'],
                vs_shuffled=ctl['arms']['shuffled']['learned_minus_arm'],
                offline_s=read(d/'training.json')['seconds'],profile_s=meta['prior_allocation_seconds'],
                throughput=2000/ev['rollout_seconds'],episode_ms=ctl['batch1_episode_median_ms'],
                design_ms=ctl['batch1_last_design_median_ms'],routing=ctl['routing'],checkpoint=ctl['checkpoint_sha256']))
        result[str(h)]=dict(rows=rows,complete=len(rows)==5)
        if len(rows)==5:
            result[str(h)]['aggregate']={k:summary([x[k] for x in rows]) for k in
                ('eig','vs_original','vs_uniform','vs_shuffled','offline_s','throughput','episode_ms','design_ms')}
    tmp=study/'summary.json.tmp'
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False))
    tmp.replace(study/'summary.json')

if __name__=='__main__':
    with (study/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        collect()

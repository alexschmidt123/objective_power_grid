"""Aggregate the prespecified frozen-checkpoint routing interventions by canonical case ID."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np

def summarize(x):
    se=float(x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n=len(x),mean=float(x.mean()),mcse=se,ci95=[float(x.mean()-1.961152*se),float(x.mean()+1.961152*se)])
def main():
    p=argparse.ArgumentParser()
    for k in ('diagnostic','deterministic','random','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();parts=[np.load(a.diagnostic/f'scores-{i:02}.npz') for i in range(25)]
    assert np.array_equal(np.concatenate([v['ids'] for v in parts]),np.arange(2000))
    scores={k:np.concatenate([v[k] for v in parts])[:,-1] for k in ('learned','centered')}
    assert hashlib.sha256(a.random.read_bytes()).hexdigest()=='703aa1fcb670e641560f6780ff95c8370c258d27bdf6ffb1f8542ae03f6b33cf'
    scores['random']=np.load(a.random).reshape(2000);scores['deterministic']=np.load(a.deterministic)[:,-1]
    assert abs(scores['deterministic'].mean()-6.851394812358647)<1e-10
    assert all(np.isfinite(x).all() for x in scores.values())
    res={k:summarize(x) for k,x in scores.items()}
    for k,j in [('learned','centered'),('learned','deterministic'),('centered','deterministic'),('learned','random'),('centered','random')]:
        res[k+'_minus_'+j]=summarize(scores[k]-scores[j])
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False))
if __name__=='__main__':main()

"""Summarize the frozen runs. Use --primary with local case files to rebuild the primary table."""
import sys
import json
from pathlib import Path
import numpy as np

s = Path(__file__).resolve().parent
primary = json.loads((s/'summary.json').read_text())
modes = ['adaptive','uniform','stage','full']


def stats(z):
    assert np.isfinite(z).all() and z.ndim == 1
    return np.array([z.mean(),z.std(ddof=1)/np.sqrt(len(z))])


def primary_check():
    curves = {}
    for k in modes:
        root = s if k in ('adaptive','stage') else s.parent/'history/k16'
        d = root/('T30_seed101_'+k)/'diagnostics'
        cell = primary['arms'][k]
        if not d.exists():
            d = Path(cell['path'])
        x = curves[k] = np.load(d/'canonical_curves.npy')
        assert x.shape == (2000,30)
        np.testing.assert_allclose(stats(x[:,-1]), [cell['terminal'][i] for i in ('mean','case_se')],atol=1e-9,rtol=0)
        log = [json.loads(i) for i in (d/'learning.jsonl').read_text().splitlines()]
        assert log[0]['max_weight_mean'] == .25 and log[-1]['update'] == 20000
        print(k,'last 40 logs',*[np.mean([i[j] for i in log[-40:]]) for j in
              ('spce_or_ba','max_weight_mean','terminal_true_particle_mass_above_99pct_fraction')])
        if k == 'uniform':
            continue
        w = np.load(d/'gates_and_response_rms.npy')[:,:,:4]
        np.testing.assert_allclose(w.sum(-1),1)
        parts = np.array([((w.mean((0,1))-.25)**2).mean(),w.mean(0).var(0).mean(),w.var(0).mean()])
        np.testing.assert_allclose(parts.sum(),((w-.25)**2).mean())
        print(k,'max, mean and bias/step/case shares',w.max(),w.mean((0,1)),parts/parts.sum())
        if k == 'adaptive':
            for name in ('uniform','shuffled','step_mean'):
                scores = np.load(d/f'inference_{name}.npy')
                val = cell['controls']['arms'][name]
                np.testing.assert_allclose(stats(x[:,-1]-scores[:,-1]),[val['learned_minus_arm'],val['paired_case_se']],rtol=0,atol=1e-9)
    for lo,hi in [(1,5),(6,10),(7,9),(11,30),(1,30)]:
        a,u,t,f = [v[:,hi-1]-(v[:,lo-2] if lo>1 else 0) for v in curves.values()]
        print(lo,hi,'adaptive, uniform, difference, vs previous',*[stats(v) for v in (a,u,a-u,a-f)])


def fresh_check():
    scores = json.loads((s/'probe_51276245.json').read_text())
    z = np.load(s/'probe_51276245.npz')
    assert (scores['seed'],scores['k'],scores['n']) == (898310,1000000,768)
    for k,item in scores['arms'].items():
        y = z['y_'+k]
        np.testing.assert_allclose(stats(y),item['eig'])
        np.testing.assert_allclose(stats(y-z['y_adaptive']),item['vs_adaptive'])
        print(k,stats(y-z['y_adaptive']))
    truth = z['truth'].reshape(-1,1,2,2)
    dist = {k:np.linalg.norm(z[k][:,:,None,:]-truth,axis=-1) for k in modes}
    for lo,hi in [(1,5),(6,10),(7,9),(11,30),(1,30)]:
        near,far,spread = [],[],[]
        for k in modes:
            d = dist[k][:,lo-1:hi]
            near.append(d.min(2).mean(1))
            far.append(d.min(1).max(1))
            spread.append(np.linalg.norm(z[k][:,lo-1:hi],axis=2).mean(1))
        for name,seq in [('nearest',near),('worse covered',far),('sensor radius',spread)]:
            print(lo,hi,name,np.mean(seq,axis=1),stats(seq[0]-seq[1]))
    # Retrospective diagnostics. The policy does not observe truth.
    for k in modes:
        d = dist[k][:,6:9,:]
        i = d.argmin(-1)
        same = (i == i[:,0:1]).all(1)
        sq = d*d + 1e-4
        sensitivity = np.linalg.norm(2*d/(sq**2),axis=2)/(.1+(1/sq).sum(2))
        if k == 'adaptive':
            base_same,base_sens = same.astype(float),sensitivity
        print(k,'same nearest source, mean sensitivity',same.mean(),sensitivity.mean(),
              stats(base_same-same),stats((base_sens-sensitivity).mean(1)))
    for j in range(4,11):
        print(j+1,'distance',*[round(dist[k][:,j].min(1).mean(),4) for k in modes])
    pre = json.loads((s/'prefix_51276336.json').read_text())
    assert list(pre) == list(map(str,range(6,11)))
    for j,v in pre.items():
        np.testing.assert_allclose(v['original'][0]-v['mean'][0],v['benefit'][0],atol=1e-12)
        print(j,'single-decision benefit',v['benefit'])


if __name__ == '__main__':
    if '--primary' in sys.argv:
        primary_check()
    if '--fresh' in sys.argv:
        fresh_check()

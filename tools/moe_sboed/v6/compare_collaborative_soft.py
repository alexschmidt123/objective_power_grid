"""Summarize one submitted eight-cell campaign, pairing only identical evaluation cases."""
import argparse
import json
from pathlib import Path

import numpy as np


def estimate(values):
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values)))


def summary(campaign):
    lines = ['# Collaborative Soft V6, seed 101', '',
             'Full-horizon frozen sPCE in nats. Uncertainty is evaluation-case MCSE.', '',
             '| Training | Routing | T | Status | EIG ± MCSE | Profile + training minutes |',
             '|---|---|---:|---|---:|---:|']
    cases, protocols = {}, {}
    for i in range(8):
        mode = 'sPCE' if i<4 else 'BA'
        method = 'Uniform' if i%2 else 'Learned'
        h = (15,15,30,30)[i%4]
        receipt = campaign/f'full-{i}'
        status, score, minutes = 'No completed run receipt', '—', '—'
        if (campaign/f'budget-stop-{i}.json').exists():
            status = 'Stopped at profile budget check'
        if receipt.exists():
            folder = Path(receipt.read_text().strip())
            def read(name):
                return json.loads((folder/name).read_text())
            state = read('status.json') if (folder/'status.json').exists() else {}
            status = state.get('status','Incomplete') + ' (' + str(state.get('completed_updates','?')) + ' updates)'
            if state.get('status') == 'completed':
                meta, ev, train = (read(x+'.json') for x in ('manifest','evaluation','training'))
                expected_mode = 'spce' if i<4 else 'variational_ba'
                expected_method = 'moe-sboed-uniform' if i%2 else 'moe-sboed'
                if (meta['horizon'],meta['method'],meta['seed'],meta['estimator']) != (h,expected_method,101,expected_mode):
                    raise ValueError(f'Wrong run identity in cell {i}')
                protocol = ev['protocol']
                if (protocol['cases'],protocol['contrasts']) != (2000,1000000):
                    raise ValueError(f'Wrong evaluation size in cell {i}')
                if h in protocols and protocols[h] != protocol:
                    raise ValueError(f'Mixed banks/scorers at T={h}')
                protocols[h] = protocol
                curve = np.load(folder/'canonical_curves.npy',allow_pickle=False)
                if curve.dtype != np.float64 or curve.shape != (2000,h) or not np.isfinite(curve).all():
                    raise ValueError(f'Invalid case vector in cell {i}')
                cases[i] = curve[:,-1]
                mean,se = estimate(cases[i])
                np.testing.assert_allclose([mean,se],[ev['eig'],ev['mcse']],rtol=0,atol=1e-9)
                score = f'{mean:.4f} ± {se:.4f}'
                minutes = f"{(meta['prior_allocation_seconds']+train['seconds'])/60:.2f}"
        lines.append(f'| {mode} | {method} | {h} | {status} | {score} | {minutes} |')
    lines += ['', '| Paired comparison | T | Difference ± MCSE |', '|---|---:|---:|']
    for a,b,label in [(0,1,'Learned − uniform (sPCE)'),(2,3,'Learned − uniform (sPCE)'),
                      (4,5,'Learned − uniform (BA)'),(6,7,'Learned − uniform (BA)'),
                      (4,0,'BA − sPCE (learned)'),(5,1,'BA − sPCE (uniform)'),
                      (6,2,'BA − sPCE (learned)'),(7,3,'BA − sPCE (uniform)')]:
        difference='Unavailable'
        if a in cases and b in cases:
            mean,se=estimate(cases[a]-cases[b])
            difference=f'{mean:+.4f} ± {se:.4f}'
        lines.append(f'| {label} | {(15,15,30,30)[a%4]} | {difference} |')
    return '\n'.join(lines)+'\n'


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    print(summary(parser.parse_args().campaign),end='')

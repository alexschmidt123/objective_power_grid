"""Paired frozen evaluation of stage-centered RL against its two training controls."""
import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from tools.moe_sboed.v6.compare_collaborative_soft import estimate


def summarize(campaign, control):
    arms = [('Stage baseline', campaign, 2), ('Original router', control, 2),
            ('Fixed uniform', control, 3)]
    scores = {}
    protocol = control_config = None
    for label, root, task in arms:
        receipt = root / f'full-{task}'
        if not receipt.exists():
            print(label, 'has no full training receipt')
            continue
        folder = Path(receipt.read_text().strip())
        status = folder / 'status.json'
        if not status.exists() or json.loads(status.read_text())['status'] != 'completed':
            print(label, 'has no completed frozen evaluation')
            continue
        cfg = yaml.safe_load((folder / 'config.yaml').read_text())
        stage_baseline = cfg.pop('stage_credit_baseline', False)
        if stage_baseline != (root == campaign) or (control_config is not None and cfg != control_config):
            raise ValueError('Unmatched training settings')
        control_config = cfg
        meta = json.loads((folder / 'manifest.json').read_text())
        expected = 'moe-sboed-uniform' if task == 3 else 'moe-sboed'
        if (meta['method'], meta['seed'], meta['estimator'], meta['horizon']) != (expected,101,'spce',30):
            raise ValueError('Wrong method, seed, estimator or horizon')
        ev = json.loads((folder / 'evaluation.json').read_text())
        p = ev['protocol']
        if (p['cases'],p['contrasts'],p['view_horizon']) != (2000,1000000,30) or (protocol is not None and protocol != p):
            raise ValueError('Incompatible evaluation protocol')
        protocol = p
        curves = np.load(folder / 'canonical_curves.npy',allow_pickle=False)
        if curves.dtype != np.float64 or curves.shape != (2000,30) or not np.isfinite(curves).all():
            raise ValueError('Invalid frozen scores')
        scores[label] = curves[:,-1]
        mean, se = estimate(scores[label])
        np.testing.assert_allclose([mean,se],[ev['eig'],ev['mcse']],rtol=0,atol=1e-9)
        print(f'{label} EIG {mean:.4f} ± {se:.4f} nats')
    for label in ('Original router','Fixed uniform'):
        if 'Stage baseline' in scores and label in scores:
            mean, se = estimate(scores['Stage baseline'] - scores[label])
            print(f'Stage baseline minus {label}: {mean:+.4f} ± {se:.4f} nats (paired MCSE)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('campaign',type=Path)
    parser.add_argument('control',type=Path)
    args = parser.parse_args()
    summarize(args.campaign,args.control)

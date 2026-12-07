"""Summarize authorized cells, retaining failed gates and paired case uncertainty."""
import json
import sys
from pathlib import Path
import numpy as np


def estimate(x):
    return f'{x.mean():.5f} ± {x.std(ddof=1)/len(x)**.5:.5f}'


def main(directory):
    for h,first in ((15,0),(30,2)):
        protocol = initial = config = None
        scores = []
        for index,method in ((first,'moe-sboed'),(first+1,'moe-sboed-uniform')):
            receipt=directory/f'full-{index}'
            if not receipt.is_file():
                print(h,method,'missing run receipt')
                continue
            root=Path(receipt.read_text().strip())
            if not (root/'status.json').is_file():
                print(h,method,'no final status',root)
                continue
            status=json.loads((root/'status.json').read_text())
            manifest=json.loads((root/'manifest.json').read_text())
            assert (manifest['method'],manifest['horizon'],manifest['seed'])==(method,h,101)
            cfg=json.loads((root/'config.json').read_text())
            assert config is None or cfg==config
            config=cfg
            identity=[manifest[k] for k in ('actor','critic','posterior')]
            assert initial is None or initial==identity
            initial=identity
            tr=json.loads((root/'training.json').read_text())
            print(h,method,status,'episodes',tr['episodes'],'training seconds',tr['seconds'],
                  'router likelihoods',tr['replay_likelihoods'])
            complete = status['status']=='completed'
            if not status.get('frozen_evaluation_completed',complete):
                continue
            updates = tr['design_updates']
            if complete:
                assert updates == cfg['updates']
            else:
                assert status['status'] == 'budget_stop' and updates <= cfg['updates']
            assert tr['episodes'] == cfg['initial_replay'] + updates * cfg['new_trajectories']
            assert tr['router_updates'] == (updates if index==first else 0)
            e=json.loads((root/'evaluation.json').read_text())
            assert protocol is None or e['protocol']==protocol
            protocol=e['protocol']
            assert (protocol['cases'],protocol['contrasts'],protocol['view_horizon'])==(2000,1000000,h)
            v=np.load(root/'canonical_curves.npy',allow_pickle=False)
            assert v.shape==(2000,h) and v.dtype==np.float64 and np.isfinite(v).all()
            z=v[:,-1]
            np.testing.assert_allclose([z.mean(),z.std(ddof=1)/len(z)**.5],
                                       [e['eig'],e['mcse']],atol=1e-9,rtol=0.)
            label = 'full-schedule sPCE' if complete else 'partial-budget sPCE'
            print(h,method,label,estimate(z),'failed BA checks',status.get('failed_validation_updates',[]))
            if complete:
                scores.append(z)
        if len(scores)==2:
            print(h,'learned minus uniform',estimate(scores[0]-scores[1]))


if __name__=='__main__':
    main(Path(sys.argv[1]))

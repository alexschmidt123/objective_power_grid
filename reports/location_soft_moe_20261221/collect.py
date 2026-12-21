"""Collect only complete terminal scores and separate inference diagnostics."""
import fcntl
import hashlib
import json
import math
from pathlib import Path
import numpy as np

study = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def collect(h):
    rows, curves, lock = {}, {}, None
    for mode in ('full', 'uniform'):
        cell = study / f'T{h}_seed101_{mode}'
        receipt = cell / 'full-run'
        if not receipt.is_file():
            continue
        run = Path(receipt.read_text().strip())
        if not (run/'status.json').is_file():
            continue
        status = read(run/'status.json')
        row = rows[mode] = dict(status=status['status'], path=str(run))
        if status['status'] != 'completed':
            continue
        meta = read(run/'manifest.json')
        train = read(run/'training.json')
        ev = read(run/'evaluation.json')
        assert status['completed_updates'] == 20000
        assert train['posterior_updates'] == 0
        assert train['router_updates'] == (20000 if mode=='full' else 0)
        assert (meta['horizon'], meta['seed']) == (h, 101)
        assert meta['initialization']['mixing'] == mode
        assert meta['initialization']['inherited_checkpoints'] == 0
        assert meta['initialization']['objective'] == 'terminal_spce_only'
        if lock is None:
            lock = ev['protocol']
        assert ev['protocol']==lock and lock['view_horizon']==h
        assert lock['cases']==2000 and lock['contrasts']==1000000
        assert lock['bank_sha256']=='52c0c614c4ee3b63d58ccda60714b38b00a2c0ca35564a428fe8cc2ce8d727c5'
        assert lock['scorer_sha256']=='64c67b6547c77f4823b487493ed0703efbd3f04d7308019e875d145505695f2f'
        z = np.load(run/'canonical_curves.npy',allow_pickle=False)
        assert z.shape==(2000,h) and np.isfinite(z).all()
        assert abs(z[:,-1].mean()-ev['eig']) < 1e-9
        curves[mode] = z
        row.update(eig=ev['eig'], case_mcse=ev['mcse'], training_s=train['seconds'],
                   preparation_s=meta['prior_allocation_seconds'], setup_s=meta['setup_seconds'],
                   checkpoint=hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest(),
                   peak_gpu_bytes=train['peak_gpu_bytes'], gpu=meta['gpu'],
                   batch16_episodes_per_s=2000/ev['rollout_seconds'], scoring_s=ev['scoring_seconds'])
        ctl = run/'inference_controls.json'
        if ctl.exists():
            c = read(ctl)
            assert c['protocol']==lock and row['checkpoint']==c['checkpoint_sha256']
            row['diagnostics'] = c
    result = dict(arms=rows, protocol=lock, seed=101, complete=len(curves)==2)
    if len(curves)==2:
        diff = curves['full'] - curves['uniform']
        result.update(full_minus_uniform=float(diff[:,-1].mean()),
                      paired_case_se=float(diff[:,-1].std(ddof=1)/math.sqrt(2000)),
                      mean_gap_by_step=diff.mean(0).tolist())
    return result


if __name__ == '__main__':
    with (study/'collect.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        out = {str(h):collect(h) for h in (15,30)}
        tmp = study/'summary.json.tmp'
        tmp.write_text(json.dumps(out,indent=2,allow_nan=False))
        tmp.replace(study/'summary.json')

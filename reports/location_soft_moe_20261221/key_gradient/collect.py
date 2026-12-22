"""Verify the new fits and compare final checkpoints on the locked T=30 bank."""
from pathlib import Path
import fcntl
import hashlib
import json
import math
import sys
import numpy as np
import yaml

study = Path(__file__).resolve().parent
source = study.parent/'expert_gate'
seed=int(sys.argv[2])
assert seed in (101,102,103,104,105)
modes = ('adaptive','detached','uniform')
assert sys.argv[1] in modes


def read(p):
    return json.loads(p.read_text())


def stats(values):
    return dict(mean=float(values.mean()), case_se=float(values.std(ddof=1)/math.sqrt(len(values))))


def verify(run, tag, protocol, reference=None):
    cfg = yaml.safe_load((run/'config.yaml').read_text())
    meta = read(run/'manifest.json')
    init = meta['initialization']
    training = read(run/'training.json')
    ev = read(run/'evaluation.json')
    status = read(run/'status.json')
    assert status['status']=='completed' and status['completed_updates']==20000
    assert training['posterior_updates']==0
    assert training['router_updates']==(0 if tag=='uniform' else 20000)
    assert training['contrastive_likelihoods']==20000*2000*30*16001
    assert (meta['seed'],meta['horizon'],meta['estimator'])==(seed,30,'spce')
    assert init['inherited_checkpoints']==0 and init['objective']=='terminal_spce_only'
    assert cfg['mixing']==init['mixing']==('adaptive' if tag=='detached' else tag)
    assert cfg.get('key_gradient')==init.get('key_gradient')==('stop' if tag=='detached' else None)
    assert cfg['expert_seeds']==init['expert_seeds']==[202611088101+i+1000*(seed-101) for i in range(4)]
    assert cfg['contrasts']==16000 and cfg['validation_spce_contrasts']==1000000
    assert cfg['stop_at_time_limit'] is False and ev['protocol']==protocol
    if tag!='uniform':
        assert cfg['architecture']=='expert_response_gate' and init['dispatch']=='uniform'
        assert meta['parameters']['router']==16504
    for u in cfg['validation_updates']:
        val = read(run/f'validation-{u}.json')
        assert val['contrasts']==1000000 and val['cases']==128
    scores = np.load(run/'canonical_curves.npy',allow_pickle=False)
    assert scores.shape==(2000,30) and np.isfinite(scores).all()
    assert abs(scores[:,-1].mean()-ev['eig'])<1e-9
    digest = hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest()
    if reference:
        assert digest==reference['checkpoint'] and abs(ev['eig']-reference['terminal']['mean'])<1e-9
    out = dict(path=str(run), checkpoint=digest, terminal=stats(scores[:,-1]),
               preparation_s=meta['prior_allocation_seconds']+meta['setup_seconds'],
               training_s=training['seconds'], peak_gpu_bytes=training['peak_gpu_bytes'],
               gpu=meta['gpu'], batch16_episodes_s=2000/ev['rollout_seconds'],
               scoring_s=ev['scoring_seconds'], parameters=meta['parameters'])
    ctl = run/'inference_controls.json'
    if ctl.exists():
        x = read(ctl)
        assert x['protocol']==protocol and x['checkpoint_sha256']==digest and x['replay_error']<1e-9
        if tag!='uniform':
            for key in ('uniform','step_mean','shuffled','e1','e2','e3','e4'):
                y = np.load(run/f'inference_{key}.npy',allow_pickle=False)
                assert y.shape==scores.shape and np.isfinite(y).all()
                assert abs(y[:,-1].mean()-x['arms'][key]['eig'])<1e-9
        out['controls']=x
    return scores,out


with (study/'collect.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    old=read(source/'summary.json')
    proto=old['protocol']
    assert old['complete'] and (proto['view_horizon'],proto['cases'],proto['contrasts'])==(30,2000,1000000)
    assert proto['bank_sha256']=='52c0c614c4ee3b63d58ccda60714b38b00a2c0ca35564a428fe8cc2ce8d727c5'
    assert proto['scorer_sha256']=='64c67b6547c77f4823b487493ed0703efbd3f04d7308019e875d145505695f2f'
    values,results,gaps={},{},{}
    for tag in modes:
        if seed==101 and tag!='detached':
            r=old['arms'][tag]
            values[tag],results[tag]=verify(Path(r['path']),tag,proto,r)
            continue
        receipt=study/f'T30_seed{seed}_{tag}'/'full-run'
        if not receipt.is_file() or not receipt.read_text().strip():
            continue
        run=Path(receipt.read_text().strip())
        if not (run/'status.json').exists() or read(run/'status.json')['status']!='completed':
            continue
        if not (run/'evaluation.json').exists():
            continue
        values[tag],results[tag]=verify(run,tag,proto)
    assert sys.argv[1] in results
    for a,b in [('detached','adaptive'),('detached','uniform'),('adaptive','uniform')]:
        if a in values and b in values:
            diff=values[a]-values[b]
            gaps[a+'_minus_'+b]=dict(**stats(diff[:,-1]),by_step=diff.mean(0).tolist())
    complete=all('controls' in results.get(m,{}) for m in modes)
    tmp=study/'summary.tmp'
    tmp.write_text(json.dumps(dict(protocol=proto,seed=seed,arms=results,
                                  differences=gaps,complete=complete),indent=2,allow_nan=False))
    tmp.replace(study/f'summary_{seed}.json')
    print({k:v['terminal'] for k,v in results.items()})
    paths=[study/f'summary_{k}.json' for k in (101,102,103,104,105)]
    if all(p.is_file() and read(p)['complete'] for p in paths):
        rows=[read(p) for p in paths]
        agg={}
        for group in ('arms','differences'):
            for key in rows[0][group]:
                vals=[r[group][key] for r in rows]
                numbers=[(v['terminal'] if group=='arms' else v)['mean'] for v in vals]
                s=stats(np.asarray(numbers))
                agg[key]=dict(mean=s['mean'],seed_se=s['case_se'],per_seed=numbers)
        (study/'aggregate.json').write_text(json.dumps(agg,indent=2,allow_nan=False))

"""Collect verified final trajectories. Never select checkpoints or exclude low scores."""
import fcntl
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import yaml

study=Path(__file__).resolve().parent
root=study.parents[2]
seeds=range(101,106)
modes=('full','dispatch','combine','uniform')
template=yaml.safe_load((root/'configs/moe_sboed/v6/normalized_history_16k.yaml').read_text())


def read(path):
    return json.loads(path.read_text())


def stats(z):
    return dict(mean=float(z.mean()),case_se=float(z.std(ddof=1)/np.sqrt(z.size)))


def source(h,seed,tag):
    key=f'T{h}_seed{seed}_{tag}'
    if tag=='uniform':
        if seed==101:
            return study.parent/'history/k16'/key,True
        if h==30:
            return study.parent/'key_gradient'/key,True
    return study/key,False


def verify(h,seed,tag):
    cell,reuse=source(h,seed,tag)
    job=int((cell/'job').read_text())
    run=Path((cell/'full-run').read_text().strip())
    cfg=yaml.safe_load((run/'config.yaml').read_text())
    expected=dict(template,seed=seed,mixing=tag,
                  expert_seeds=[x+1000*(seed-101) for x in template['expert_seeds']])
    if reuse:
        expected['architecture']='history_soft_moe'
    assert cfg==expected, (run,'schedule or seed mismatch')
    meta=read(run/'manifest.json')
    init=meta['initialization']
    assert meta['method']==('moe-sboed-uniform' if tag=='uniform' else 'moe-sboed')
    assert init['architecture']==cfg['architecture']
    protocol=read(study.parent/'history/summary.json')[str(h)]['k16']['protocol']
    assert (protocol['view_horizon'],protocol['cases'],protocol['contrasts'])==(h,2000,1000000)
    assert protocol['bank_sha256']=='52c0c614c4ee3b63d58ccda60714b38b00a2c0ca35564a428fe8cc2ce8d727c5'
    assert protocol['scorer_sha256']=='64c67b6547c77f4823b487493ed0703efbd3f04d7308019e875d145505695f2f'
    training = read(run/'training.json')
    ev = read(run/'evaluation.json')
    status = read(run/'status.json')
    assert status['status']=='completed' and status['completed_updates']==20000
    assert training['posterior_updates']==0
    assert training['router_updates']==(0 if tag=='uniform' else 20000)
    assert training['contrastive_likelihoods']==20000*2000*h*16001
    assert (meta['seed'],meta['horizon'],meta['estimator'])==(seed,h,'spce')
    assert init['inherited_checkpoints']==0 and init['objective']=='terminal_spce_only'
    assert cfg['mixing']==init['mixing']==tag
    assert cfg['expert_seeds']==init['expert_seeds']==[202611088101+i+1000*(seed-101) for i in range(4)]
    assert cfg['contrasts']==16000 and cfg['validation_spce_contrasts']==1000000
    assert cfg['stop_at_time_limit'] is False and ev['protocol']==protocol
    if tag!='uniform':
        assert meta['parameters']['router']==513
        assert init['dispatch']==('learned' if tag in ('dispatch','full') else 'uniform')
        assert init['combine']==('learned' if tag in ('combine','full') else 'uniform')
    else:
        assert meta['parameters']['router']==0
    for u in cfg['validation_updates']:
        val = read(run/f'validation-{u}.json')
        assert val['contrasts']==1000000 and val['cases']==128
    scores = np.load(run/'canonical_curves.npy',allow_pickle=False)
    assert scores.shape==(2000,h) and np.isfinite(scores).all()
    assert abs(scores[:,-1].mean()-ev['eig'])<1e-9
    digest = hashlib.sha256((run/'checkpoint.pt').read_bytes()).hexdigest()

    out = dict(path=str(run), checkpoint=digest, terminal=stats(scores[:,-1]),
               preparation_s=meta['prior_allocation_seconds']+meta['setup_seconds'],
               training_s=training['seconds'], peak_gpu_bytes=training['peak_gpu_bytes'],
               gpu=meta['gpu'], batch16_episodes_s=2000/ev['rollout_seconds'],
               scoring_s=ev['scoring_seconds'], parameters=meta['parameters'])
    ctl = run/'inference_controls.json'
    if not ctl.is_file():
        raise FileNotFoundError(ctl)
    with ctl.open() as file:
        x = json.load(file)
        assert x['protocol']==protocol and x['checkpoint_sha256']==digest and x['replay_error']<1e-9
        if tag!='uniform':
            for key in ('uniform','shuffled','e1','e2','e3','e4'):
                y = np.load(run/f'inference_{key}.npy',allow_pickle=False)
                assert y.shape==scores.shape and np.isfinite(y).all()
                assert abs(y[:,-1].mean()-x['arms'][key]['eig'])<1e-9
        out['controls']=x
    out.update(job=job,reused=reuse,score_vector_sha256=hashlib.sha256((run/'canonical_curves.npy').read_bytes()).hexdigest())
    return scores[:,-1],out


def summarize(h,final):
    pairs=[('full','uniform'),('full','dispatch'),('full','combine'),
           ('dispatch','uniform'),('combine','uniform')]
    rows={}
    vectors={}
    for seed in seeds:
        arms,values,gaps={},{},{}
        for tag in modes:
            cell,_=source(h,seed,tag)
            if not (cell/'full-run').is_file():
                continue
            run=Path((cell/'full-run').read_text().strip())
            if not (run/'inference_controls.json').is_file():
                continue
            try:
                values[tag],arms[tag]=verify(h,seed,tag)
            except json.JSONDecodeError:
                if final:
                    raise
                continue
        for a,b in pairs:
            if a in values and b in values:
                key=a+'_minus_'+b
                values[key]=values[a]-values[b]
                gaps[key]=stats(values[key])
        rows[seed]=dict(arms=arms,paired=gaps)
        vectors[seed]=values
    complete=all(len(row['arms'])==4 for row in rows.values())
    aggregate={}
    if complete:
        for key in vectors[101]:
            m=np.stack([vectors[s][key] for s in seeds])
            aggregate[key]=dict(**stats(m.mean(0)),seed_se=float(m.mean(1).std(ddof=1)/np.sqrt(5)),
                                per_seed=m.mean(1).tolist())
    proto=read(study.parent/'history/summary.json')[str(h)]['k16']['protocol']
    tmp=study/f'summary_T{h}.tmp'
    tmp.write_text(json.dumps(dict(protocol=proto,complete=complete,seeds=rows,aggregate=aggregate),
                              indent=2,allow_nan=False))
    tmp.replace(study/f'summary_T{h}.json')
    print('verified',h,sum(len(row['arms']) for row in rows.values()),'of 20')
    return complete


if __name__=='__main__':
    with (study/'collect.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if sys.argv[1]=='--final':
            complete=[summarize(h,True) for h in (15,30)]
            assert all(complete), 'incomplete comparison'
        elif sys.argv[1]=='--refresh':
            for h in (15,30):
                summarize(h,False)
        else:
            h,seed,tag=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
            assert h in (15,30) and seed in seeds and tag in modes
            print(verify(h,seed,tag)[1]['terminal'])
            summarize(h,False)

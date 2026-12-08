"""Read only completed artifacts; verify bank identity, matched cases and charged allocations."""
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

q=Path.home()/'prior_optimized_queries_1203'
dest=q/'results'
dest.mkdir(exist_ok=True)
previous=json.loads((Path.home()/'objective_power_grid/reports/v6_channel_coordination_seed101_20261201/RECEIPTS.json').read_text())
refs=previous['comparison_with_archives']
def read(p):
    return json.loads(p.read_text())
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def stats(x):
    return dict(mean=float(x.mean()),mcse=float(x.std(ddof=1)/np.sqrt(len(x))))
def sacct(job):
    names='JobID,State,ExitCode,ElapsedRaw,TotalCPU,AllocCPUS,AllocTRES,MaxRSS,NodeList,TRESUsageInAve'
    rows=subprocess.check_output(['sacct','-nP','-j',job,'-o',names],text=True)
    return [dict(zip(names.split(','),x.split('|'))) for x in rows.splitlines() if x.strip()]
out=dict(source_base=previous['commit'],source_hashes=(q/'source.sha256').read_text(),evaluation_hashes=(q/'evaluation.sha256').read_text(),cells={},external_references=refs,paired={})
bank,uniforms,scorer=[row.split()[0] for row in out['evaluation_hashes'].splitlines()]
goals={15:11.16676,30:13.68697}
fig,axes=plt.subplots(2,2,figsize=(10,6.8),sharex='col',constrained_layout=True)
raw=[]
uniform_phase=[]
for i in range(4):
    h=15 if i<2 else 30
    name='V6-Uniform' if i%2 else 'V6'
    job=(q/'batched'/f'job-full-{i}').read_text().strip().split(';')[0]+f'_{i}'
    alloc=sacct(job)
    assert alloc[0]['State']=='COMPLETED' and alloc[0]['ExitCode']=='0:0',alloc[0]
    folder=Path((q/'batched'/f'full-{i}').read_text().strip())
    st,ev,tr,m=[read(folder/(key+'.json')) for key in ('status','evaluation','training','manifest')]
    assert st['status']=='completed' and st['completed_updates']==tr['design_updates']==tr['posterior_updates']==20000
    assert m['horizon']==h and m['method']==('moe-sboed-uniform' if i%2 else 'moe-sboed') and m['seed']==101 and m['estimator']=='spce' and m['dtype']=='float64'
    assert tr['episodes']==40000000 and tr['observations']==40000000*h
    assert tr['router_updates']==(0 if i%2 else 6000)
    assert tr['contrastive_likelihoods']==40000000*h*2001
    protocol=ev['protocol']
    assert (protocol['bank_sha256'],protocol['uniforms_sha256'],protocol['scorer_sha256'])==(bank,uniforms,scorer)
    assert protocol['cases']==2000 and protocol['contrasts']==1000000
    assert protocol['view_sha256']==(bank if h==30 else 'f50a64e4c16211856e1c2cd5140d4739548b06820a029d04800d41bc15cd3b63')
    assert sha(folder/'config.yaml')==sha(q/'src/configs/moe_sboed/v6/prior_optimized_queries.yaml')
    x=np.load(folder/'canonical_curves.npy',allow_pickle=False)
    assert x.dtype==np.float64 and x.shape==(2000,h) and np.isfinite(x).all()
    raw.append(x[:,-1])
    prior=Path((Path.home()/'probe_coordinates_balanced_stages_1202'/'batched'/f'full-{i}').read_text().strip())
    prior_eval=read(prior/'evaluation.json')
    assert prior_eval['protocol']==protocol
    prior_scores=np.load(prior/'canonical_curves.npy',allow_pickle=False)
    assert prior_scores.shape==x.shape
    repair_diff=stats(x[:,-1]-prior_scores[:,-1])
    out.setdefault('paired_repair_minus_previous',{})[i]=repair_diff

    estimate=stats(x[:,-1])
    assert abs(estimate['mean']-ev['eig'])<1e-10 and abs(estimate['mcse']-ev['mcse'])<1e-10
    artifacts=np.load(folder/'gates_and_response_rms.npy',allow_pickle=False)
    assert artifacts.shape==(2000,h,8) and np.isfinite(artifacts).all()
    g=artifacts[:,:,:4]
    np.testing.assert_allclose(g.sum(-1),1,rtol=1e-12)
    assert np.min(g)>0 and (i%2==0 or np.all(g==.25))
    assert np.all(artifacts[:,-1,-1]==0)
    profiles=[]
    total=int(alloc[0]['ElapsedRaw'])
    for root in (q/'batched',):
        pid=(root/'profile.job').read_text().strip().split(';')[0]+f'_{i}'
        accounting=sacct(pid)
        total+=int(accounting[0]['ElapsedRaw'])
        profiles.append(dict(job=pid,accounting=accounting,profile=read(Path((root/f'profile-{i}').read_text().strip())/'profile.json')))
    assert total-int(alloc[0]['ElapsedRaw'])==m['prior_allocation_seconds'] and total<=14400
    rows=[json.loads(line) for line in (folder/'learning.jsonl').read_text().splitlines()]
    assert rows[-1]['update']==20000
    uniform_phase.append([(r['update'],r['spce_or_ba'],r['posterior_nll'],r['raw_gradient_norm']) for r in rows if r['update']<=14000])
    with (dest/f'training_T{h}_{name}.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['update','phase','training_sPCE','posterior_NLL','design_grad_norm_before_clip','seconds','true_particle_mass_above_99pct_fraction'])
        writer.writerows((r['update'],r['phase'],r['spce_or_ba'],r['posterior_nll'],r['raw_gradient_norm']['design'],r['seconds'],r['terminal_true_particle_mass_above_99pct_fraction']) for r in rows)
    with (dest/f'experts_T{h}_{name}.csv').open('w') as f:
        writer=csv.writer(f);writer.writerow(['design','expert','gate_mean','gate_sd_across_cases','response_rms_mean','response_rms_sd_across_cases'])
        for t in range(h):
            for k in range(4):
                v=artifacts[:,t,4+k]
                writer.writerow((t+1,k+1,g[:,t,k].mean(),g[:,t,k].std(ddof=1),v.mean(),v.std(ddof=1)))
    idx=i//2
    steps=[r['update'] for r in rows]
    for axis,key in zip(axes[:,idx],('spce_or_ba','posterior_nll')):
        value=np.array([r[key] for r in rows])
        smooth=np.convolve(value,np.ones(12)/12,mode='valid')
        axis.plot(steps[11:],smooth,label=name,color=('#176c88','#d07336')[i%2],linestyle=('-','--')[i%2],lw=1.4)
    axes[0,idx].set_title(f'T = {h}')
    out['cells'][i]=dict(name=name,horizon=h,job=job,folder=str(folder),allocation=alloc,profiles=profiles,
        charged_seconds=total,manifest=m,training=tr,evaluation=ev,status=st,score_vector_sha256=hashlib.sha256(raw[-1].tobytes()).hexdigest(),
        checkpoint_sha256=sha(folder/'checkpoint.pt'),gate_mean=g.mean((0,1)).tolist(),gate_sd=g.std((0,1)).tolist(),
        response_rms_mean=artifacts[:,:,4:].mean((0,1)).tolist(),target_gap=ev['eig']-goals[h],
        relative_to_vsoed_percent=100*(ev['eig']/refs[str(h)]['vsOED']['eig']-1),
        logged_updates=len(rows),logged_design_clipped=sum(r['raw_gradient_norm']['design']>100 for r in rows),
        maximum_logged_gradient_norm=max(r['raw_gradient_norm']['design'] for r in rows),
        validation={u:read(folder/f'validation-{u}.json') for u in (1000,6000,14000,20000)})
for h,i in [(15,0),(30,2)]:
    out.setdefault('phase_A_checks',{})[h]=dict(logged_updates=len(uniform_phase[i]),bit_identical_logged_objectives_and_norms=(uniform_phase[i]==uniform_phase[i+1]))
    delta=stats(raw[i]-raw[i+1])
    delta['interval95']=[delta['mean']-1.96*delta['mcse'],delta['mean']+1.96*delta['mcse']]
    out['paired'][h]=delta
random_archive=q/'random_T30.npy'
assert sha(random_archive)==refs['30']['Random']['score_vector_sha256']
random_scores=np.load(random_archive,allow_pickle=False)
assert random_scores.shape==raw[3].shape==(2000,)
out['uniform_minus_random_T30']=stats(raw[3]-random_scores)
out['learned_minus_13_T30']=float(raw[2].mean()-13.)
axes[0,0].set_ylabel('Training terminal sPCE (nats)')
axes[1,0].set_ylabel('Posterior negative log density')
for ax in axes.flat:
    ax.grid(axis='y',alpha=.2)
    ax.axvline(14000,lw=.8,color='0.4',alpha=.7)
for ax in axes[-1]: ax.set_xlabel('Design updates')
axes[0,0].legend()
fig.suptitle('Seed 101 training trajectories · 12 logged points per moving average')
fig.savefig(dest/'training_curves.png',dpi=170)
(dest/'RECEIPTS.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

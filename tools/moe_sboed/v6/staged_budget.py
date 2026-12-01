"""Release only matched pairs whose measured complete schedules fit the lock."""
import argparse,json,math,subprocess,time
from pathlib import Path

def cmd(*args):
    return subprocess.check_output(args,text=True).strip()

def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('profile_job')
    a=p.parse_args();d=a.run;rows={};ids=[]
    # Use an exclusive decision receipt to prevent duplicate array releases.
    with (d/'release.lock').open('x') as f:f.write(a.profile_job+'\n')
    for i in range(8):
        try:
            folder=Path((d/f'profile-{i}').read_text().strip())
            rec=json.loads((folder/'profile.json').read_text())
            raw=cmd('sacct','-X','-n','-P','-j',f'{a.profile_job}_{i}','-o','State,ElapsedRaw').splitlines()
            used=next(int(line.split('|')[1]) for line in raw if line.startswith('COMPLETED|'))
            projected=float(rec['projected_seconds'])
            assert math.isfinite(projected) and projected>0
            (d/f'charged-{i}').write_text(str(used)+'\n')
            rows[i]=dict(profile=folder.as_posix(),projected_training_seconds=projected,prior_seconds=used,
                         upper_budget_seconds=14400,eligible=projected+used+600<=14400)
        except (OSError,ValueError,KeyError,StopIteration,AssertionError,subprocess.CalledProcessError) as exc:
            rows[i]=dict(eligible=False,reason='missing or failed cost profile: '+str(exc))
    for i in (0,2,4,6):
        if all(rows[j]['eligible'] for j in (i,i+1)):ids.extend((i,i+1))
    ids_file=d/'budget_decision.json'
    ids_file.write_text(json.dumps(dict(cells=rows,released=ids),indent=2))
    jobs=[]
    if ids:
        # Per-cell wall clocks exclude their already consumed profile allocations.
        for i in ids:
            left=14400-rows[i]['prior_seconds']
            job=cmd('sbatch','--parsable','--array='+str(i),'--time='+str(left//60),
                    '-o',str(d/'full-%A_%a.log'),'scripts/slurm/staged_information.sbatch','full',str(d))
            (d/f'job-full-{i}').write_text(job+'\n')
            jobs.append(job.split(';')[0])
    dep=['--dependency=afterany:'+':'.join(jobs)] if jobs else []
    report=cmd('sbatch','--parsable',*dep,'-o',str(d/'study-report-%j.log'),'scripts/slurm/staged_report.sbatch',str(d))
    (d/'report.job').write_text(report+'\n')
if __name__=='__main__':main()

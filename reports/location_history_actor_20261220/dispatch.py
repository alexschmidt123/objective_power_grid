"""Submit each fresh seed once, waiting only on the cluster submission quota."""
import fcntl,subprocess,time
from pathlib import Path
study=Path(__file__).resolve().parent
root=study.parents[1]
with (study/'dispatch.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for seed in range(101,106):
        for h in (30,15):
            key='T%d_seed%d'%(h,seed)
            dest=study/(key+'.job')
            if dest.exists() or (study/key).exists():continue
            for attempt in range(1800):
                p=subprocess.run(['sbatch','--parsable','scripts/slurm/history_actor_8k.sbatch',str(h),str(seed)],
                                 cwd=root,capture_output=True,text=True)
                if p.returncode==0:
                    job=p.stdout.strip().split(';')[0]
                    if not job.isdigit():raise RuntimeError(p.stdout)
                    with dest.open('x') as f:f.write(job+'\n')
                    print(key,job,flush=True)
                    break
                if 'QOSMaxSubmitJobPerUserLimit' not in p.stderr:raise RuntimeError(p.stderr)
                time.sleep(45)
            else:raise TimeoutError(key)

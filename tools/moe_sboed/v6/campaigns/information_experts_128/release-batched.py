"""Submit a production cell once its measurement fits the authorized allocation."""
import fcntl
import json
import math
from pathlib import Path
import subprocess

root=Path(__file__).resolve().parent
q=root/'batched'
def output(*args):
    return subprocess.check_output(args,text=True,cwd=root/'src').strip()

with (q/'release.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    job=(q/'profile.job').read_text().strip().split(';')[0]
    for i in range(4):
        dest=q/f'job-full-{i}'
        if dest.exists():
            print(i,'production',dest.read_text().strip())
            continue
        ident=f'{job}_{i}'
        rows=output('sacct','-XnP','-j',ident,'-o','JobID,State,ElapsedRaw').splitlines()
        record=next((r.split('|') for r in rows if r.startswith(ident+'|')),None)
        if not record or record[1]!='COMPLETED':
            print(i,record)
            continue
        original=(root/'profile.job').read_text().strip().split(';')[0]+f'_{i}'
        prev=output('sacct','-XnP','-j',original,'-o','JobID,State,ElapsedRaw')
        first=next(r.split('|') for r in prev.splitlines() if r.startswith(original+'|'))
        cost=int(record[2])+int(first[2])
        profile=json.loads((Path((q/f'profile-{i}').read_text().strip())/'profile.json').read_text())
        sec=profile['projected_seconds']
        print(i,'profile seconds',cost,'training estimate',round(sec,1))
        if not math.isfinite(sec) or sec<=0 or sec+600+cost>14400:
            continue
        (q/f'charged-{i}').write_text(str(cost)+'\n')
        new=output('sbatch','--parsable',f'--array={i}',f'--time={(14400-cost)//60}',
                   '--output='+str(q/'full-%A_%a.log'),'scripts/slurm/information_experts.sbatch','full',str(q))
        with dest.open('x') as f:
            f.write(new+'\n')
        print(i,'submitted',new)

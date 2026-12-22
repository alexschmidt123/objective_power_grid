"""One Slurm allocation per horizon and seed. Persist submission receipts immediately."""
import fcntl
import getpass
from pathlib import Path
import subprocess
import sys

study=Path(__file__).resolve().parent
root=study.parents[2]
script='scripts/slurm/location_normalized_history.sbatch'
plan=[(h,s) for s in range(101,106) for h in (30,15)]


def submit(receipt, *args):
    if receipt.exists():
        jid=receipt.read_text().strip()
    else:
        result=subprocess.check_output(['sbatch','--parsable',*args],cwd=root,text=True)
        jid=result.strip().split(';')[0]
        if not jid.isdigit():
            raise RuntimeError(result)
        with receipt.open('x') as out:
            out.write(jid+'\n')
    assert jid.isdigit()
    print(receipt.name, jid, flush=True)
    return jid


assert sys.argv[1:] in (['--check'],['--submit'])
with (study/'submit.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    for path in ('inputs.sha256','launch.sha256'):
        subprocess.run(['sha256sum','--quiet','-c',str(study/path)],cwd=root,check=True)
    checks=(study/'test-51288675.log').read_text().splitlines()
    passed={tuple(line.split()[1:4]) for line in checks if line.startswith('PASS ')}
    assert passed=={(str(s),str(h),m) for h,s in plan for m in ('full','dispatch','combine','uniform')}
    assert sum('Exit status: 0' in line for line in checks)==5
    subprocess.run([sys.executable,str(study/'collect.py'),'--refresh'],cwd=root,check=True)
    if sys.argv[1]=='--check':
        print('PASS plan',len(plan),'allocations')
        sys.exit()
    jobs=[]
    for h,seed in plan:
        key=f'T{h}_seed{seed}'
        receipt=study/(key+'.job')
        if (study/key).exists() and not receipt.exists():
            raise RuntimeError('Missing receipt for existing allocation '+key)
        jobs.append(submit(receipt,'-J','nh-'+key,script,str(h),str(seed)))
    assert len(set(jobs))==10
    # Include the two uniform runs that were still scheduled at preparation time.
    active=subprocess.check_output(['squeue','-h','-u',getpass.getuser(),'-o','%i'],text=True)
    pending=[j for j in ('51277506','51277509') if j in active.splitlines()]
    submit(study/'finalize.job','--dependency=afterany:'+':'.join(jobs+pending),str(study/'finalize.sbatch'))

"""Submit approved pairs using only costs and exit status, never pilot scores."""
import argparse
import json
import subprocess
from pathlib import Path


def command(*args):
    return subprocess.check_output(args,text=True).strip()


def receipt(folder, key):
    return json.loads((Path((folder/key).read_text().strip())/'results.json').read_text())


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('folder',type=Path)
    ap.add_argument('--record-only',action='store_true')
    args=ap.parse_args()
    folder=args.folder
    with (folder/'production-planning.lock').open('x') as f: f.write('started\n')
    costs={}; eligible=[]
    for i in range(8):
        costs[i]=dict(status='pilot_missing')
        try:
            elapsed=0
            for phase in ('profile','vector-profile'):
                profile=receipt(folder,f'{phase}-{i}')
                if profile['status']!='cost_pilot': raise ValueError('Pilot incomplete')
                job=(folder/(phase+'.job')).read_text().strip().split(';')[0]
                usage=command('sacct','-X','-n','-P','-j',f'{job}_{i}','-o','State,ElapsedRaw').splitlines()
                elapsed+=max([int(x.split('|')[1]) for x in usage if x.startswith('COMPLETED|')]
                             or [int(profile['allocation_scope_seconds'])+30])
            estimate=profile['projected_training_seconds']
            (folder/f'charged-{i}').write_text(str(elapsed)+'\n')
            costs[i]=dict(status='profiled',estimated_training_seconds=estimate,pilot_allocation_seconds=elapsed,
                          estimated_total_seconds=estimate+elapsed+600,cap_seconds=14400)
        except (OSError,ValueError,IndexError) as exc:
            costs[i]['error']=str(exc)
    for i in (0,2,4,6):
        pair=(i,i+1)
        fit=all(costs[j]['status']=='profiled' and costs[j]['estimated_total_seconds']<=14400 for j in pair)
        for j in pair:
            costs[j]['production']='eligible' if fit else 'paired_budget_or_profile_gate'
        if fit: eligible.extend(pair)
    (folder/'cost_decision.json').write_text(json.dumps(costs,indent=2)+'\n')
    if args.record_only:
        return
    args=['sbatch','--parsable']
    if eligible:
        job=command(*args,'--array='+','.join(map(str,eligible))+'%4',
                    '--output='+str(folder/'full-%A_%a.log'),
                    'scripts/slurm/independent_information.sbatch','full',str(folder)).split(';')[0]
        (folder/'full.job').write_text(job+'\n')
        args+=['--dependency=afterany:'+job]
    job=command(*args,'--output='+str(folder/'report-%j.log'),
                'scripts/slurm/independent_information_report.sbatch',str(folder))
    (folder/'report.job').write_text(job+'\n')


if __name__=='__main__':
    main()

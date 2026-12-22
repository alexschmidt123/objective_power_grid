"""Build only in an empty Slurm scratch directory, preserving the archived runtime."""
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

root,seed = Path(sys.argv[1]),int(sys.argv[2])
assert seed in (101,102,103,104,105)
parent = root/'reports/location_soft_moe_20261221/expert_gate'
subprocess.run([sys.executable,str(parent/'prepare.py'),str(root)],check=True)
for name in ('src/research/v6_retirement.py','configs/moe_sboed/v6/retired_no_restart.json'):
    if Path(name).exists():
        assert (root/name).read_bytes()==Path(name).read_bytes()
    else:
        shutil.copyfile(root/name,name)

for name in ('src/research/moe_sboed/v6/key_gradient.py','tools/moe_sboed/v6/key_gradient.py'):
    assert not Path(name).exists()
    shutil.copyfile(root/name,name)

cfgdir = Path('configs/moe_sboed/v6')
for tag in ('detached','adaptive','uniform'):
    template = 'soft_moe_uniform_history_16k' if tag=='uniform' else 'expert_gate_adaptive_16k'
    v = yaml.safe_load((cfgdir/(template+'.yaml')).read_text())
    assert v['seed']==101 and v['expert_seeds']==[202611088101+i for i in range(4)]
    v.update(seed=seed,expert_seeds=[i+1000*(seed-101) for i in v['expert_seeds']])
    if tag=='detached':
        v['key_gradient']='stop'
    with (cfgdir/f'key_{tag}_16k.yaml').open('x') as f:
        yaml.safe_dump(v,f,sort_keys=False)

entry=Path('run.sh')
old='            if [[ "$arg" == "--expert-gate" ]]; then'
assert entry.read_text().count(old)==1
entry.write_text(entry.read_text().replace(old,'''            if [[ "$arg" == "--key-gradient" ]]; then
                exec python3 -m tools.moe_sboed.v6.key_gradient "${_scope_args[@]}"
            fi
'''+old))
ctl=Path('gate_controls.py').read_text()
old='from src.research.moe_sboed.v6.expert_gate import LocationExpertGate as LocationSoftMoE'
assert ctl.count(old)==1
ctl=ctl.replace(old,'from src.research.moe_sboed.v6.key_gradient import location_policy as LocationSoftMoE')
compile(ctl,'gate_controls.py','exec')
Path('gate_controls.py').write_text(ctl)

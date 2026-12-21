"""Prepare an isolated runtime, retaining the archived location scorer and updater."""
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

root = Path(sys.argv[1])
history = root/'reports/location_soft_moe_20261221/history'
subprocess.run([sys.executable, str(history/'prepare.py'), str(root), '101', '16'], check=True)
for name in ('src/research/moe_sboed/v6/expert_gate.py', 'tools/moe_sboed/v6/expert_gate.py'):
    assert not Path(name).exists()
    shutil.copyfile(root/name, name)

base = yaml.safe_load(Path('configs/moe_sboed/v6/soft_moe_history_16k.yaml').read_text())
for mode in ('stage', 'adaptive'):
    dest = Path(f'configs/moe_sboed/v6/expert_gate_{mode}_16k.yaml')
    assert not dest.exists()
    cfg = yaml.safe_load((root/dest).read_text())
    assert cfg == dict(base,architecture='expert_response_gate',mixing=mode,
                       study_horizons=[30],calibration_seed=2601221,calibration_cases=512)
    shutil.copyfile(root/dest,dest)

entry = Path('run.sh')
src = entry.read_text()
marker = '            if [[ "$arg" == "--soft-moe" ]]; then'
assert src.count(marker)==1
entry.write_text(src.replace(marker, '''            if [[ "$arg" == "--expert-gate" ]]; then
                exec python3 -m tools.moe_sboed.v6.expert_gate "${_scope_args[@]}"
            fi
''' + marker))

# Extend the existing matched counterfactuals with a case-independent step mean.
ctl = Path('history_controls.py').read_text()
def change(old,new):
    global ctl
    assert ctl.count(old) == 1, old
    ctl = ctl.replace(old,new)

change('from src.research.moe_sboed.v6.history_soft_moe import LocationSoftMoE',
       'from src.research.moe_sboed.v6.expert_gate import LocationExpertGate as LocationSoftMoE')
change("    for arm in (() if net.uniform else ('uniform','shuffled','e1','e2','e3','e4')):", """
    started = tick()
    generator = torch.Generator(device='cuda').manual_seed(cfg['calibration_seed'])
    b = cfg['calibration_cases']
    cal = net.model.prior((b,),generator)
    noise_cal = torch.randn(b,h,1,device='cuda',dtype=cal.dtype,generator=generator)
    records = trajectory(net,cal,noise_cal)['records']
    net.fixed_weights = torch.stack([r['g'].mean(0) for r in records])
    report.update(calibration_s=tick()-started, calibration_cases=b,
                  calibration_seed=cfg['calibration_seed'],
                  step_means=net.fixed_weights.cpu().tolist())
    for arm in ('uniform','shuffled','step_mean','e1','e2','e3','e4'):""")
change("    (run / 'inference_controls.json').write_text(json.dumps(report, indent=2))",
       """    if cfg['mixing']=='stage':
        assert report['routing']['within_stage_sd'] < 1e-12
        assert abs(report['arms']['shuffled']['learned_minus_arm']) < 1e-9
    tmp = run / 'inference_controls.tmp'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False))
    tmp.replace(run/'inference_controls.json')""")
compile(ctl,'gate_controls.py','exec')
with Path('gate_controls.py').open('x') as f:
    f.write(ctl)

"""Prepare a separate, checksum-locked runtime. Never modify a saved experiment."""
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

root = Path(sys.argv[1])
pair = root/'reports/location_soft_moe_20261221/paired'
subprocess.run([sys.executable, str(pair/'prepare.py'), *sys.argv[1:]], check=True)
module = Path('src/research/moe_sboed/v6/history_soft_moe.py')
assert not module.exists()
shutil.copyfile(root/module, module)
k = int(sys.argv[3])
for tag in ('soft_moe', 'soft_moe_uniform'):
    old = Path(f'configs/moe_sboed/v6/{tag}_paired_{k}k.yaml')
    new = old.with_name(f'{tag}_history_{k}k.yaml')
    cfg = yaml.safe_load(old.read_text())
    assert cfg['architecture'] == 'location_soft_moe' and not new.exists()
    cfg['architecture'] = 'history_soft_moe'
    new.write_text(yaml.safe_dump(cfg, sort_keys=False))

entry = Path('tools/moe_sboed/v6/soft_moe.py')
control = Path('history_controls.py')
assert not control.exists()
shutil.copyfile(pair.parent/'controls.py', control)
for dest in (entry, control):
    src = dest.read_text()
    old = 'from src.research.moe_sboed.v6.soft_moe import LocationSoftMoE'
    assert src.count(old) == 1
    src = src.replace(old, old.replace('.soft_moe ', '.history_soft_moe '))
    if dest == entry:
        assert src.count('_paired_') == 2
        src = src.replace('_paired_', '_history_')
    compile(src, str(dest), 'exec')
    dest.write_text(src)

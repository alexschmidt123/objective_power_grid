"""Prepare a fresh comparison runtime for an 8k or 16k job."""
from pathlib import Path
import subprocess
import sys
import yaml

root = Path(sys.argv[1])
k = int(sys.argv[3])
assert k in (8,16) and int(sys.argv[2])==101
subprocess.run([sys.executable, str(root/'reports/location_soft_moe_20261221/k16/prepare.py'), *sys.argv[1:3]], check=True)
for mode in ('soft_moe','soft_moe_uniform'):
    base = Path(f'configs/moe_sboed/v6/{mode}_16k.yaml')
    active = base.with_name(f'{mode}_paired_{k}k.yaml')
    assert not active.exists()
    settings = yaml.safe_load(base.read_text())
    assert settings['contrasts']==16000 and settings['validation_spce_contrasts']==1000000
    settings['contrasts'] = k*1000
    active.write_text(yaml.safe_dump(settings, sort_keys=False))
    assert yaml.safe_load(active.read_text()) == settings
entry = Path('tools/moe_sboed/v6/soft_moe.py')
assert entry.read_text().count('_16k.yaml')==2
entry.write_text(entry.read_text().replace('_16k.yaml',f'_paired_{k}k.yaml'))

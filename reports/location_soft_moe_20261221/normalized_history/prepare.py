"""Prepare from the immutable history runtime, only in an empty job directory."""
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

root, seed = Path(sys.argv[1]).resolve(), int(sys.argv[2])
if seed not in range(101, 106) or any(Path.cwd().iterdir()):
    raise ValueError('Expected a fresh runtime directory and seed 101 to 105')
subprocess.run([sys.executable, str(root/'reports/location_soft_moe_20261221/history/prepare.py'),
                str(root), '101', '16'], check=True)
for item in ('src/research/moe_sboed/v6/normalized_history.py', 'tools/moe_sboed/v6/normalized_history.py',
             'src/research/v6_retirement.py', 'configs/moe_sboed/v6/retired_no_restart.json'):
    if Path(item).exists():
        assert Path(item).read_bytes() == (root/item).read_bytes()
    else:
        shutil.copyfile(root/item, item)

sys.path.insert(0, str(Path.cwd()))
from src.research.v6_retirement import check_training

cfg_dir = Path('configs/moe_sboed/v6')
base = yaml.safe_load((root/'configs/moe_sboed/v6/normalized_history_16k.yaml').read_text())
prior = yaml.safe_load((cfg_dir/'soft_moe_history_16k.yaml').read_text())
assert base == dict(prior, architecture='normalized_history_soft_moe')
for mode in ('full', 'dispatch', 'combine', 'uniform'):
    cfg = dict(base, mixing=mode, seed=seed,
               expert_seeds=[x+1000*(seed-101) for x in base['expert_seeds']])
    target = cfg_dir/f'normalized_history_{mode}_16k.yaml'
    check_training(target, cfg, ['--normalized-history'])
    with target.open('x') as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

entry = Path('run.sh')
marker = '            if [[ "$arg" == "--soft-moe" ]]; then'
assert entry.read_text().count(marker) == 1
entry.write_text(entry.read_text().replace(marker, '''            if [[ "$arg" == "--normalized-history" ]]; then
                exec python3 -m tools.moe_sboed.v6.normalized_history "${_scope_args[@]}"
            fi
''' + marker))

# Inference-only diagnostic hooks are separate from the training and deployment path.
control = Path('history_controls.py').read_text()
old = 'from src.research.moe_sboed.v6.history_soft_moe import LocationSoftMoE'
assert control.count(old) == 1
new = 'from src.research.moe_sboed.v6.normalized_history import NormalizedHistoryPolicy as LocationSoftMoE'
with Path('normalized_controls.py').open('x') as f:
    f.write(control.replace(old, new))

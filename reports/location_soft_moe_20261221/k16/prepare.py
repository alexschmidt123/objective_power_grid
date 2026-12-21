"""Build the 16k variant inside the empty, job-local 8k runtime."""
from pathlib import Path
import shutil
import subprocess
import sys
import yaml

root = Path(sys.argv[1])
parent = root/'reports/location_soft_moe_20261221'
subprocess.run([sys.executable, str(parent/'prepare.py'), *sys.argv[1:]], check=True)
kernel = Path('src/research/moe_sboed/v6/location_episode_contrasts.py')
assert not kernel.exists()
shutil.copyfile(root/kernel, kernel)
for mode in ('soft_moe', 'soft_moe_uniform'):
    old = Path(f'configs/moe_sboed/v6/{mode}_8k.yaml')
    new = old.with_name(f'{mode}_16k.yaml')
    assert not new.exists()
    cfg = yaml.safe_load(old.read_text())
    assert (cfg['contrasts'], cfg['validation_spce_contrasts']) == (8000,2000)
    cfg.update(contrasts=16000, validation_spce_contrasts=1000000, max_allocation_seconds=144000,
               stop_at_time_limit=False)
    assert yaml.safe_load((root/new).read_text()) == cfg
    shutil.copyfile(root/new, new)
entry = Path('tools/moe_sboed/v6/soft_moe.py')
assert entry.read_text().count('_8k.yaml')==2
entry.write_text(entry.read_text().replace('_8k.yaml','_16k.yaml'))
trainer = Path('tools/moe_sboed/v6/information_experts.py')
src = trainer.read_text()
point = "    return spce_design_scores(net, path, negatives)[0]"
assert src.count(point)==1
src = src.replace(point, """    if negatives.is_cuda:
        from src.research.moe_sboed.v6.location_episode_contrasts import terminal_score
        return terminal_score(net, path, negatives)
""" + point)
# Slurm enforces the allocation. Complete the update schedule regardless of
# the earlier four-hour reference. Preserve profile and setup accounting.
start = src.index("        if clock()-start+args.charged_seconds+longest+")
end = src.index("        tick=clock()", start)
assert "status='budget_stop'" in src[start:end]
src = src[:start] + src[end:]
assert "budget_stop" not in src
trainer.write_text(src)
for name in (entry,trainer,kernel):
    compile(name.read_text(),str(name),'exec')

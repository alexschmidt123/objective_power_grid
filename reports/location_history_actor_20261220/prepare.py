"""Prepare a checksum-locked job-local runtime. Never modify the source archive."""
import hashlib, shutil, sys, tarfile
from pathlib import Path
import yaml

root, seed = Path(sys.argv[1]), int(sys.argv[2])
assert 101 <= seed <= 105
archive = root/'reports/shared_features_8k_replication_20261216/source.tar.gz'
assert hashlib.sha256(archive.read_bytes()).hexdigest() == 'ae0c304f1b159b72ac03095b58d80de92c604d50f87bb64b016a6563c5be4794'
assert not list(Path.cwd().iterdir())
with tarfile.open(archive) as tar:
    for member in tar.getmembers():
        if member.name.startswith('/') or '..' in Path(member.name).parts or not (member.isfile() or member.isdir() or member.issym()):
            raise ValueError(member.name)
        if member.issym() and Path.cwd() not in (Path(member.name).parent/member.linkname).resolve().parents:
            raise ValueError(member.linkname)
    tar.extractall()
for name in ('tools/moe_sboed/v6/history_actor.py','configs/moe_sboed/v6/history_actor_8k.yaml'):
    shutil.copyfile(root/name,name)
p=Path(name)
cfg=yaml.safe_load(p.read_text())
cfg.update(seed=seed, expert_seeds=[s+1000*(seed-101) for s in cfg['expert_seeds']],
           auxiliary_seed=cfg['auxiliary_seed']+1000*(seed-101))
p.write_text(yaml.safe_dump(cfg,sort_keys=False))

def replace(path,before,after):
    p=Path(path)
    text=p.read_text()
    if text.count(before)!=1:
        raise RuntimeError((path,before))
    p.write_text(text.replace(before,after))

old='            if [[ "$arg" == "--native-collaborative" ]]; then'
replace("run.sh",old,'''            if [[ "$arg" == "--history-actor" ]]; then
                exec python3 -m tools.moe_sboed.v6.history_actor "${_scope_args[@]}"
            fi
'''+old)
# The locked trainer has a separate likelihood-ratio update. Our actor stays on
# the trajectory graph through every observation and is stepped exactly once.
trainer='tools/moe_sboed/v6/information_experts.py'
replace(trainer,"if cfg.get('architecture') == 'collaborative_soft_v6':",
        "if cfg.get('architecture') in ('collaborative_soft_v6','history_actor_v6'):")
replace(trainer,"net.router.requires_grad_(False)\n        path=trajectory",
        "net.router.requires_grad_(routed and cfg.get('actor_gradient') == 'pathwise_terminal_spce')\n        path=trajectory")
replace(trainer,"if routed:\n            sampled=",
        "if routed and cfg.get('actor_gradient') != 'pathwise_terminal_spce':\n            sampled=")
replace(trainer,"(-design_objective.sum()/batch).backward()", """if log_saturation and cfg.get('architecture') == 'history_actor_v6':
            gates=torch.stack([r['g'].detach() for r in path['records']],1)
            if u==1 and not torch.equal(gates,torch.full_like(gates,.25)):
                raise RuntimeError('Initial policy must be exactly uniform')
            if i==0:
                routing_metrics=torch.zeros(3,device=device,dtype=gates.dtype)
            routing_metrics+=torch.stack((gates.amax(-1).mean(),gates.std(0,unbiased=False).mean(),
                                        (gates.amax(-1)>.99).double().mean()))*(n/batch)
        (-design_objective.sum()/batch).backward()""")
replace(trainer,"row['terminal_true_particle_mass_above_99pct_fraction'] = saturated / batch",
        """row['terminal_true_particle_mass_above_99pct_fraction'] = saturated / batch
        if cfg.get('architecture') == 'history_actor_v6':
            row['max_weight_mean'],row['within_stage_sd'],row['dominant_fraction']=routing_metrics.tolist()
            if not norms['router']>0:
                raise RuntimeError('No pathwise actor gradient')""")

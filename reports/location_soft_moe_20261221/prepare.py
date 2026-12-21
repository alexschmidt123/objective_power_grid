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
for path in ('src/research/moe_sboed/v6/soft_moe.py', 'tools/moe_sboed/v6/soft_moe.py',
             'tools/moe_sboed/v6/soft_moe_update.py'):
    assert not Path(path).exists()
    shutil.copyfile(root/path, path)
for tag in ('soft_moe', 'soft_moe_uniform'):
    p = Path(f'configs/moe_sboed/v6/{tag}_8k.yaml')
    assert not p.exists()
    cfg = yaml.safe_load((root/p).read_text())
    assert seed == cfg['seed'] == 101
    shutil.copyfile(root/p, p)
def replace(path,before,after):
    p=Path(path)
    text=p.read_text()
    if text.count(before)!=1:
        raise RuntimeError((path,before))
    p.write_text(text.replace(before,after))

old='            if [[ "$arg" == "--native-collaborative" ]]; then'
replace("run.sh",old,'''            if [[ "$arg" == "--soft-moe" ]]; then
                exec python3 -m tools.moe_sboed.v6.soft_moe "${_scope_args[@]}"
            fi
'''+old)
# Reuse the locked likelihood, profile, resource guard and canonical scorer.
# Substitute the entire update function so no historical actor credit or
# posterior/auxiliary optimizer can run in this job-local copy.
trainer='tools/moe_sboed/v6/information_experts.py'
replace(trainer, "groups = dict(design=net.design_parameters(), posterior=list(net.belief.parameters()))",
        "groups = dict(design=net.design_parameters())")
text = Path(trainer).read_text()
replace(trainer, text[text.index('def update(net,cfg,opts,u,mode,device,micro):'):text.index('def clock():')],
        "from tools.moe_sboed.v6.soft_moe_update import update, development\n\n")
replace(trainer, 'posterior_updates=full', 'posterior_updates=0')
replace(trainer, "eps=route_noise(cfg['deployment_seed'],i,16,args.horizon,'cuda')", "eps=None")
# Check for mixed receipts when loading the independently timed profile.
replace(trainer, "    chunks=json.loads((Path(profile.read_text().strip())/'profile.json').read_text())['physical_chunks']",
        """    profile_dir=Path(profile.read_text().strip())
    assert (profile_dir/'config.yaml').read_bytes()==config.read_bytes()
    assert json.loads((profile_dir/'manifest.json').read_text())['horizon']==args.horizon
    chunks=json.loads((profile_dir/'profile.json').read_text())['physical_chunks']""")
compile(Path(trainer).read_text(), trainer, 'exec')

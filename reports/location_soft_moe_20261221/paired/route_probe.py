"""Frozen-location diagnostics on fresh draws, independent of the primary bank."""
import hashlib,json,sys
from pathlib import Path
import torch
import numpy as np
from src.research.moe_sboed.v6.soft_moe import LocationSoftMoE
from src.research.moe_sboed.v6.information_training import trajectory
from src.research.location_evaluation import contrast_scores
from tools.moe_sboed.v6.information_experts import configuration,new

study=Path(__file__).parent
primary=json.loads((study/'summary.json').read_text())
rng=np.random.default_rng(12212637)
n=512
truth,eps,bank=[torch.as_tensor(rng.standard_normal(shape),device='cuda',dtype=torch.float64) for shape in [(n,4),(n,30,1),(1000000,4)]]
def summary(v):
    return [float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]
@torch.inference_mode()
def run(h,k,mode):
    cell=primary[str(h)]['k'+str(k)]['arms'][mode]
    root=Path(cell['path'])
    cfg,base=configuration(root/'config.yaml')
    net,_=new(cfg,base,h,mode=='uniform','cuda',LocationSoftMoE)
    cp=root/'checkpoint.pt'
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==cell['checkpoint']
    net.load_state_dict(torch.load(cp,map_location='cuda',weights_only=True))
    net.eval()
    canonical=np.load(root/'canonical_curves.npy')
    logs=[json.loads(l) for l in (root/'learning.jsonl').read_text().splitlines()]
    result=dict(canonical=canonical.mean(0).tolist(), logs=[],fresh={},device=torch.cuda.get_device_name())
    for step in (1000,6000,14000,20000):
        block=[r for r in logs if r['update']<=step][-40:]
        result['logs'].append(dict(step=step,sat=np.mean([r['terminal_true_particle_mass_above_99pct_fraction'] for r in block]),
            router_norm=np.median([r['raw_gradient_norm'].get('router',0.) for r in block]),
            val=json.loads((root/f'validation-{step}.json').read_text())['terminal_spce']))
    for flag in ([mode] if mode=='uniform' else ['full','dispatch','combine','uniform']):
        net.router.mixing=flag
        path=trajectory(net,truth,eps[:,:h])
        if flag==mode:
            result['steps']=[]
            for t,r in enumerate(path['records']):
                x=path['tokens'][:, :t]
                # Evaluate the local change at the identical observed prefix.
                original=path['actions'][t]
                raw,_=net(x,force_uniform=True)
                fixed=net.model.feasible(raw,[])
                f=torch.stack(r['responses'],1)
                def sim(v):
                    z=torch.nn.functional.normalize(v,dim=-1)
                    return ((z@z.transpose(1,2)).sum((1,2))-4).mean().item()/12
                d=r['dispatch']
                result['steps'].append(dict(t=t+1,radius=original.norm(dim=-1).mean().item(),
                    spread=original.std(0).mean().item(),same_prefix_shift=(original-fixed).norm(dim=-1).mean().item(),
                    weights=r['g'].mean(0).tolist(),weight_sd=r['g'].std(0).mean().item(),
                    max_w=r['g'].amax(1).mean().item(),slot_cos=sim(r['slots']),response_cos=sim(f),
                    dispatch_tv=.5*(d-1/d.size(1)).abs().sum(1).mean().item(),
                    slot_tv=(d-d.mean(2,keepdim=True)).abs().sum(1).mean().item()*.5))
        # Use the frozen likelihood implementation in batches. No score draws enter the policy.
        vals=[]
        for i in range(0,n,16):
            small=dict(truth=truth[i:i+16],actions=[v[i:i+16] for v in path['actions']],
                       observations=[v[i:i+16] for v in path['observations']])
            vals.append(contrast_scores(net.model.benchmark,small,bank,16384,'cuda')[0].numpy())
        v=np.concatenate(vals)
        assert np.isfinite(v).all()
        if flag==mode:
            ref=v
        result['fresh'][flag]=dict(eig=summary(v[:,-1]),vs_primary=summary(v[:,-1]-ref[:,-1]),
                                     prefix=v.mean(0).tolist())
    return result
out={}
for h in [30,15]:
    for k in [16,8]:
        for m in ['full','uniform']:
            tag=f'T{h}_k{k}_{m}'
            out[tag]=run(h,k,m)
            print(tag,{f:r['eig'] for f,r in out[tag]['fresh'].items()},flush=True)
            (study/f'route_probe_{sys.argv[1]}.json').write_text(json.dumps(out,indent=2,allow_nan=False))

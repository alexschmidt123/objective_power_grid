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
rng=np.random.default_rng(12212638)
n=192
truth,eps,bank=[torch.as_tensor(rng.standard_normal(shape),device='cpu',dtype=torch.float64) for shape in [(n,4),(n,30,1),(1000000,4)]]
def summary(v):
    return [float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]
@torch.inference_mode()
def run(h,k,mode):
    cell=primary[str(h)]['k'+str(k)]['arms'][mode]
    root=Path(cell['path'])
    cfg,base=configuration(root/'config.yaml')
    net,_=new(cfg,base,h,mode=='uniform','cpu',LocationSoftMoE)
    cp=root/'checkpoint.pt'
    assert hashlib.sha256(cp.read_bytes()).hexdigest()==cell['checkpoint']
    net.load_state_dict(torch.load(cp,map_location='cpu',weights_only=True))
    net.eval()
    canonical=np.load(root/'canonical_curves.npy')
    logs=[json.loads(l) for l in (root/'learning.jsonl').read_text().splitlines()]
    result=dict(canonical=canonical.mean(0).tolist(), logs=[],fresh={},device="CPU")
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
        import ctypes
        func=ctypes.CDLL('./score.so').terminal
        buf=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        func.argtypes=[buf]*5+[ctypes.c_int]*3
        func.restype=None
        v=np.empty((n,1),dtype=np.float64)
        xx=torch.stack(path['actions'],1).contiguous().numpy()
        yy=torch.stack(path['observations'],1).contiguous().numpy()
        args=(truth.numpy(),bank.numpy(),xx,yy)
        func(*args,v,n,len(bank),h)
        # Independent frozen reference on two cases at the full width.
        check=dict(truth=truth[:2],actions=[x[:2] for x in path['actions']],
                   observations=[y[:2] for y in path['observations']])
        target=contrast_scores(net.model.benchmark,check,bank,16384,'cpu')[0].numpy()[:,-1]
        np.testing.assert_allclose(v[:2,-1],target,atol=1e-9,rtol=0)
        assert np.isfinite(v).all()
        if flag==mode:
            ref=v
        result['fresh'][flag]=dict(eig=summary(v[:,-1]),vs_primary=summary(v[:,-1]-ref[:,-1]))
    return result
out={}
for h in [30,15]:
    for k in [16,8]:
        for m in ['full','uniform']:
            tag=f'T{h}_k{k}_{m}'
            out[tag]=run(h,k,m)
            print(tag,{f:r['eig'] for f,r in out[tag]['fresh'].items()},flush=True)
            (study/f'cpu_probe_{sys.argv[1]}.json').write_text(json.dumps(out,indent=2,allow_nan=False))

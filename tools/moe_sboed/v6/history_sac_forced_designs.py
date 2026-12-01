"""Recover realized experimental designs from the archived first-64 gate intervention."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from src.research.engine import rollout
from src.research.benchmarks import LocationFinding
from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.pure_history_sac import policy_types
from tools.moe_sboed.v6.history_sac_study import verify,sha


@torch.inference_mode()
def measure(cell,bank):
    manifest=json.loads((cell/'results.json').read_text())
    cfg,base,_,arrays,protocol=verify(cell/'config.yaml',bank)
    if sha(cell/'actor.pt')!=manifest['checkpoint_sha256']:
        raise ValueError('Actor hash mismatch')
    h=cfg['horizon']
    device=torch.device('cuda')
    with torch.device(device):
        p=policy_types(cfg['version'])[0](h,False).eval()
        p.load_state_dict(torch.load(cell/'actor.pt',map_location=device,weights_only=True)['state'])
        b=LocationFinding(base)
        truth,noise,contrasts=[torch.as_tensor(v,device=device,dtype=torch.double)
                               for v in (arrays[0][:64],arrays[1][:64],arrays[2])]
        designs=[];errors=[]
        for forced in (False,True):
            p.native.uniform=forced
            paths=[];scores=[]
            for i in range(0,64,16):
                r=rollout(b,p,h,16,protocol['policy_rng_base']+i*97451,0,truth=truth[i:i+16],
                          noise=noise[i:i+16],method='rl_sboed')
                paths.append(torch.stack(r['actions'],1))
                curve,_=contrast_scores(b,r,contrasts,16384,device)
                scores.append(curve.numpy())
            archived=np.load(cell/('forced_uniform_first64.npy' if forced else 'canonical_curves.npy'))[:64]
            computed=np.concatenate(scores)
            diff=np.max(np.abs(archived-computed))
            errors.append(float(diff))
            if not np.allclose(archived,computed,atol=1e-9,rtol=0):
                raise ValueError(f'Frozen score replay mismatch: {diff}')
            designs.append(torch.cat(paths))
        displacement=(designs[0]-designs[1]).norm(dim=-1)
        means=displacement.mean(1)
        return dict(horizon=h,cases=64,archive_max_abs_error=errors,
                    mean_distance=means.mean().item(),case_mcse=means.std().item()/8,
                    rms_distance=displacement.square().mean().sqrt().item(),
                    p95_distance=displacement.quantile(.95).item(),
                    by_stage=displacement.mean(0).tolist(),distance_by_case=means.tolist())


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ('receipts','bank','output'):
        ap.add_argument(arg,type=Path)
    args=ap.parse_args()
    result={}
    for h in (15,30):
        cell=Path((args.receipts/f'full-{h}-moe-sboed').read_text().strip())
        result[h]=measure(cell,args.bank)
    args.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()

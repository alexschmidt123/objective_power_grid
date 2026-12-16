"""Evaluate the trained checkpoint with fixed uniform weights and pair its case scores."""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from train import channel_bank, configuration, contrast_scores, new, trajectory
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft


def summary(scores):
    return [float(scores.mean()), float(scores.std(ddof=1) / np.sqrt(len(scores)))]


@torch.inference_mode()
def main(run, bank_dir, started):
    start = time.monotonic()
    ref = json.loads((run/'evaluation.json').read_text())
    status = json.loads((run/'status.json').read_text())
    manifest = json.loads((run/'manifest.json').read_text())
    h = manifest['horizon']
    assert status['status']=='completed' and status['completed_updates']==20000
    assert manifest['initialization']['inherited_checkpoints']==0
    cfg, base = configuration(run/'config.yaml')
    arrays, protocol = channel_bank(base,cfg,bank_dir,h)
    assert protocol == ref['protocol'] and (protocol['cases'],protocol['contrasts'])==(2000,1000000)
    truth,noise,bank = [torch.as_tensor(a,device='cuda',dtype=torch.float64) for a in arrays]
    net,_ = new(cfg,base,h,False,'cuda',CollaborativeSoft)
    cp = run/'checkpoint.pt'
    net.load_state_dict(torch.load(cp,map_location='cuda',weights_only=True),strict=True)
    net.eval().requires_grad_(False)
    net.phase='joint'
    curves=[]
    for i in range(0,len(truth),16):
        path=trajectory(net,truth[i:i+16],noise[i:i+16,:h],force_uniform=True)
        assert all((r['g']==.25).all() for r in path['records'])
        curves.append(contrast_scores(net.model.benchmark,path,bank,protocol['chunk'],'cuda')[0].numpy())
    fixed=np.concatenate(curves)
    learned=np.load(run/'canonical_curves.npy',allow_pickle=False)
    assert learned.shape==fixed.shape==(2000,h) and np.isfinite(fixed).all()
    np.testing.assert_allclose(summary(learned[:,-1]),[ref['eig'],ref['mcse']],rtol=0,atol=1e-10)
    with (run/'same_checkpoint_uniform_curves.npy').open('xb') as fp:
        np.save(fp,fixed,allow_pickle=False)
    total=time.time()-started
    result=dict(horizon=h,seed=cfg['seed'],checkpoint_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
                learned=summary(learned[:,-1]),uniform=summary(fixed[:,-1]),
                paired_learned_minus_uniform=summary(learned[:,-1]-fixed[:,-1]),protocol=protocol,
                gpu=torch.cuda.get_device_name(),uniform_evaluation_seconds=time.monotonic()-start,
                total_charged_seconds=total,runtime_label='over-4-hour' if total>14400 else 'within-4-hour')
    with (run/'paired_results.json').open('x') as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    main(Path(sys.argv[1]),Path(sys.argv[2]),float(sys.argv[3]))

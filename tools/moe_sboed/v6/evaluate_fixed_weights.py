"""Fixed-mixture deployment of both original shared-feature seed-101 checkpoints."""
import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from src.research.location_evaluation import contrast_scores
from src.research.moe_sboed.v6.collaborative_soft import CollaborativeSoft
from tools.moe_sboed.v6.information_experts import channel_bank, configuration, new, trajectory

MIXTURES = list(itertools.permutations((.4, .3, .2, .1)))
MIXTURES += [tuple(float(j == i) for j in range(4)) for i in range(4)]
MIXTURES += [(.25,) * 4]


class FixedMixture(CollaborativeSoft):
    """Use the existing all-expert feature and decoder path at every decision."""

    def step(self, state, history, t, eps=None, sigma=0., intervention=None, force_uniform=False):
        if self.training or intervention is not None:
            raise ValueError('Fixed-mixture evaluation requires a frozen policy and one intervention')
        return super().step(state, history, t, intervention=self.fixed_weights.expand_as, force_uniform=True)


def stats(values):
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values)))


@torch.inference_mode()
def evaluate(run, paired, bank_dir, output):
    reference = json.loads((paired/'result.json').read_text())
    h = reference['horizon']
    cfg, base = configuration(run/'config.yaml')
    cp = run/'checkpoint.pt'
    sha = hashlib.sha256(cp.read_bytes()).hexdigest()
    if sha != reference['checkpoint_sha256'] or cfg['seed'] != 101 or reference['seed'] != 101:
        raise ValueError('Checkpoint provenance mismatch')
    arrays, protocol = channel_bank(base, cfg, bank_dir, h)
    if protocol != reference['protocol'] or (protocol['cases'], protocol['contrasts']) != (2000,1000000):
        raise ValueError('Evaluation bank or protocol mismatch')
    device = 'cuda'
    truth, noise, bank = [torch.as_tensor(x,device=device,dtype=torch.float64) for x in arrays]
    with np.load(paired/'score_curves.npz') as saved:
        uniform = saved['uniform']
    assert uniform.shape == (2000,h)
    np.testing.assert_allclose(stats(uniform[:,-1]),reference['uniform'],rtol=0,atol=1e-12)
    net, _ = new(cfg,base,h,False,device,FixedMixture)
    net.load_state_dict(torch.load(cp,map_location=device,weights_only=True),strict=True)
    net.eval().requires_grad_(False)
    net.phase = 'joint'
    output.mkdir(exist_ok=False,parents=True)
    (output/'protocol.json').write_text(json.dumps(dict(checkpoint_sha256=sha,seed=101,protocol=protocol,
              device=torch.cuda.get_device_name(),weights_order=['E1','E2','E3','E4']),indent=2))
    # Publish the verified existing uniform control immediately.
    with (output/'results.csv').open('x',newline='') as fp:
        w = csv.writer(fp)
        w.writerow(['index','T','E1','E2','E3','E4','EIG','MCSE','minus_uniform','paired_MCSE','seconds','status'])
        for i in [28, *range(28)]:
            mix = MIXTURES[i]
            if i == 28:
                curves, seconds, status = uniform, 0., 'reused_same_checkpoint'
            else:
                net.fixed_weights = truth.new_tensor(mix)
                torch.cuda.synchronize()
                start = time.monotonic()
                batches = []
                for j in range(0,len(truth),16):
                    path = trajectory(net,truth[j:j+16],noise[j:j+16,:h])
                    gates = torch.stack([r['g'] for r in path['records']])
                    assert torch.equal(gates,net.fixed_weights.expand_as(gates))
                    batches.append(contrast_scores(net.model.benchmark,path,bank,protocol['chunk'],device)[0].numpy())
                curves = np.concatenate(batches)
                torch.cuda.synchronize()
                seconds, status = time.monotonic()-start,'completed'
            assert curves.shape == uniform.shape and np.isfinite(curves).all()
            np.save(output/f'curves_{i:02d}.npy',curves,allow_pickle=False)
            w.writerow([i,h,*mix,*stats(curves[:,-1]),*stats(curves[:,-1]-uniform[:,-1]),seconds,status])
            fp.flush()
            print(h,i,mix,stats(curves[:,-1]),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','paired','bank_dir','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    evaluate(args.run,args.paired,args.bank_dir,args.output)

"""Decompose affine head outputs and measure forced-uniform designs on archived histories."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import yaml

from src.research.benchmarks import LocationFinding
from src.research.policies import history_features
from src.research.native_rl_reference import native_history
from src.research.moe_sboed.v6.pure_history_sac import policy_types

NAMES=('actor','critic1','critic2')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rms(x):
    return x.double().square().mean().sqrt().item()


def head_terms(net,x,mask,action):
    context=[]
    hook=net.context.register_forward_hook(lambda module, inputs, value: context.append(value))
    try:
        output,gates,features,_=net.components(x,mask,action)
    finally:
        hook.remove()
    mixed=(features*gates[:,:,None]).sum(1)
    direct=F.linear(net.head_input(context[0],torch.zeros_like(mixed)),net.head.weight)
    expert=F.linear(mixed,net.head.weight)
    bias=net.head.bias.expand_as(output)
    torch.testing.assert_close(direct+expert+bias,output,atol=1e-5,rtol=1e-5)
    forced=net.head(net.head_input(context[0],features.mean(1)))
    return torch.stack([direct,expert,bias,output,forced]),gates


def summarize(a):
    # axis order: stage, path term, independent history, output channel
    direct,expert,bias,prediction,forced=a.unbind(1)
    return dict(context_rms=rms(direct),mixture_rms=rms(expert),bias_rms=rms(bias),
                output_rms=rms(prediction),routing_change_rms=rms(prediction-forced),
                context_within_step_rms=rms(direct-direct.mean(1,keepdim=True)),
                mixture_within_step_rms=rms(expert-expert.mean(1,keepdim=True)),
                path_cross_moment=(direct.double()*expert.double()).mean().item(),
                max_reconstruction_error=(prediction-direct-expert-bias).abs().max().item())


def design_change(raw,other,gen):
    # Common random numbers at the same history isolate the effect of the gate.
    mean,logsd=raw.chunk(2,-1)
    alt_mean,alt_logsd=other.chunk(2,-1)
    eps=torch.randn((16,*mean.shape),generator=gen)
    actions=4*(mean+logsd.clamp(-20,0).exp()*eps).tanh()
    forced=4*(alt_mean+alt_logsd.clamp(-20,0).exp()*eps).tanh()
    sampled=(forced-actions).norm(dim=-1)
    median=(4*(mean.tanh()-alt_mean.tanh())).norm(dim=-1)
    return dict(mean_sampled_design_shift=sampled.mean().item(),
                rms_sampled_design_shift=rms(sampled),
                p95_sampled_design_shift=torch.quantile(sampled,.95).item(),
                mean_median_design_shift=median.mean().item(),
                by_step_mean=sampled.mean((0,2)).tolist())


@torch.inference_mode()
def audit(cell,destination):
    manifest=json.loads((cell/'results.json').read_text())
    config=yaml.safe_load((cell/'config.yaml').read_text())
    h=manifest['horizon']
    version=config['version']
    if sha(cell/'actor.pt')!=manifest['checkpoint_sha256']:
        raise ValueError('Terminal actor hash differs from evaluation receipt')
    actor_cls,learner_cls=policy_types(version)
    policy=actor_cls(h,manifest['method'].endswith('-uniform')).eval()
    policy.load_state_dict(torch.load(cell/'actor.pt',map_location='cpu',weights_only=True)['state'])
    algo=learner_cls(policy,'cpu')
    saved=torch.load(cell/'critics.pt',map_location='cpu',weights_only=True)
    if len(saved)!=2:
        raise ValueError('Expected two trained critics')
    for q,state in zip(algo._qfs,saved):
        q.load_state_dict(state)
        q.eval()
    bench=LocationFinding({'location_finding':{'design_bounds':[-4,4]},'observation':{'noise_sigma':.5}})
    table={}
    with np.load(cell/'diagnostics.npz') as data:
        actions=torch.from_numpy(data['actions'])
        obs=torch.from_numpy(data['observations'])
        if actions.shape[:2]!=(h,128):
            raise ValueError('Expected the complete common-history held-out diagnostic')
        history_hash=hashlib.sha256(actions.numpy().tobytes()+obs.numpy().tobytes()).hexdigest()
        for name,net in zip(NAMES,[policy.native,*algo._qfs]):
            rows=[]
            for t in range(h):
                prefix=history_features(bench,list(actions[:t]),list(obs[:t]),actions.size(1),h)
                x,mask=native_history(prefix,h)
                a=actions[t].float()/4 if net.critic else None
                terms,g=head_terms(net,x,mask,a)
                torch.testing.assert_close(g,torch.from_numpy(data[name+'_gates'][t]),atol=1e-5,rtol=1e-5)
                rows.append(terms)
            all_terms=torch.stack(rows)
            if name=='actor':
                table['actor_location_logits']=summarize(all_terms[:,:,:,:2])
                table['actor_raw_log_std']=summarize(all_terms[:,:,:,2:])
                table['design_intervention']=design_change(all_terms[:,3],all_terms[:,4],torch.Generator().manual_seed(101694))
            else:
                table[name]=summarize(all_terms)
    result=dict(version=version,horizon=h,method=manifest['method'],histories=actions.size(1),
                history_sha256=history_hash,actor_sha256=sha(cell/'actor.pt'),critics_sha256=sha(cell/'critics.pt'),
                terms=table,stored_first64=manifest.get('forced_uniform_first64'),source=str(cell))
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('cell',type=Path)
    ap.add_argument('destination',type=Path)
    args=ap.parse_args()
    audit(args.cell,args.destination)


if __name__=='__main__':
    main()

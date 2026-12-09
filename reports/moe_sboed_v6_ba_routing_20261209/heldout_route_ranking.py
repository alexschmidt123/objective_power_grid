"""Fixed-checkpoint BA and sPCE ranking audit, conditional on pre-intervention histories."""
from pathlib import Path
import hashlib
import itertools
import json
import sys
import numpy as np
import torch
from tools.moe_sboed.v6.native_collaborative import build, settings, deployment_noise, rollout
from src.research.benchmarks import LocationFinding
from src.research.location_evaluation import contrast_scores

def audit():
    n, reps, horizon = 125, 16, 30
    torch.set_default_device('cuda')
    root = Path.home() / 'objective_power_grid/experiments'
    folder = Path((root/'v6_ba_critic_control_campaign_1209/full-2').read_text().strip())
    cfg = json.loads((folder/'config.json').read_text())
    bankfile = root/'_legacy_archive/temp_research_20261115/scratch_runs/moe_hec_v2_icml_20261109/evaluation/development_validation_bank.npz'
    assert hashlib.sha256(bankfile.read_bytes()).hexdigest() == json.loads((folder/'evaluation.json').read_text())['protocol']['bank_sha256']
    with np.load(bankfile) as raw:
        bank = torch.as_tensor(raw['contrasts'], dtype=torch.float64)
    model,_ = build(cfg,horizon,False)
    actor = model.actor_net
    actor.load_state_dict(torch.load(folder/'actor.pt',weights_only=True))
    actor.sigma = cfg['deployment_sigma']
    actor.eval()
    terminal = model.post_approx.poi_post_nets[29][0]
    terminal.load_state_dict(torch.load(folder/'posterior.pt',weights_only=True)[29]); terminal.eval()
    benchmark = LocationFinding(settings()[2])
    gen = torch.Generator(device='cuda').manual_seed(91744717)
    def normal(*shape):
        return torch.randn(shape,generator=gen,dtype=torch.float64)
    truth = normal(n,4)
    eps = deployment_noise(91744718,0,n,horizon,'cuda')
    ds,ys = rollout(model,truth,normal(n,horizon,1),eps)
    particles = normal(1048576,2,2)
    stages = np.tile(np.arange(15,20),25)
    pairs = list(itertools.combinations(range(4),2))
    posterior = []
    ess = []
    for i,t in enumerate(stages):
        logw = torch.zeros(len(particles),dtype=torch.float64)
        for j in range(t):
            diff = (particles-ds[i,j]).square().sum(-1)
            m = (.1+(1e-4+diff).reciprocal().sum(-1)).log()
            logw -= .5*((ys[i,j,0]-m)/benchmark.sigma).square()
        w = logw.softmax(0)
        posterior.append(particles[torch.multinomial(w,reps,replacement=True,generator=gen)].reshape(reps,4))
        ess.append(1/w.square().sum().item())
    truth = torch.stack(posterior)
    future_eps = deployment_noise(91744719,0,n*reps,horizon,'cuda').reshape(n,reps,horizon,3)
    future_noise = normal(n,reps,horizon,1)
    shift = np.zeros((2,n))
    outcomes = np.zeros((2,2,n,reps,2))
    for i,t in enumerate(stages):
        x = model.form_actor_input(t,ds[i:i+1,:t].float(),ys[i:i+1,:t].float())
        z = actor.encoder(x)
        f = torch.stack([e(z) for e in actor.experts],-2)
        native = [actor.action(x,s*eps[i:i+1,t].float()) for s in (1,-1)]
        forced = []
        for index in pairs[i%6]:
            g = torch.full((1,4),.2); g[0,index]=.4
            forced.append(-4+8*actor.decision((g.unsqueeze(-1)*f).flatten(-2)).sigmoid())
        for kind,actions in enumerate((native,forced)):
            shift[kind,i] = (actions[0]-actions[1]).norm().item()
            for b,action in enumerate(actions):
                d = ds[i:i+1].repeat(reps,1,1)
                y = ys[i:i+1].repeat(reps,1,1)
                for j in range(t,horizon):
                    if j==t:
                        d[:,j]=action
                    else:
                        xj=model.form_actor_input(j,d[:,:j].float(),y[:,:j].float())
                        d[:,j]=actor.action(xj,future_eps[i,:,j].float())
                    m,sd=model.prior.deterministic(truth[i],d[:,j])
                    y[:,j]=m+sd*future_noise[i,:,j]
                q=model.post_approx.log_poi_post(stage=29,params=truth[i].float(),ds_hist=d.float(),ys_hist=y.float())-model.prior.log_poi_prior(truth[i].float())
                path=dict(truth=truth[i],actions=d.unbind(1),observations=y.unbind(1))
                score=contrast_scores(benchmark,path,bank,16384,'cuda')[0][:,-1]
                outcomes[kind,b,i,:,0]=q.cpu().numpy()
                outcomes[kind,b,i,:,1]=score.numpy()
        if (i+1)%25==0: print('completed',i+1,flush=True)
    assert np.isfinite(outcomes).all()
    np.savez(Path(sys.argv[1])/'audit.npz',outcomes=outcomes,shift=shift,ess=ess,stages=stages)
    print('complete',flush=True)
with torch.inference_mode():
    audit()

import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from evaluate_fixed_weights import FixedMixture, MIXTURES
from evaluate_deterministic_routing import deterministic_path, CollaborativeSoft
from tools.moe_sboed.v6.information_experts import configuration,new,channel_bank,trajectory,route_noise
from src.research.location_evaluation import contrast_scores
r=Path(__file__).resolve().parent
b=Path(sys.argv[1])
with torch.inference_mode():
    for h in (15,30):
        ref=json.loads((r/f'paired{h}/result.json').read_text())
        cfg,base=configuration(r/f'run{h}/config.yaml')
        arrays,protocol=channel_bank(base,cfg,b,h)
        assert protocol==ref['protocol']
        th,noise,contrasts=[torch.as_tensor(x,device='cuda',dtype=torch.float64) for x in arrays]
        cp=r/f'run{h}/checkpoint.pt'
        assert hashlib.sha256(cp.read_bytes()).hexdigest()==ref['checkpoint_sha256']
        state=torch.load(cp,map_location='cuda',weights_only=True)
        for cls in (FixedMixture,CollaborativeSoft):
            net,_=new(cfg,base,h,False,'cuda',cls)
            net.load_state_dict(state);net.eval().requires_grad_(False);net.phase='joint'
            if cls is FixedMixture:
                net.fixed_weights=th.new_tensor(MIXTURES[-1])
                path=trajectory(net,th[:2],noise[:2,:h])
                refmode='uniform'
            else:
                dp=deterministic_path(net,th[:2],noise[:2,:h],.15)
                assert len(dp['actions'])==h
                path=trajectory(net,th[:2],noise[:2,:h],route_noise(cfg['deployment_seed'],0,2,h,'cuda'),.15)
                refmode='learned'
            scores=contrast_scores(net.model.benchmark,path,contrasts,16384,'cuda')[0].numpy()
            with np.load(r/f'paired{h}/score_curves.npz') as old:
                np.testing.assert_allclose(scores,old[refmode][:2],rtol=0,atol=1e-9)
        print(h,'verified checkpoint, bank, scorer, first two uniform/stochastic case curves',flush=True)
print(torch.__version__,torch.cuda.get_device_name(),flush=True)

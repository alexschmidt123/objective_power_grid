"""Summarize frozen routing checks. The default mode only needs the small JSON summaries."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

study = Path(__file__).resolve().parent


def read(name):
    return json.loads((study/name).read_text())


def check(k, effect_id, gradient_id, primary):
    effects = read(f'route_effects_{effect_id}.json')
    grads = read(f'route_gradients_{gradient_id}.json')
    assert effects['cases'] == grads['episodes'] == 512
    assert effects['k'] == grads['k'] == k
    assert effects['contrasts'] == 1000000 and grads['contrasts'] == k*1000
    assert len(effects['steps']) == 30
    arms = effects['arms']
    for name,v in arms.items():
        np.testing.assert_allclose(v['eig'][0]-arms['full']['eig'][0], v['change'][0], atol=1e-10)
        assert len(v.get('same_history_shift',[0]*30)) == 30
    for name in ('input_cos','output_cos','slot_spread','correction','dispatch_tv'):
        print(k,name,np.mean([v[name] for v in effects['steps'][1:]]))
    for state in ('initial','final'):
        g = grads[state]
        ratio = g['combine']['rms']/g['dispatch']['rms']
        np.testing.assert_allclose(1/ratio,g['dispatch_over_combine_rms'])
        assert abs(g['active']/512 + g['over99'] - 1) < 1e-9
        print(k,state,'combination / dispatch',ratio,'top10 fraction',g['total']['top10_fraction'])
    pair = primary['30'][f'k{k}']
    assert pair['complete'] and pair['protocol']['cases'] == 2000
    assert pair['protocol']['contrasts'] == 1000000
    gap = pair['mean_gap_by_step']
    np.testing.assert_allclose(gap[-1],pair['full_minus_uniform'])
    print(k,'steps 6 to 10',gap[9]-gap[4],'terminal',gap[-1])


def case_report(h, k, pair):
    def path(mode):
        return study/f'k{k}'/f'T{h}_seed101_{mode}'/'diagnostics'
    def array(mode, tag):
        return np.load(path(mode)/(tag+'.npy'),allow_pickle=False)
    def stats(v):
        return [float(v.mean()),float(v.std(ddof=1)/np.sqrt(len(v)))]
    full, uniform = [array(a,'canonical_curves') for a in ('full','uniform')]
    diff = full-uniform
    assert diff.shape == (2000,h)
    np.testing.assert_allclose(diff.mean(0), pair['mean_gap_by_step'],atol=1e-10)
    np.testing.assert_allclose(stats(diff[:,-1])[1],pair['paired_case_se'])
    g = array('full','gates_and_response_rms')[:,:,:4]
    np.testing.assert_allclose(g.sum(2),1)
    sq = np.mean((g-.25)**2)
    parts = np.array([np.mean((g.mean((0,1))-.25)**2),
                      g.mean(0).var(0).mean(),g.var(0).mean()])/sq
    np.testing.assert_allclose(parts.sum(),1.)
    print(h,k,'bias,stage,case shares',parts,'weight range',g.min(),g.max())
    for mode in ('full','uniform'):
        logs = [json.loads(line) for line in (path(mode)/'learning.jsonl').read_text().splitlines()]
        assert logs[-1]['update']==20000
        print(h,k,mode,'saturation',np.mean([x['terminal_true_particle_mass_above_99pct_fraction']
                                             for x in logs[-40:]]))
    for t in range(h):
        base = diff[:,t-5] if t>=5 else 0.
        yield [h,k,t+1,full[:,t].mean(),uniform[:,t].mean(),*stats(diff[:,t]),
               *stats(diff[:,t]-base),g[:,t].std(0).mean(),*g[:,t].mean(0)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-csv',type=Path,help='Requires the private case vectors and training logs')
    args = parser.parse_args()
    primary = read('summary.json')
    check(16,51261979,51262067,primary)
    check(8,51261980,51262068,primary)
    if args.stage_csv:
        with args.stage_csv.open('x',newline='') as f:
            w = csv.writer(f,lineterminator='\n')
            w.writerow(['horizon','training_k_thousands','step','learned','uniform','gap','paired_se',
                        'gap_change_last_up_to_5','change_se','mean_case_weight_sd','E1','E2','E3','E4'])
            for h in (15,30):
                for k in (8,16):
                    w.writerows(case_report(h,k,primary[str(h)][f'k{k}']))

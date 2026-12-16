"""Summarize matched single-step probe returns. A history, not a branch, is a case."""
import argparse
import json
from pathlib import Path

import numpy as np


def select(values, index):
    return np.take_along_axis(values, index[:, None], axis=1)[:, 0]


def paired_metrics(directory, minimum_ess=0):
    receipt = json.loads((directory/'receipt.json').read_text())
    with np.load(directory/'paired.npz') as raw:
        scores = raw['scores']
        logits = raw['preferences']
        ess = raw['posterior_ess']
    valid = ess.min(axis=1) >= minimum_ess
    scores, logits, ess = scores[valid], logits[valid], ess[valid]
    n = len(logits)
    a, b = (half.mean(1) for half in np.split(scores, 2, axis=1))
    def fold(train, test):
        current = select(test, logits.argmax(1))
        informed = select(test, train.argmax(1))
        fixed = select(test, (train.sum(0)-train).argmax(1))
        d_train = train[:,1]-train[:,2]
        d_test = test[:,1]-test[:,2]
        return (informed-fixed, informed-current, current-test.mean(1),
                d_test[d_train>0], d_test[d_train<0])
    first, second = fold(a,b), fold(b,a)
    metrics = [np.concatenate(pair).mean() for pair in zip(first,second)]
    centered = [z-z.mean(0)-z.mean(1, keepdims=True)+z.mean() for z in (a,b)]
    interaction = (centered[0]*centered[1]).sum()/(4*(n-1))
    return dict(receipt, path=str(directory), scores=scores.mean((0,1)).tolist(), metrics=metrics, interaction=interaction,
                ess=ess.ravel().tolist(), low_ess=int((ess<10).sum()), halves=2*n)


def format_stat(values):
    mean = np.mean(values)
    se = np.std(values, ddof=1)/np.sqrt(len(values))
    return f'{mean:+.4f} [{mean-2.776445*se:+.4f}, {mean+2.776445*se:+.4f}]'


def main(args):
    runs = sorted((paired_metrics(p.parent) for p in args.experiments.glob('*soft_mixture_audit*/receipt.json')),
                  key=lambda r:(r['horizon'],r['seed']))
    if [(r['horizon'],r['seed']) for r in runs] != [(h,s) for h in (15,30) for s in range(101,106)]:
        raise ValueError('Expected precisely one completed diagnostic per checkpoint')
    names = ['History-specific choice minus stage-only choice',
             'History-specific choice minus current router favorite',
             'Current router favorite minus average of four probes',
             'E2 minus E3 where discovery favored E2', 'E2 minus E3 where discovery favored E3']
    group = [np.asarray([r['metrics'] for r in runs if r['horizon']==h]) for h in (15,30)]
    rows = ['| '+name+' | '+' | '.join(format_stat(g[:,i]) for g in group)+' |' for i,name in enumerate(names)]
    lines = ['# Soft-mixture routing diagnostic on fresh location-finding histories','',
        'Five trained seeds per horizon, 24 independently simulated histories per checkpoint. '
        'The intervention was the eighth decision for T=15 and the sixteenth for T=30. '
        'At the selected decision, one expert received 0.40 and each other expert 0.20. '
        'All subsequent designs were regenerated with the checkpoint’s stochastic router (SD 0.15).','',
        '| Paired terminal sPCE difference, nats | T=15 | T=30 |','|---|---:|---:|',*rows,'',
        'Each value is a mean across five checkpoint seeds with a descriptive 95% Student-t interval over seed means (4 degrees of freedom). '
        'A common fresh one-million-contrast bank is fixed within each horizon. The intervals condition on this bank. '
        'Data-dependent selections use one eight-continuation half to rank routes and the other independent half to score them, averaged in both directions. '
        'The stage-only choice is the best average route on the discovery half of the other 23 histories in that checkpoint. '
        'The history-specific choice uses simulated continuations of the particular prefix. It is a diagnostic with access to future simulations. '
        'The router favorite is the expert with the largest mean logit before noise. All three choices are scored using the same fixed-strength probes. '
        'E2 is predictive discrimination and E3 is joint posterior geometry. The last two rows test their ranking between groups. '
        'An informative reversal would give a positive held-out E2-minus-E3 difference in the first group and a negative difference in the second. '
        'This estimate may miss an underlying reversal if eight continuations rank the probes imprecisely. Intervals are marginal and exploratory.','',
        '| Horizon | Seed | History-specific minus stage-only | History-specific minus router favorite | Router favorite minus average | ESS median / minimum | Half-banks with ESS <10 |',
        '|---:|---:|---:|---:|---:|---:|---:|']
    for r in runs:
        lines.append('| {} | {} | {:+.4f} | {:+.4f} | {:+.4f} | {:.1f} / {:.1f} | {} / {} |'.format(
            r['horizon'],r['seed'],*r['metrics'][:3],np.median(r['ess']),min(r['ess']),r['low_ess'],r['halves']))
    lines.extend(['', '## Uncertainty in conditional returns', '',
        'The diagnostic also estimates variation in relative probe values across histories after subtracting '
        'the stage-wide expert means and the history-wide mean return. The reported cross-product uses separate '
        'continuation halves, which removes the additive bias from ranking noise in a single half. Units are squared nats.','',
        '| Horizon | Between-history interaction | Histories with both posterior ESS ≥20 | History-specific minus stage-only for this subset |',
        '|---:|---:|---:|---:|'])
    for h in (15,30):
        subset = [paired_metrics(Path(r['path']), 20) for r in runs if r['horizon']==h]
        original = [r for r in runs if r['horizon']==h]
        lines.append(f"| {h} | {format_stat([r['interaction'] for r in original])} | "
                     f"{sum(r['halves']//2 for r in subset)} / {sum(r['cases'] for r in original)} | "
                     f"{format_stat([r['metrics'][0] for r in subset])} |")
    lines.extend(['', 'The ESS threshold is a sensitivity analysis. It excludes some tightly concentrated histories and changes the population being estimated.',
        '', '## Scoring, costs and reproducibility','',
        'This development-only audit uses fresh prefixes, likelihood-weighted posterior sampling on two separately drawn banks of 262,144 prior particles per prefix, '
        'paired observation and routing noise across the four alternatives, and full-horizon float64 sPCE with the truth in the denominator exactly once. '
        'Each posterior bank approximates the latent distribution given the prefix. ESS measures its concentration. '
        'Each posterior proposal bank is independent of the bank used for contrast scoring. '
        'For CPU scoring, contrasts with squared-residual negative log likelihood greater than that of the truth plus 48 are skipped. '
        'The score error is bounded by one million times exp(−48), below 1.5e−15 nats in exact arithmetic. '
        'Each checkpoint passed a numerical comparison against the project scorer on a small contrast bank. A separate cached-prefix test gave a maximum discrepancy below 9e−14 nats against the project scorer. '
        'Canonical scores and original policies are preserved. These are supplementary comparisons among interventions at one stage.','',
        f"Total {sum(r['cases'] for r in runs)} fresh prefixes, {sum(r['cases']*r['continuations']*4 for r in runs):,} adaptive suffix trajectories, "
        f"{sum(r['simulator_interactions'] for r in runs):,} simulated observations, zero parameter updates. "
        f"Sum of measured diagnostic process elapsed times {sum(r['elapsed_seconds'] for r in runs):.1f} seconds (concurrent cells, excludes model loading). "
        'Mac CPU only. Utilization, peak memory and standalone inference latency were unmeasured.','',
        'Source campaign: `v6_quadratic_routing_spce_seeds101_105_1211` on Sapelo2. The inputs consumed from each learned run are checkpoint.pt, config.yaml, manifest.json and status.json. '
        'The archived input layout is RECORDS_DIR/<seed>-0 for T=15 and RECORDS_DIR/<seed>-2 for T=30. '
        'Run from the project root. Repeat the command for both horizons and seeds 101–105.','',
        '```bash','bash run.sh --config configs/moe_sboed/v6/soft_mixture_audit.yaml --moe-sboed-v6 --soft-mixture-audit --method moe-sboed --records "$RECORDS_DIR" --experiments experiments --horizon 30 --seed 101',
        '```','','## Run records',''])
    for r in runs:
        lines.append(f"- T={r['horizon']}, seed {r['seed']} — [{Path(r['path']).name}](../{r['path']}/receipt.json)")
    with args.output.open('x') as f:
        f.write('\n'.join(lines)+'\n')
    print('\n'.join(rows))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiments', type=Path)
    parser.add_argument('output', type=Path)
    main(parser.parse_args())

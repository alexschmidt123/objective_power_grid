"""Write the seed-101 comparison from checked terminal artifacts."""
import json
from pathlib import Path
from statistics import median
import csv

root=Path(__file__).resolve().parent
dest=root/'results'
data=json.loads((dest/'RECEIPTS.json').read_text())
cells=data['cells']
ext=data['external_references']
out=['# Prior-optimized information queries, seed 101','',
     'All four requested sPCE production runs completed. The table reports full-horizon float64 sPCE in nats, mean ± evaluation-case MCSE, on the same 2,000 frozen cases with one million prior negatives. T=15 uses the declared noise prefix. Training time is in minutes. New-run times include the charged H100 smoke allocation and synchronized production training through the final checkpoint.','',
     '| Method | Training estimator | T=15 EIG ± MCSE | T=30 EIG ± MCSE | Training time T=15 | Training time T=30 |',
     '|---|---|---:|---:|---:|---:|']
for name,est in [('Random','—'),('DAD','sPCE'),('RL-sBOED','sPCE'),('ScoreBED','Original'),('vsOED','BA'),('V6-Uniform','sPCE'),('V6','sPCE')]:
    rows=[]
    for h in (15,30):
        if name.startswith('V6'):
            c=next(c for c in cells.values() if c['name']==name and c['horizon']==h)
            rows.append((c['evaluation']['eig'],c['evaluation']['mcse'],
                         (c['training']['seconds']+c['manifest']['prior_allocation_seconds'])/60))
        else:
            r=ext[str(h)][name]
            rows.append((r['eig'],r['case_mcse'],r['training_seconds']/60))
    out.append('| '+' | '.join([name,est]+[f'{r[0]:.4f} ± {r[1]:.4f}' for r in rows]+[f'{r[2]:.2f}' for r in rows])+' |')
out+=['','## Paired comparison with the completed probe-coordinate and balanced-stage model','',
      '| Method | Horizon | Change in EIG (nats) | Paired MCSE |','|---|---:|---:|---:|']
for i,c in cells.items():
    d=data['paired_repair_minus_previous'][i]
    out.append(f"| {c['name']} | {c['horizon']} | {d['mean']:+.4f} | {d['mcse']:.4f} |")
out+=['','## Learned coordination and performance targets','',
      '| Horizon | Learned minus uniform, nats | Paired MCSE | Paired 95% interval | Learned versus vsOED | Target, nats | Learned minus target, nats |',
      '|---|---:|---:|---:|---:|---:|---:|']
for i,h,target in [(0,15,11.16676),(2,30,13.68697)]:
    c=cells[str(i)]
    d=data['paired'][str(h)]
    out.append(f"| {h} | {d['mean']:+.4f} | {d['mcse']:.4f} | [{d['interval95'][0]:+.4f}, {d['interval95'][1]:+.4f}] | {c['relative_to_vsoed_percent']:+.2f}% | {target:.5f} | {c['target_gap']:+.4f} |")
out+=['','Paired intervals use the sample SD of the 2,000 within-case differences divided by √2000 and the normal 95% multiplier. They condition on the contrast set, seed 101 and the predeclared deployment stream. Historical use of the bank limits these numbers to development evidence. Training-seed uncertainty is unavailable.',
      '','## Computation','',
      '| Method | T | Production job | H100 hours incl. profiling and evaluation | Peak allocated GiB | Batch-16 rollout seconds for 2,000 episodes | Scoring seconds |',
      '|---|---:|---|---:|---:|---:|---:|']
for c in cells.values():
    tr=c['training'];ev=c['evaluation']
    out.append(f"| {c['name']} | {c['horizon']} | {c['job']} | {c['charged_seconds']/3600:.3f} | {tr['peak_gpu_bytes']/2**30:.2f} | {ev['rollout_seconds']:.2f} | {ev['scoring_seconds']:.2f} |")
out+=['','Each cell used one H100 80 GB, four allocated CPUs, float64, 40 million fresh production episodes, 20,000 design updates and 20,000 posterior updates. Learned runs took 6,000 additional router optimizer steps within the same 20,000 batches. Profile optimizers and their data were discarded at fresh production initialization. The profile ran three complete batches per phase for each cell, subject to any recorded memory retries. Six successful profiling batches used 12,000 additional episodes per cell, or 180,000 observations at T=15 and 360,000 at T=30. Four scheduled validation checks each used 128 on-policy histories and 128 broad-design histories, adding 15,360 or 30,720 observations respectively. Terminal evaluation added 30,000 or 60,000 simulator observations and 30,000,030,000 or 60,000,060,000 scorer likelihood terms. All such work is included in the allocated H100 hours. Full trace and Slurm CPU and RSS fields are in RECEIPTS.json. Historical online timing and available resource measurements are in external_compute.json. GPU allocation and synchronized wall times are measured. Device busy percentage and batch-one design latency were unavailable. Rollout timings include generation of case-indexed routing noise and simulation. They measure batched episode throughput.',
      '','| Method | T | Production simulator observations | Logical objective likelihoods | E2 predictions | E3 node queries | E4 predictions | E4 scenario likelihoods | Router replay likelihoods |',
      '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for c in cells.values():
    tr=c['training'];q=tr['model_queries']
    fields=[c['name'],c['horizon'],tr['observations'],tr['contrastive_likelihoods'],q['discrimination_predictions'],q['fisher_node_queries'],q['opportunity_predictions'],q['opportunity_likelihoods'],q.get('router_replay_likelihoods',0)]
    out.append('| '+' | '.join(f'{v:,}' if isinstance(v,int) else v for v in fields)+' |')
params=cells['0']['manifest']['parameters']
out+=['',f"The model has {sum(params.values()):,} parameters, of which {params['router']:,} belong to the router. The uniform model instantiates the same modules with its router disabled. The direct-objective count includes the positive truth and excludes gradient checkpoint recomputation. Query counters include adaptive replays and scheduled validation through the terminal checkpoint. They count mathematical model queries. Full allocated time includes backward evaluations and process overhead.",
      '','Archived T=15 job-level telemetry records an H100 80 GB for all four trainable external baselines. Mean sampled GPU utilization and peak sampled device MiB were DAD 94.3% / 6,589, RL-sBOED 56.8% / 3,503, ScoreBED 22.8% / 5,861 and vsOED 58.2% / 2,757. The T=30 historical training hardware was reported as RTX 4090. The compact T=30 receipts do not independently identify the training device for every checkpoint. Training schedules differ at both horizons. RL-sBOED exceeded four hours at both horizons. ScoreBED includes restarts and model selection. Random has no offline training. Cross-device runtime and common evaluation do not establish matched training compute. No device conversion factor is assumed. The preceding 128-feature study used 7.298 H100-hours. The earlier 17-dimensional study used 5.152 H100-hours and the preceding staged eight-cell study used 4.601 H100-hours, charged separately.',
      '','## Expert responses and routing','',
      '| Method | T | Mean weights E1 / E2 / E3 / E4 | SD of weights across cases and decisions |',
      '|---|---:|---|---|']
for c in cells.values():
    vals=lambda key:' / '.join(f'{x:.3f}' for x in c[key])
    out.append(f"| {c['name']} | {c['horizon']} | {vals('gate_mean')} | {vals('gate_sd')} |")
out+=['','The four expert CSVs report the mean and across-case SD of routing weights and within-response RMS at every decision. The experts have different response units. RMS measures activity within an expert, rather than a ranking of expert importance. E4 opportunity responses are exactly zero on the last design. No current-checkpoint intervention on expert responsibilities was part of the four-run protocol. Existing V2 pathway and repair audits concern different checkpoints and cannot establish functional specialization of these trained policies. A learned-versus-uniform difference also includes the effect of stochastic deployment.',
      '','## Internal development references','',
      '| Version | T=15 EIG | T=30 EIG | Role |','|---|---:|---:|---|',
      '| V2 | Unavailable | 12.9294 | Original learned checkpoint on the canonical bank. Heterogeneous command-conditioned information queries. |',
      '| V4 | Unavailable | 12.8561 ± 0.0360 | Normalized 128-feature fusion. Recorded training lower bound of 203.15 min. |',
      '| Canonical history-conditioned V5 | Unavailable | 12.8932 ± 0.0347 | Bounded conditioning. Recorded training lower bound of 212.36 min. |',
      '| Previous 17-dimensional V6 | 8.2130 ± 0.0492 | 10.5536 ± 0.0456 | Different expert architecture and training schedule. |',
      '| Previous 17-dimensional V6-Uniform | 8.5918 ± 0.0494 | 10.8258 ± 0.0465 | Independently trained historical control. |',
      '','V2, V4 and canonical V5 are internal continued-training references. Their final EIG reflects the training history of each checkpoint, including inherited training. V6 and V6-Uniform each start from scratch, with matched initial values for corresponding non-router parameters and separate training trajectories. The common evaluation compares final policy performance. A training-budget comparison requires cumulative prior and current costs for each lineage, and the historical totals are incomplete. The EIG gap alone cannot isolate an architectural effect. The original V2 confirmation on a 16-million-negative bank is excluded from these absolute EIG comparisons.',
      '','## Verification and provenance','',
      'Fifteen tests passed on Sapelo2. Checks cover expert shapes, initial parameter equality across variants, independent private parameters, exact uniform gates, symmetric exploration covariance, cubature moments, belief-conditioned responses, centered finite differences through E3/E4, regenerated full suffixes, batched versus separate replay, two-stage enumerated credit, and separate sPCE/BA trainability. The BA validation gate remains enforced. No BA production run was submitted.',
      '','Source base 263964817e16147cbe39c60d88d6de5d305bc779. The exact source overlay is identified in source.sha256. The authoritative LabPC was unreachable during submission. No new commit, GitHub push or matching Ubuntu revision was verified. Sapelo2 ran a frozen source snapshot of that base with the recorded overlay. The configuration and frozen-bank/scorer hashes are in the receipts. METHOD.md gives the model assumptions, gradient argument, source modules and reproduction commands.',
      '','The training figure shows the training estimator and posterior loss over optimizer updates. Terminal evaluation uses the separate frozen protocol. Per-update CSVs preserve the original logged samples, including the raw design gradient norm before clipping. The finite-difference test validates query derivatives on its test inputs. Some training batches exceeded the declared clipping threshold, so the test does not establish uniformly bounded training gradients.','',
      '![Training curves](training_curves.png)']
out+=['','## Logged gradient behavior','',
      '| Method | T | Logged design updates above the norm cap / logged updates | Largest logged raw design norm |',
      '|---|---:|---:|---:|']
for c in cells.values():
    out.append(f"| {c['name']} | {c['horizon']} | {c['logged_design_clipped']} / {c['logged_updates']} | {c['maximum_logged_gradient_norm']:.3g} |")
for h,check in data['phase_A_checks'].items():
    match='matched exactly' if check['bit_identical_logged_objectives_and_norms'] else 'differed'
    out.append(f"\nAt T={h}, learned and uniform {match} on the two objectives and pre-clipping norms for all {check['logged_updates']} logged Phase A updates.")
out+=['','## Training after the corrections','',
      '| Method | T | Phase A median raw design norm | Phase B median raw design norm | Final on-policy posterior gain | Final broad-design posterior gain | Broad-design marginal 90% coverage |',
      '|---|---:|---:|---:|---:|---:|---:|']
for c in cells.values():
    h=c['horizon']
    with (dest/f"training_T{h}_{c['name']}.csv").open() as handle:
        log=list(csv.DictReader(handle))
    norms=[median(float(r['design_grad_norm_before_clip']) for r in log if r['phase']==phase) for phase in ('uniform','joint')]
    v=c['validation']['20000']
    out.append(f"| {c['name']} | {h} | {norms[0]:.2f} | {norms[1]:.2f} | {v['on_policy']['gain'][-1]:+.3f} | {v['common']['gain'][-1]:+.3f} | {100*v['common']['coverage90'][-1]:.1f}% |")
out+=['','The posterior gain is the log density gain over the prior on 128 development cases. Each interval above for learned versus uniform conditions on a single training seed. The candidate also sets the initial specialist commands using prior geometry, predictive information, local Fisher design and two-step information quadrature. The production manifest records the initialization criteria, query counts and setup time. Each training CSV includes the fraction of episodes with terminal true-particle mass above 99%.']
ur=data['uniform_minus_random_T30']
lu=data['paired']['30']
out+=['','## T=30 performance criteria','',
      f"Learned V6 was {data['learned_minus_13_T30']:+.4f} nats relative to 13.0000 and {cells['2']['target_gap']:+.4f} relative to the earlier 13.68697 target. The user specified approximately 13 without a numerical tolerance.",
      '',f"Learned minus independently trained uniform was {lu['mean']:+.4f} nats (paired MCSE {lu['mcse']:.4f}). Uniform minus Random was {ur['mean']:+.4f} nats (paired MCSE {ur['mcse']:.4f}, approximate 95% interval [{ur['mean']-1.96*ur['mcse']:+.4f}, {ur['mean']+1.96*ur['mcse']:+.4f}])."]
out.extend(['', '## Prior H100 allocations', '', 'The prior query/Fisher and probe-coordinate campaigns are charged separately. The probe-coordinate campaign completed at both horizons. The status and charges of the intervening evidence-specialist campaign are also recorded below.', '', '```', (root/'previous_costs.txt').read_text().strip(), '```'])
(dest/'RESULTS.md').write_text('\n'.join(out)+'\n')

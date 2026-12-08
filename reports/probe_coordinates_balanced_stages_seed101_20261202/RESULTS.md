# Information-weighted probe coordinates and balanced routing stages, seed 101

All four requested sPCE production runs completed. The table reports full-horizon float64 sPCE in nats, mean ± evaluation-case MCSE, on the same 2,000 frozen cases with one million prior negatives. T=15 uses the declared noise prefix. Training time is in minutes. New-run times include the charged H100 smoke allocation and synchronized production training through the final checkpoint.

| Method | Training estimator | T=15 EIG ± MCSE | T=30 EIG ± MCSE | Training time T=15 | Training time T=30 |
|---|---|---:|---:|---:|---:|
| Random | — | 5.9920 ± 0.0465 | 8.2182 ± 0.0453 | 0.00 | 0.00 |
| DAD | sPCE | 8.2236 ± 0.0496 | 10.3141 ± 0.0485 | 33.16 | 203.17 |
| RL-sBOED | sPCE | 8.8571 ± 0.0528 | 11.1916 ± 0.0415 | 245.56 | 457.38 |
| ScoreBED | Original | 8.3784 ± 0.0548 | 10.9988 ± 0.0462 | 90.77 | 113.14 |
| vsOED | BA | 10.1516 ± 0.0576 | 12.4427 ± 0.0421 | 60.88 | 113.59 |
| V6-Uniform | sPCE | 8.3471 ± 0.0507 | 9.6859 ± 0.0496 | 68.24 | 144.84 |
| V6 | sPCE | 8.5055 ± 0.0490 | 10.0181 ± 0.0461 | 77.01 | 158.69 |

## Paired comparison with the original December 2 information-expert model

| Method | Horizon | Change in EIG (nats) | Paired MCSE |
|---|---:|---:|---:|
| V6 | 15 | +3.2401 | 0.0621 |
| V6-Uniform | 15 | +5.5131 | 0.0636 |
| V6 | 30 | +3.6618 | 0.0677 |
| V6-Uniform | 30 | +4.3855 | 0.0617 |

## Learned coordination and performance targets

| Horizon | Learned minus uniform, nats | Paired MCSE | Paired 95% interval | Learned versus vsOED | Target, nats | Learned minus target, nats |
|---|---:|---:|---:|---:|---:|---:|
| 15 | +0.1584 | 0.0440 | [+0.0721, +0.2447] | -16.21% | 11.16676 | -2.6612 |
| 30 | +0.3323 | 0.0519 | [+0.2306, +0.4340] | -19.49% | 13.68697 | -3.6688 |

Paired intervals use the sample SD of the 2,000 within-case differences divided by √2000 and the normal 95% multiplier. They condition on the contrast set, seed 101 and the predeclared deployment stream. Historical use of the bank limits these numbers to development evidence. Training-seed uncertainty is unavailable.

## Computation

| Method | T | Production job | H100 hours incl. profiling and evaluation | Peak allocated GiB | Batch-16 rollout seconds for 2,000 episodes | Scoring seconds |
|---|---:|---|---:|---:|---:|---:|
| V6 | 15 | 50742849_0 | 1.291 | 7.48 | 6.21 | 13.81 |
| V6-Uniform | 15 | 50742850_1 | 1.145 | 7.32 | 5.88 | 13.69 |
| V6 | 30 | 50742851_2 | 2.658 | 14.38 | 12.29 | 27.45 |
| V6-Uniform | 30 | 50742852_3 | 2.427 | 14.21 | 11.96 | 27.35 |

Each cell used one H100 80 GB, four allocated CPUs, float64, 40 million fresh production episodes, 20,000 design updates and 20,000 posterior updates. Learned runs took 6,000 additional router optimizer steps within the same 20,000 batches. Profile optimizers and their data were discarded at fresh production initialization. The profile ran three complete batches per phase for each cell, subject to any recorded memory retries. Six successful profiling batches used 12,000 additional episodes per cell, or 180,000 observations at T=15 and 360,000 at T=30. Four scheduled validation checks each used 128 on-policy histories and 128 broad-design histories, adding 15,360 or 30,720 observations respectively. Terminal evaluation added 30,000 or 60,000 simulator observations and 30,000,030,000 or 60,000,060,000 scorer likelihood terms. All such work is included in the allocated H100 hours. Full trace and Slurm CPU and RSS fields are in RECEIPTS.json. Historical online timing and available resource measurements are in external_compute.json. GPU allocation and synchronized wall times are measured. Device busy percentage and batch-one design latency were unavailable. Rollout timings include generation of case-indexed routing noise and simulation. They measure batched episode throughput.

| Method | T | Production simulator observations | Logical objective likelihoods | E2 predictions | E3 node queries | E4 predictions | E4 scenario likelihoods | Router replay likelihoods |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V6 | 15 | 600,000,000 | 1,200,600,000,000 | 126,788,439,744 | 42,262,813,248 | 545,086,926,720 | 233,608,682,880 | 552,373,448,700 |
| V6-Uniform | 15 | 600,000,000 | 1,200,600,000,000 | 108,481,388,544 | 36,160,462,848 | 470,406,021,120 | 201,602,580,480 | 0 |
| V6 | 30 | 1,200,000,000 | 2,401,200,000,000 | 259,337,786,304 | 86,445,928,768 | 1,163,650,544,000 | 498,707,376,000 | 1,092,656,055,000 |
| V6-Uniform | 30 | 1,200,000,000 | 2,401,200,000,000 | 223,682,863,104 | 74,560,954,368 | 1,008,012,902,400 | 432,005,529,600 | 0 |

The model has 262,783 parameters, of which 34,627 belong to the router. The uniform model instantiates the same modules with its router disabled. The direct-objective count includes the positive truth and excludes gradient checkpoint recomputation. Query counters include adaptive replays and scheduled validation through the terminal checkpoint. They count mathematical model queries. Full allocated time includes backward evaluations and process overhead.

Archived T=15 job-level telemetry records an H100 80 GB for all four trainable external baselines. Mean sampled GPU utilization and peak sampled device MiB were DAD 94.3% / 6,589, RL-sBOED 56.8% / 3,503, ScoreBED 22.8% / 5,861 and vsOED 58.2% / 2,757. The T=30 historical training hardware was reported as RTX 4090. The compact T=30 receipts do not independently identify the training device for every checkpoint. Training schedules differ at both horizons. RL-sBOED exceeded four hours at both horizons. ScoreBED includes restarts and model selection. Random has no offline training. Cross-device runtime and common evaluation do not establish matched training compute. No device conversion factor is assumed. The preceding 128-feature study used 7.298 H100-hours. The earlier 17-dimensional study used 5.152 H100-hours and the preceding staged eight-cell study used 4.601 H100-hours, charged separately.

## Expert responses and routing

| Method | T | Mean weights E1 / E2 / E3 / E4 | SD of weights across cases and decisions |
|---|---:|---|---|
| V6 | 15 | 0.248 / 0.245 / 0.229 / 0.278 | 0.085 / 0.033 / 0.031 / 0.089 |
| V6-Uniform | 15 | 0.250 / 0.250 / 0.250 / 0.250 | 0.000 / 0.000 / 0.000 / 0.000 |
| V6 | 30 | 0.237 / 0.259 / 0.225 / 0.278 | 0.033 / 0.034 / 0.031 / 0.037 |
| V6-Uniform | 30 | 0.250 / 0.250 / 0.250 / 0.250 | 0.000 / 0.000 / 0.000 / 0.000 |

The four expert CSVs report the mean and across-case SD of routing weights and within-response RMS at every decision. The experts have different response units. RMS measures activity within an expert, rather than a ranking of expert importance. E4 opportunity responses are exactly zero on the last design. No current-checkpoint intervention on expert responsibilities was part of the four-run protocol. Existing V2 pathway and repair audits concern different checkpoints and cannot establish functional specialization of these trained policies. A learned-versus-uniform difference also includes the effect of stochastic deployment.

## Internal development references

| Version | T=15 EIG | T=30 EIG | Role |
|---|---:|---:|---|
| V2 | Unavailable | 12.9294 | Original learned checkpoint on the canonical bank. Heterogeneous command-conditioned information queries. |
| V4 | Unavailable | 12.8561 ± 0.0360 | Normalized 128-feature fusion. Recorded training lower bound of 203.15 min. |
| Canonical history-conditioned V5 | Unavailable | 12.8932 ± 0.0347 | Bounded conditioning. Recorded training lower bound of 212.36 min. |
| Previous 17-dimensional V6 | 8.2130 ± 0.0492 | 10.5536 ± 0.0456 | Different expert architecture and training schedule. |
| Previous 17-dimensional V6-Uniform | 8.5918 ± 0.0494 | 10.8258 ± 0.0465 | Independently trained historical control. |

V2/V4/V5 have different initialization and training lineages. Historical preparation costs are incomplete. The original V2 confirmation on a 16-million-negative bank is excluded from these absolute EIG comparisons.

## Verification and provenance

Eight tests passed on Sapelo2. Checks cover expert shapes, initial parameter equality across variants, independent private parameters, exact uniform gates, symmetric exploration covariance, cubature moments, belief-conditioned responses, centered finite differences through E3/E4, regenerated full suffixes, batched versus separate replay, two-stage enumerated credit, and separate sPCE/BA trainability. The BA validation gate remains enforced. No BA production run was submitted.

Source base 263964817e16147cbe39c60d88d6de5d305bc779. The exact five-file source overlay is identified in source.sha256. The authoritative LabPC was unreachable during submission. No new commit, GitHub push or matching Ubuntu revision was verified. Sapelo2 ran an frozen source snapshot of that base with the recorded overlay. The configuration and frozen-bank/scorer hashes are in the receipts. METHOD.md gives the model assumptions, gradient argument, source modules and reproduction commands.

The training figure shows the training estimator and posterior loss over optimizer updates. Terminal evaluation uses the separate frozen protocol. Per-update CSVs preserve the original logged samples, including the raw design gradient norm before clipping. The finite-difference test validates query derivatives on its test inputs. Some training batches exceeded the declared clipping threshold, so the test does not establish uniformly bounded training gradients.

![Training curves](training_curves.png)

## Logged gradient behavior

| Method | T | Logged design updates above the norm cap / logged updates | Largest logged raw design norm |
|---|---:|---:|---:|
| V6 | 15 | 38 / 805 | 4.44e+03 |
| V6-Uniform | 15 | 40 / 805 | 4.44e+03 |
| V6 | 30 | 222 / 805 | 3.97e+04 |
| V6-Uniform | 30 | 242 / 805 | 3.97e+04 |

At T=15, learned and uniform matched exactly on the two objectives and pre-clipping norms for all 565 logged Phase A updates.

At T=30, learned and uniform matched exactly on the two objectives and pre-clipping norms for all 565 logged Phase A updates.

## Training after the corrections

| Method | T | Phase A median raw design norm | Phase B median raw design norm | Final on-policy posterior gain | Final broad-design posterior gain | Broad-design marginal 90% coverage |
|---|---:|---:|---:|---:|---:|---:|
| V6 | 15 | 34.21 | 11.69 | +3.126 | -1.713 | 98.2% |
| V6-Uniform | 15 | 34.21 | 17.44 | +2.991 | -1.599 | 98.4% |
| V6 | 30 | 70.54 | 11.30 | +3.341 | -2.875 | 98.2% |
| V6-Uniform | 30 | 70.54 | 22.68 | +3.328 | -2.416 | 97.7% |

The posterior gain is the log density gain over the prior on 128 development cases. Each interval above for learned versus uniform conditions on a single training seed. The candidate jointly changed expert probe features and the replay-stage sampler. The four runs cannot isolate either change. Each training CSV includes the fraction of episodes with terminal true-particle mass above 99%.

## T=30 performance criteria

Learned V6 was -2.9819 nats relative to 13.0000 and -3.6688 relative to the earlier 13.68697 target. The user specified approximately 13 without a numerical tolerance.

Learned minus independently trained uniform was +0.3323 nats (paired MCSE 0.0519). Uniform minus Random was +1.4677 nats (paired MCSE 0.0663, approximate 95% interval [+1.3377, +1.5977]).

## Superseded query/Fisher jobs

The preceding query/Fisher T=15 runs finished. T=30 was cancelled at the user’s request. Slurm costs for that campaign are charged separately.

```
JobID|State|ElapsedRaw|AllocTRES
50739784_0|COMPLETED|8|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739784_1|COMPLETED|9|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739784_2|COMPLETED|9|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739784_3|COMPLETED|9|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739986_0|COMPLETED|4573|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739987_1|COMPLETED|4762|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739988_2|CANCELLED by 6637|5498|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
50739989_3|CANCELLED by 6637|5291|billing=5,cpu=4,gres/gpu:h100=1,gres/gpu=1,mem=64G,node=1
```

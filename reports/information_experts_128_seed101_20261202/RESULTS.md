# Information-Aware MoE-sBOED at seed 101

All four requested sPCE production runs completed. The table reports full-horizon float64 sPCE in nats, mean ± evaluation-case MCSE, on the same 2,000 frozen cases with one million prior negatives. T=15 uses the declared noise prefix. Training time is in minutes. New-run times include both charged H100 smoke allocations and synchronized production training through the final checkpoint.

| Method | Training estimator | T=15 EIG ± MCSE | T=30 EIG ± MCSE | Training time T=15 | Training time T=30 |
|---|---|---:|---:|---:|---:|
| Random | — | 5.9920 ± 0.0465 | 8.2182 ± 0.0453 | 0.00 | 0.00 |
| DAD | sPCE | 8.2236 ± 0.0496 | 10.3141 ± 0.0485 | 33.16 | 203.17 |
| RL-sBOED | sPCE | 8.8571 ± 0.0528 | 11.1916 ± 0.0415 | 245.56 | 457.38 |
| ScoreBED | Original | 8.3784 ± 0.0548 | 10.9988 ± 0.0462 | 90.77 | 113.14 |
| vsOED | BA | 10.1516 ± 0.0576 | 12.4427 ± 0.0421 | 60.88 | 113.59 |
| V6-Uniform | sPCE | 2.8340 ± 0.0433 | 5.3004 ± 0.0502 | 75.98 | 140.86 |
| V6 | sPCE | 5.2654 ± 0.0493 | 6.3563 ± 0.0557 | 70.90 | 147.82 |

## Learned coordination and performance targets

| Horizon | Learned minus uniform, nats | Paired MCSE | Paired 95% interval | Learned versus vsOED | Target, nats | Learned minus target, nats |
|---|---:|---:|---:|---:|---:|---:|
| 15 | +2.4314 | 0.0669 | [+2.3002, +2.5625] | -48.13% | 11.16676 | -5.9013 |
| 30 | +1.0560 | 0.0725 | [+0.9139, +1.1981] | -48.92% | 13.68697 | -7.3306 |

Paired intervals use the sample SD of the 2,000 within-case differences divided by √2000 and the normal 95% multiplier. They condition on the contrast set, seed 101 and the predeclared deployment stream. Historical use of the bank limits these numbers to development evidence. Training-seed uncertainty is unavailable.

## Computation

| Method | T | Production job | H100 hours incl. both smoke tests and evaluation | Peak allocated GiB | Batch-16 rollout seconds for 2,000 episodes | Scoring seconds |
|---|---:|---|---:|---:|---:|---:|
| V6 | 15 | 50726076_0 | 1.188 | 7.45 | 5.39 | 13.00 |
| V6-Uniform | 15 | 50726077_1 | 1.273 | 7.29 | 5.95 | 13.95 |
| V6 | 30 | 50726078_2 | 2.476 | 14.32 | 11.34 | 27.49 |
| V6-Uniform | 30 | 50726079_3 | 2.360 | 14.15 | 11.52 | 27.88 |

Each cell used one H100 80 GB, four allocated CPUs, float64, 40 million fresh production episodes, 20,000 design updates and 20,000 posterior updates. Learned runs took 6,000 additional router optimizer steps within the same 20,000 batches. Profile optimizers and their data were discarded at fresh production initialization. Each of the two profile campaigns ran three complete batches per phase for each cell, subject to any recorded memory retries. With the observed first-choice chunk sizes, both profiles together used 24,000 additional simulated episodes per cell, or 360,000 observations at T=15 and 720,000 at T=30. Four scheduled validation checks each used 128 on-policy histories and 128 broad-design histories, adding 15,360 or 30,720 observations respectively. Terminal evaluation added 30,000 or 60,000 simulator observations and 30,000,030,000 or 60,000,060,000 scorer likelihood terms. All such work is included in the allocated H100 hours. Full trace and Slurm CPU and RSS fields are in RECEIPTS.json. Historical online timing and available resource measurements are in external_compute.json. GPU allocation and synchronized wall times are measured. Device busy percentage and batch-one design latency were unavailable. Rollout timings include generation of case-indexed routing noise and simulation. They measure batched episode throughput.

| Method | T | Production simulator observations | Logical objective likelihoods | E2 predictions | E3 node queries | E4 predictions | E4 scenario likelihoods | Router replay likelihoods |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| V6 | 15 | 600,000,000 | 1,200,600,000,000 | 126,762,718,944 | 42,254,239,648 | 544,966,896,320 | 233,557,241,280 | 552,094,709,400 |
| V6-Uniform | 15 | 600,000,000 | 1,200,600,000,000 | 108,481,388,544 | 36,160,462,848 | 470,406,021,120 | 201,602,580,480 | 0 |
| V6 | 30 | 1,200,000,000 | 2,401,200,000,000 | 259,289,757,504 | 86,429,919,168 | 1,163,426,409,600 | 498,611,318,400 | 1,092,152,003,100 |
| V6-Uniform | 30 | 1,200,000,000 | 2,401,200,000,000 | 223,682,863,104 | 74,560,954,368 | 1,008,012,902,400 | 432,005,529,600 | 0 |

The model has 258,175 parameters, of which 34,627 belong to the router. The uniform model instantiates the same modules with its router disabled. The direct-objective count includes the positive truth and excludes gradient checkpoint recomputation. Query counters include adaptive replays and scheduled validation through the terminal checkpoint. They count mathematical model queries. Full allocated time includes backward evaluations and process overhead.

Archived T=15 job-level telemetry records an H100 80 GB for all four trainable external baselines. Mean sampled GPU utilization and peak sampled device MiB were DAD 94.3% / 6,589, RL-sBOED 56.8% / 3,503, ScoreBED 22.8% / 5,861 and vsOED 58.2% / 2,757. The T=30 historical training hardware was reported as RTX 4090. The compact T=30 receipts do not independently identify the training device for every checkpoint. Training schedules differ at both horizons. RL-sBOED exceeded four hours at both horizons. ScoreBED includes restarts and model selection. Random has no offline training. Cross-device runtime and common evaluation do not establish matched training compute. No device conversion factor is assumed. The earlier 17-dimensional study used 5.152 H100-hours and the preceding staged eight-cell study used 4.601 H100-hours, charged separately.

## Expert responses and routing

| Method | T | Mean weights E1 / E2 / E3 / E4 | SD of weights across cases and decisions |
|---|---:|---|---|
| V6 | 15 | 0.553 / 0.028 / 0.372 / 0.047 | 0.146 / 0.023 / 0.133 / 0.026 |
| V6-Uniform | 15 | 0.250 / 0.250 / 0.250 / 0.250 | 0.000 / 0.000 / 0.000 / 0.000 |
| V6 | 30 | 0.410 / 0.130 / 0.190 / 0.271 | 0.106 / 0.035 / 0.042 / 0.054 |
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

Five test groups passed on Sapelo2. Checks cover expert shapes, initial parameter equality across variants, independent private parameters, exact uniform gates, symmetric exploration covariance, cubature moments, belief-conditioned responses, centered finite differences through E3/E4, regenerated full suffixes, batched versus separate replay, two-stage enumerated credit, and separate sPCE/BA trainability. The BA validation gate remains enforced. No BA production run was submitted.

Source base 263964817e16147cbe39c60d88d6de5d305bc779. The exact five-file source overlay is identified in source.sha256. The authoritative LabPC was unreachable during submission. No new commit, GitHub push or matching Ubuntu revision was verified. Sapelo2 ran an isolated worktree at that base plus the recorded source files. The configuration and frozen-bank/scorer hashes are in the receipts. METHOD.md gives the model assumptions, gradient argument, source modules and reproduction commands.

The training figure shows the training estimator and posterior loss over optimizer updates. Terminal evaluation uses the separate frozen protocol. Per-update CSVs preserve the original logged samples, including the raw design gradient norm before clipping. The finite-difference test validates query derivatives on its test inputs. Some training batches exceeded the declared clipping threshold, so the test does not establish uniformly bounded training gradients.

![Training curves](training_curves.png)

## Logged gradient behavior

| Method | T | Logged design updates above the norm cap / logged updates | Largest logged raw design norm |
|---|---:|---:|---:|
| V6 | 15 | 773 / 805 | 3.64e+08 |
| V6-Uniform | 15 | 773 / 805 | 9.14e+06 |
| V6 | 30 | 758 / 805 | 1.23e+11 |
| V6-Uniform | 30 | 759 / 805 | 1.23e+11 |

At T=15, learned and uniform matched exactly on the two objectives and pre-clipping norms for all 565 logged Phase A updates.

At T=30, learned and uniform matched exactly on the two objectives and pre-clipping norms for all 565 logged Phase A updates.

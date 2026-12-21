# Location finding · Soft MoE at 8k and 16k

All eight independent training jobs finished 20,000 updates from scratch. The learned router affected the policy, but independently trained uniform routing scored higher in all four comparisons. The best T=30 result was 11.9388 nats. The 13-nat target remains unmet.

Terminal sPCE in nats uses 2,000 shared cases and 1,000,000 prior contrasts, the frozen T=30 bank and its registered T=15 view. Errors are conditional case SEs. Seed 101 alone cannot establish robustness to training randomness.

| T | Training contrasts | moe-sboed | moe-sboed-uniform | Full minus uniform |
|---|---|---|---|---|
| 15 | 8k | 8.9077 ± 0.0469 | 9.0717 ± 0.0468 | -0.1640 ± 0.0464 |
| 15 | 16k | 9.1015 ± 0.0482 | 9.1355 ± 0.0502 | -0.0340 ± 0.0414 |
| 30 | 8k | 11.5773 ± 0.0395 | 11.8886 ± 0.0377 | -0.3113 ± 0.0426 |
| 30 | 16k | 11.7363 ± 0.0384 | 11.9388 ± 0.0389 | -0.2024 ± 0.0460 |

| T | Method | 16k minus 8k | Paired case SE |
|---|---|---|---|
| 15 | full | +0.1938 | 0.0467 |
| 15 | uniform | +0.0638 | 0.0535 |
| 30 | full | +0.1591 | 0.0454 |
| 30 | uniform | +0.0502 | 0.0421 |

## Inference-only interventions

These rows reuse the full checkpoint. They force equal weights, shuffle routing between episodes, or use each individual inherited pathway. They measure reliance on the routing learned with that model.

| T | Contrasts | Forced uniform | Shuffled | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|---|---|
| 15 | 8k | 8.4071 | 8.5184 | 5.3134 | 5.7360 | 5.6370 | 7.3198 |
| 15 | 16k | 8.4828 | 8.7575 | 6.1463 | 4.3373 | 5.3929 | 7.1326 |
| 30 | 8k | 11.3627 | 11.4734 | 7.3665 | 8.6609 | 8.8107 | 8.2339 |
| 30 | 16k | 11.4716 | 11.6014 | 6.8672 | 8.3142 | 8.9198 | 8.8751 |

## Compute per fit

Each fit used one H100 80 GB. Preparation includes the disposable profile and setup. Training includes checkpointing and validation. CUDA-synchronized median latency uses batch one over 32 timed trials. The last decision excludes the response. Episode latency includes simulated responses. Throughput uses batch 16 and excludes scoring. CPU and host RSS cover the main training and evaluation process. GPU measurements are 15-second allocation samples.

| T | Contrasts | Method | Prep s | Train min | Last design ms | Episode ms | Episodes/s | Scoring s | CPU | RSS GiB | GPU | GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 8k | full | 16.5 | 29.59 | 0.43 | 7.40 | 631.3 | 14.1 | 98% | 1.13 | 34.1% | 9.22 |
| 15 | 8k | uniform | 9.4 | 22.81 | 0.36 | 6.28 | 751.8 | 13.8 | 98% | 1.11 | 35.5% | 8.87 |
| 15 | 16k | full | 9.4 | 26.42 | 0.42 | 7.25 | 680.5 | 13.8 | 98% | 1.13 | 44.8% | 9.81 |
| 15 | 16k | uniform | 12.4 | 22.86 | 0.35 | 6.29 | 750.1 | 13.8 | 98% | 1.11 | 42.9% | 9.46 |
| 30 | 8k | full | 10.4 | 51.95 | 0.44 | 14.80 | 341.1 | 27.5 | 99% | 1.15 | 43.0% | 11.73 |
| 30 | 8k | uniform | 11.4 | 48.87 | 0.37 | 12.84 | 352.0 | 28.5 | 99% | 1.10 | 34.5% | 10.70 |
| 30 | 16k | full | 10.4 | 51.97 | 0.44 | 14.62 | 341.9 | 27.3 | 99% | 1.11 | 50.3% | 12.33 |
| 30 | 16k | uniform | 10.4 | 44.39 | 0.36 | 12.50 | 382.6 | 27.0 | 99% | 1.13 | 46.1% | 11.17 |

The eight jobs used 5.23 H100-hours. The 14-second GPU pilot and prior development and preparation work are additional to these per-fit values. See [study record](SUBMISSION.md) and [raw results, checkpoint and evaluation hashes](summary.json).

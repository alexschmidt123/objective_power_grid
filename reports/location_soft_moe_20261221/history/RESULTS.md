# Location finding with the revised history encoder

All eight [seed 101 fits](SUBMISSION.md) completed 20,000 updates from scratch. The learned model reached 12.8020 nats at T=30 and 16k. Its matched uniform competitor scored 12.8229. Both improved over the previous architecture. Neither reached 13.

## Terminal sPCE in nats

The frozen 2,000-case bank uses one million prior contrasts and the positive truth once. T=15 uses its registered view. Uncertainties are case SEs, paired for differences. There is only one training seed. Scorer, bank and checkpoint hashes are in the [verified summary](summary.json).

| T | Training contrasts | moe-sboed | moe-sboed-uniform | Learned minus uniform |
|---|---|---|---|---|
| 15 | 8k | 10.4128 ± 0.0534 | 10.4525 ± 0.0517 | -0.0398 ± 0.0511 |
| 15 | 16k | 10.5447 ± 0.0522 | 10.5096 ± 0.0533 | 0.0351 ± 0.0492 |
| 30 | 8k | 12.4437 ± 0.0342 | 12.6539 ± 0.0328 | -0.2103 ± 0.0345 |
| 30 | 16k | 12.8020 ± 0.0313 | 12.8229 ± 0.0308 | -0.0208 ± 0.0343 |

## Change from the previous mean-pooled architecture

| T | Contrasts | Method | Previous | Revised | Paired change |
|---|---|---|---|---|---|
| 15 | 8k | full | 8.9077 | 10.4128 | 1.5051 ± 0.0613 |
| 15 | 8k | uniform | 9.0717 | 10.4525 | 1.3809 ± 0.0606 |
| 15 | 16k | full | 9.1015 | 10.5447 | 1.4432 ± 0.0607 |
| 15 | 16k | uniform | 9.1355 | 10.5096 | 1.3741 ± 0.0615 |
| 30 | 8k | full | 11.5773 | 12.4437 | 0.8664 ± 0.0485 |
| 30 | 8k | uniform | 11.8886 | 12.6539 | 0.7653 ± 0.0457 |
| 30 | 16k | full | 11.7363 | 12.8020 | 1.0657 ± 0.0452 |
| 30 | 16k | uniform | 11.9388 | 12.8229 | 0.8841 ± 0.0454 |

## Inference-only interventions

These use the learned checkpoint. At T=30 and 16k, forcing equal routing cost 0.3694 ± 0.0327 nats and shuffling across episodes cost 0.1506 ± 0.0253. The trained model uses its router. The independently trained uniform competitor still matched it within case uncertainty.

| T | Contrasts | Forced uniform | Shuffled | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|---|---|
| 15 | 8k | 10.1392 | 10.2645 | 7.3805 | 6.4353 | 6.8803 | 7.4281 |
| 15 | 16k | 10.1595 | 10.3224 | 6.4127 | 6.7154 | 6.9995 | 7.3918 |
| 30 | 8k | 12.0309 | 12.3610 | 9.3766 | 8.9945 | 9.5188 | 9.9938 |
| 30 | 16k | 12.4327 | 12.6515 | 9.9376 | 8.7879 | 8.8137 | 9.4174 |

## Computation on one NVIDIA H100 80 GB per job

Preparation includes a disposable profile and setup. Training includes validation and checkpoints. CUDA-synchronized medians use 32 batch-one trials. The last design excludes its observation. The episode includes all simulated responses. Throughput uses batch 16 without scoring. CPU and RSS refer to the main process. GPU use and peak memory are sampled every 15 seconds over the allocation, including separate controls.

| T | K | Method | Prep s | Train min | Last design ms | Episode ms | Episodes/s | Scoring s | CPU | RSS GiB | GPU | GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 15 | 8k | full | 13.5 | 29.97 | 0.53 | 8.61 | 615.4 | 14.0 | 98% | 1.24 | 40.5% | 9.98 |
| 15 | 8k | uniform | 11.4 | 25.37 | 0.48 | 8.01 | 669.8 | 13.8 | 98% | 1.12 | 39.0% | 9.56 |
| 15 | 16k | full | 9.2 | 27.80 | 0.51 | 8.45 | 636.0 | 13.6 | 98% | 1.14 | 50.1% | 10.57 |
| 15 | 16k | uniform | 12.5 | 27.32 | 0.49 | 8.11 | 650.2 | 14.0 | 98% | 1.15 | 42.1% | 10.15 |
| 30 | 8k | full | 11.4 | 53.99 | 0.51 | 16.96 | 323.6 | 27.2 | 99% | 1.26 | 54.4% | 15.19 |
| 30 | 8k | uniform | 22.5 | 52.07 | 0.49 | 16.16 | 332.8 | 27.7 | 98% | 1.24 | 46.4% | 13.47 |
| 30 | 16k | full | 12.4 | 54.14 | 0.51 | 16.95 | 326.8 | 27.1 | 99% | 1.27 | 59.5% | 15.66 |
| 30 | 16k | uniform | 11.4 | 49.76 | 0.48 | 16.03 | 344.0 | 27.1 | 99% | 1.25 | 53.9% | 13.94 |

The eight Slurm allocations used 5.59 H100-hours in total. Previous development, earlier fits, frozen diagnostic runs and CPU checks are separate costs. See [earlier runs](../paired/RESULTS.md) and [submission details](SUBMISSION.md).

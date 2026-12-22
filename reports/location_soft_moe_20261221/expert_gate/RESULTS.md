# Location finding at T=30, 16k training contrasts, seed 101

Both [new fits](SUBMISSION.md) finished 20,000 updates and all inference checks. Adaptive routing beat the separately trained stage-only control by 0.1136 ± 0.0354 nats. It trailed independently trained uniform by 0.1399 ± 0.0357 and the previous full Soft MoE by 0.1191 ± 0.0331. The [predeclared criterion](PROTOCOL.md) for beating both stage-only and uniform was unmet.

| Method | Terminal sPCE, nats ± case SE | Prep s | Train min | Final design ms | Episode ms | Episodes/s | Scoring s |
|---|---|---|---|---|---|---|---|
| Independently trained uniform, reused | 12.8229 ± 0.0308 | 11.4 | 49.76 | 0.48 | 16.03 | 344.0 | 27.1 |
| Previous full Soft MoE, reused | 12.8020 ± 0.0313 | 12.4 | 54.14 | 0.51 | 16.95 | 326.8 | 27.1 |
| Adaptive, job 51269565 | 12.6830 ± 0.0328 | 19.3 | 51.05 | 0.50 | 16.40 | 337.8 | 27.3 |
| Stage-only, job 51269566 | 12.5693 ± 0.0342 | 11.2 | 46.48 | 0.45 | 14.98 | 371.0 | 27.0 |

All values use the frozen 2,000 shared cases, one million evaluation contrasts and one positive truth in the denominator. Differences use paired case SEs. One training seed cannot establish robustness. The adaptive gate has 16,504 parameters versus 120 for stage-only. The learned policy led uniform by 0.1628 nats at step 5 but trailed by 0.2191 at step 10.

## Inference-only controls

Replacing the adaptive checkpoint's learned weights with averages at each step from 512 separate cases reduced terminal sPCE by 0.5902 ± 0.0353. Shuffling routing across cases cost 1.2991 ± 0.0430. Both interventions left the stage-only model unchanged. The adaptive checkpoint relies on history-dependent weights. Training with fixed uniform weights still gave the best point estimate.

| Checkpoint | Forced uniform | Step mean | Shuffled | E1 | E2 | E3 | E4 |
|---|---|---|---|---|---|---|---|
| Adaptive | 9.5429 | 12.0928 | 11.3838 | 6.3258 | 6.2859 | 5.4780 | 6.1184 |
| Stage-only | 12.5222 | 12.5693 | 12.5693 | 9.3643 | 7.7544 | 9.9051 | 9.5226 |

## Compute

Each new job used one H100 80 GB. Together they consumed 1.77 H100-hours including GPU checks, profiling, evaluation and controls. Preparation includes the disposable profile and setup. Training includes validation and checkpointing. Final design and complete simulated episode are CUDA-synchronized batch-one medians over 32 trials. Batch-16 throughput excludes scoring. Both processes averaged 98% CPU with peak host RSS of 1.26 and 1.25 GiB respectively. GPU usage sampled every 15 seconds averaged 50.6% and 54.1%, with sampled peaks of 13.88 and 13.86 GiB. [CPU tests and timeout](SUBMISSION.md) and [prior development and fits](../history/RESULTS.md) are additional costs. [Verified scores, hashes, timings and paired differences](summary.json).

# Sapelo2 submission record

Submitted 21 December 2026 at 01:00 Central time from ~/objective_power_grid. Slurm showed all four pending by priority at 01:03 Central. The scheduler accepted each job with the same batch script, SHA-256 `ecaaba2d6e372079e0235b5bf9fb6832625ac21e070309d245b9611d3487df5a`. The jobs have separate output paths and receipts.

| T | Method | Seed | Slurm job |
|---|---|---|---|
| 30 | moe-sboed | 101 | 51223568 |
| 30 | moe-sboed-uniform | 101 | 51223569 |
| 15 | moe-sboed | 101 | 51223570 |
| 15 | moe-sboed-uniform | 101 | 51223571 |

[Architecture, exact ablation and measurement boundaries](../../docs/moe_sboed/soft_moe_sequential.md)

## Implementation checks

Job 51223536 passed the CPU tests in 12 seconds. Full router gradient norms on the disposable small test were 0.37898 at T = 15 and 0.53008 at T = 30. The test checks directional derivatives, common initial weights, permutation behavior, prefix causality, optimizer effects, both softmax axes and synthetic feedback under order and feasibility constraints. Uniform has no router parameters. These checks give no estimate of the performance gain.

The earlier CPU checks were 51223099 (missing CLI argument, 1 s), 51223165 (superseded auxiliary-role design, 21 s), 51223281 (generated script syntax error, 3 s), 51223293 (role-free location pass, 13 s) and 51223410 (grid simulator requires CUDA, 12 s). All six checks together used 62 allocated CPU-seconds and no GPU. The current grid test exercises the policy interface and the actual feasibility function with the configured bounds. It does not instantiate the CUDA observer. Development time outside Slurm and historical method-selection costs have not been measured here.

## Reproducibility

Run from the project root. The Slurm scripts verify [inputs.sha256](inputs.sha256) for training and [checks.sha256](checks.sha256) for CPU checks. [prepare.py](prepare.py) requires the existing private archive `reports/shared_features_8k_replication_20261216/source.tar.gz` (SHA-256 `ae0c304f1b159b72ac03095b58d80de92c604d50f87bb64b016a6563c5be4794`). It creates an isolated runtime with the Soft MoE entry point, update and evaluation code. It leaves the historical source and checkout entry points unchanged. The Git branch contains the new source, manifests and launch scripts. It depends on the project archive and evaluation data.

| Frozen location input | SHA-256 |
|---|---|
| Bank | `52c0c614c4ee3b63d58ccda60714b38b00a2c0ca35564a428fe8cc2ce8d727c5` |
| Routing uniforms | `6e56f0a08fe4deeefd7f0977967dba9d2910a4a383f1acfbd1736db3f358033c` |
| Scorer | `64c67b6547c77f4823b487493ed0703efbd3f04d7308019e875d145505695f2f` |

The receipts in each T*_seed101_* directory identify the profile and training run directories on Sapelo2. The jobs call [collect.py](collect.py) to write summary.json and [controls.py](controls.py) to record latency, checkpoint replay, routing diagnostics and inference controls. A paired result requires both complete terminal evaluations. Check diagnostics separately because a training job can finish scoring before all inference controls finish. No trained checkpoint, timing comparison or terminal EIG was available at submission.

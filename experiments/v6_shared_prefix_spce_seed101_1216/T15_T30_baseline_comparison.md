# Location finding at T=15 and T=30

Seed 101 · LabPC results checked 2026-12-16T13:05:27-06:00.

## What shared-prefix training changes

“Shared” refers to the original shared-feature architecture. The router weights four expert feature vectors, adds them together, and passes the result to one decoder that chooses the next design. “Prefix” names the added training term. A prefix is the first k designs and observations of a simulated episode. Each training update uses a common intermediate step k for that batch. The design objective gives 90% weight to the final sPCE score and 10% to the score at k. For example, when T=15 and k=6, the optimizer receives credit for information collected by steps 6 and 15. Both scores reuse the same trajectory, 10,000 prior contrasts and cumulative likelihood calculation. Each interior step appears once per shuffled block of T−1 updates. The reported EIG is the full-horizon score.

[Detailed MoE architecture, router equations and training signals](ARCHITECTURE_T15_T30.md)

## Full-horizon expected information gain

Values are sPCE EIG in nats ± one evaluation-case Monte Carlo standard error. Each comparison within a horizon uses the same 2,000 truths, observation-noise draws, 1,000,000 prior contrasts, scorer and case order. T=15 takes the first 15 innovations of the frozen T=30 bank. The positive truth enters the denominator once. One training seed gives no estimate of training-seed variation. Random uses policy-randomness replicate 101.

| Policy | T=15 | T=30 |
| --- | --- | --- |
| moe-sboed, shared-prefix training | 10.4943 ± 0.0530 | 12.4671 ± 0.0370 |
| Shared-prefix checkpoint, uniform at inference | 10.4883 ± 0.0527 | 12.5325 ± 0.0364 |
| moe-sboed, original 10k training | 10.3676 ± 0.0530 | 12.4827 ± 0.0354 |
| Original 10k checkpoint, uniform at inference | 10.3832 ± 0.0530 | 12.5076 ± 0.0354 |
| vsOED | 10.0896 ± 0.0577 | 12.4427 ± 0.0421 |
| RL-sBOED | 8.8681 ± 0.0520 | 11.1916 ± 0.0415 |
| ScoreBED | 8.3327 ± 0.0555 | 10.9988 ± 0.0462 |
| DAD | 8.4144 ± 0.0495 | 10.3141 ± 0.0485 |
| Fixed design | 6.8082 ± 0.0406 | 8.8159 ± 0.0387 |
| Random design | 5.9920 ± 0.0465 | 8.2182 ± 0.0453 |

The external T=15 column uses the complete December 6 RTX 4090 native cohort. The T=30 column uses the canonical archived seed-101 checkpoints. “Fixed design” is a trained open-loop experimental design. Uniform routing gives each of four experts weight 0.25 when running the indicated MoE checkpoint.

## Paired differences on the same cases

Each row gives shared-prefix learned routing minus the named comparator. The standard error comes from the 2,000 within-case differences.

| Comparator | T=15 gain ± MCSE | T=30 gain ± MCSE |
| --- | --- | --- |
| Shared-prefix checkpoint, uniform at inference | +0.0060 ± 0.0156 | -0.0655 ± 0.0199 |
| moe-sboed, original 10k training | +0.1266 ± 0.0509 | -0.0157 ± 0.0410 |
| vsOED | +0.4047 ± 0.0667 | +0.0244 ± 0.0511 |
| RL-sBOED | +1.6261 ± 0.0623 | +1.2754 ± 0.0510 |
| ScoreBED | +2.1616 ± 0.0631 | +1.4683 ± 0.0537 |
| DAD | +2.0799 ± 0.0621 | +2.1530 ± 0.0564 |
| Fixed design | +3.6861 ± 0.0566 | +3.6512 ± 0.0487 |
| Random design | +4.5022 ± 0.0626 | +4.2489 ± 0.0549 |

## Inherited single pathways

Each row fixes the routing weights to one expert throughout a freshly rolled-out episode with the specified checkpoint. The checkpoint supplies the learned expert parameters and common decoder. These are inference ablations. The shared-prefix evaluation also replays uniform routing and checks all 2,000 full curves against the saved uniform evaluation to 1e−9.

| Inherited pathway | Shared-prefix T=15 | Shared-prefix T=30 | Original 10k T=15 | Original 10k T=30 |
| --- | --- | --- | --- | --- |
| moe-sboed-e1 | 9.1303 ± 0.0527 | 11.5997 ± 0.0427 | 8.4926 ± 0.0547 | 11.5189 ± 0.0453 |
| moe-sboed-e2 | 9.1572 ± 0.0517 | 11.4729 ± 0.0427 | 8.7480 ± 0.0530 | 11.0610 ± 0.0457 |
| moe-sboed-e3 | 9.3538 ± 0.0529 | 11.4112 ± 0.0460 | 9.2971 ± 0.0520 | 10.9422 ± 0.0478 |
| moe-sboed-e4 | 9.2742 ± 0.0522 | 11.2248 ± 0.0461 | 9.0457 ± 0.0524 | 11.0655 ± 0.0466 |

Mean learned expert weights in E1–E4 order.

| Horizon | E1 | E2 | E3 | E4 |
| --- | --- | --- | --- | --- |
| T=15 | 23.69% | 23.29% | 31.49% | 21.54% |
| T=30 | 26.03% | 25.50% | 23.50% | 24.97% |

## Archived controls and alternative checkpoint cohorts

The December 2 report uses separately trained T=15 H100 checkpoints. It gives DAD 8.2236 ± 0.0496, vsOED 10.1516 ± 0.0576, ScoreBED 8.3784 ± 0.0548, RL-sBOED 8.8571 ± 0.0528 and Random 5.9920 ± 0.0465. Both T=15 cohorts use the same evaluation bank. Their training schedules, devices and checkpoint identities should accompany any comparison.

The original shared-feature run with 8,000 training contrasts and the November registered policies provide additional references. November E1–E4 are inherited single pathways. The registered moe-sboed-uniform row used an independently trained fixed-uniform router policy. The December 16 launcher trained one learned checkpoint at each horizon and did not train an independent shared-prefix uniform policy.

| Archived checkpoint / intervention | T=15 | T=30 |
| --- | --- | --- |
| Original shared 8k, learned | 10.5919 ± 0.0532 | 12.5518 ± 0.0345 |
| Original shared 8k, same checkpoint uniform | 10.5541 ± 0.0534 | 12.5911 ± 0.0340 |
| Original shared 8k, independently trained moe-sboed-uniform | ≈10.3712 | ≈12.5942 |
| Original 10k, deterministic learned routing | 10.3854 ± 0.0529 | 12.5022 ± 0.0356 |
| Historical V2 learned | — | 12.9294 ± 0.0350 |
| Historical V2 uniform at inference | — | 12.9379 ± 0.0338 |
| November benchmark moe-sboed | — | 12.8995 ± 0.0361 |
| November benchmark moe-sboed-uniform | — | 12.8833 ± 0.0364 |
| November benchmark moe-sboed-e1 | — | 9.8879 ± 0.0597 |
| November benchmark moe-sboed-e2 | — | 11.5096 ± 0.0516 |
| November benchmark moe-sboed-e3 | — | 10.4143 ± 0.0559 |
| November benchmark moe-sboed-e4 | — | 11.3367 ± 0.0503 |

The two approximate 8k independently trained uniform means are inferred from the recorded learned means and the rounded paired differences in the [December 10 matched study](../../docs/moe_sboed/collaborative_soft_v6.md). Learned minus independently trained uniform was +0.2207 ± 0.0529 at T=15 and −0.0424 ± 0.0421 at T=30. Individual uniform case MCSEs were unavailable in that summary.

The November runs have distinct initialization and training lineages. Complete inherited preparation costs for those references are unavailable. The original 10k experiment also saved all 24 permutations of 0.4/0.3/0.2/0.1 in its [fixed-weight sweep](../v6_original_shared_train10k_seed101_1214/labpc_eval_1215/fixed_weight_comparison.csv).

## Compute and timing

Offline is the recorded training wall time. Rollout covers 2,000 full simulated episodes, with a batch size of 16 for December evaluations. Scoring is the subsequent likelihood calculation. Single-episode T=15 baseline latency uses a warmed batch of one. The standalone design-step latency is unavailable. The December shared-prefix and T=15 native timers synchronize CUDA. The T=30 archive reports total batched online rollout. Individual methods retain their recorded training schedules.

| T | Policy | Offline min | Rollout s | Scoring s | Episodes/s | One episode ms | Peak GPU GiB | CPU s | Sampled GPU busy % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 15 | moe-sboed, shared-prefix training | 259.27 | 1.48 | 14.79 | 1,354 | — | 6.56 | — | — |
| 15 | vsOED | 55.60 | 0.88 | 14.75 | 2,266 | 6.86 | 1.54 | 3,292.2 | 70.3 |
| 15 | RL-sBOED | 256.11 | 1.56 | 14.73 | 1,279 | 12.06 | 2.21 | 15,060.3 | 77.5 |
| 15 | ScoreBED | 50.48 | 0.85 | 14.80 | 2,353 | 6.48 | 0.06 | 17.2 | 67.9 |
| 15 | DAD | 84.49 | 0.70 | 14.74 | 2,844 | 5.49 | 4.94 | 5,083.8 | 98.4 |
| 15 | Fixed design | 61.16 | 0.57 | 14.74 | 3,532 | 4.34 | 4.52 | 3,683.3 | 98.2 |
| 15 | Random design | 0.00 | 0.64 | 14.79 | 3,141 | 4.91 | 0.05 | 16.7 | 0.0 |
| 30 | moe-sboed, shared-prefix training | 508.82 | 2.99 | 29.52 | 668 | — | 7.91 | — | — |
| 30 | vsOED | 113.59 | 3.05 | 28.87 | 657 | — | 0.06 | 32.1 | — |
| 30 | RL-sBOED | 457.38 | 4.54 | 28.81 | 441 | — | 0.06 | 33.5 | — |
| 30 | ScoreBED | 113.14 | 3.18 | 28.87 | 629 | — | 0.06 | 32.2 | — |
| 30 | DAD | 203.17 | 2.67 | 28.77 | 750 | — | 0.06 | 31.6 | — |
| 30 | Fixed design | 119.95 | 2.40 | 28.89 | 834 | — | 0.05 | 31.8 | — |
| 30 | Random design | 0.00 | 2.65 | 28.81 | 754 | — | 0.05 | 31.9 | — |

Shared-prefix peak GPU memory is allocated memory through training. T=15 external peak memory is process-wide. T=30 external memory and CPU observations in the table cover the saved evaluation jobs. T=15 external CPU spans the run. GPU utilization is the mean of available T=15 baseline device samples. Historical baseline training hardware at T=30 was reported as RTX 4090, with incomplete hardware receipts for individual checkpoints. T=15 used an RTX 4090 for the primary cohort and both new shared-prefix runs used an RTX 4090. Missing measurements are shown as dashes.

T=15 shared-prefix trained for 20,000 updates on 40 million episodes. Total charged time through both learned and uniform evaluation was 4.333 hours, including setup and profile. The additional fixed-uniform evaluation took 16.54 s. The model initialized fresh with no inherited checkpoints.

T=30 shared-prefix trained for 20,000 updates on 40 million episodes. Total charged time through both learned and uniform evaluation was 8.501 hours, including setup and profile. The additional fixed-uniform evaluation took 32.60 s. The model initialized fresh with no inherited checkpoints.

The additional E1–E4 diagnostic evaluations share the trained checkpoint and incur zero extra offline training. Their GPU evaluation time is in the inference_baselines results on LabPC. ScoreBED’s historical cost includes recorded restarts and selection. Archived timings for the 10k original checkpoints are incomplete here. Historical development campaigns and any unrecorded method-selection cost cannot be inferred from these per-run times.

## Evaluation identities and records

Full SHA-256 digests for the canonical bank and scorer are shown below. T=15 uses a derived noise view. All main-table baseline statistics were recomputed from saved case scores and checked against their receipts with absolute tolerance 1e−9. The archived T=30 vsOED and DAD vectors also match the historical reference vectors within 1e−9.

| Item | SHA-256 |
| --- | --- |
| Bank | 52c0c614c4ee3b63d58ccda60714b38b00a2c0ca35564a428fe8cc2ce8d727c5 |
| T=15 view | f50a64e4c16211856e1c2cd5140d4739548b06820a029d04800d41bc15cd3b63 |
| Scorer | 64c67b6547c77f4823b487493ed0703efbd3f04d7308019e875d145505695f2f |
| Reference routing uniforms | 6e56f0a08fe4deeefd7f0977967dba9d2910a4a383f1acfbd1736db3f358033c |

| Checkpoint | T=15 SHA-256 | T=30 SHA-256 |
| --- | --- | --- |
| moe-sboed, shared-prefix training | e28becece3cbd197e5375831fa928e82e46168f954dd77fb0a27256df66cf31b | 52ad96734473b3a8ba495ca8dadd2f07ca0989ec81e3f6e71899c205090d1a08 |
| moe-sboed, original 10k training | e143d3efec5e736eff807b3a1afea3824d8aa9eefd16e257c5bc12798a7d7e51 | eef59c72986fd23640b8ad43ef686a751ab103f3a8dda5ed6c759ea65ae5f4a8 |
| vsOED | 6e6af1845b28f468d9f92f18d7260fd918f81d9e60957932e793397fd2fa6ddb | 68035f5da5b4bef7597d7434ed2db9ce95b56d4f6f39371f4acd23f3752b05bb |
| RL-sBOED | 019b6b1300891dd77bd517c176eb2611a7e5fff373794ee071e60c990010a78d | 193b78ce8e85f3c5e30ad3b221f9d8ba341d21c0d6ee07f3a5f37ca8b9eda5f7 |
| ScoreBED | 008f66b32e0cc9b1e0fbdcf190da5097797aae5ef61b4c08411538ecc536e7b3 | b2145c7b0689d85ea78a078732ca64be6b56c08545019cfc9125dc7a6242a202 |
| DAD | 29efe3ed47d36f55912da251066f8fffcd2249c34973d84023164c6203ccff99 | c1be0b5eda13330e5a463b853bff5e3742d75eab4d765676b3ddac3bd21cf3b7 |
| Fixed design | 8265bdb588efed2c22ab97132e886748d610ee4c3167205d4e008b858f94fda8 | 4c259a84429abe1860deb6d046645db4dae531e9ebe3d3879084d8c4120cf2bb |
| Random design | — | — |

LabPC paths relative to ~/Documents/objective_power_grid/experiments

- `v6_shared_prefix_spce_seed101_1216/T{15,30}/full-run`
- `v6_shared_prefix_spce_seed101_1216/inference_baselines/T{15,30}/results.json`
- `v6_original_shared_train10k_seed101_1214/labpc_eval_1215/paired{15,30}/result.json`
- `location_finding/t15_native_rtx4090_seed101_20261206/results_all_six.json`
- `location_finding/moe_sboed_location_benchmark_20261115/external_evaluations`
- `location_finding/moe_sboed_v4_expert_audit_20261118/{Fixed,Random}/seed101`

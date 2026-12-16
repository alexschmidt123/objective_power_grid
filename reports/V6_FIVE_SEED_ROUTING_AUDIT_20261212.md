# Location-finding V6 routing audit, seeds 101–105

The learned policy averaged 12.4975 nats at T=30. Independently trained uniform averaged 12.5097. The paired difference is −0.0122 ± 0.0477 nats across five training seeds (mean ± seed SE). At T=15 the corresponding difference is −0.0151 ± 0.0900. These estimates use a shared development bank.

## Where the learned–uniform gap emerged

All differences are calculated from the 2,000 matched frozen case scores. The early column is cumulative through step 10 or 20. The late column is the difference in information acquired over the remaining five or ten steps. The rows show nats ± evaluation-case MCSE conditional on seed. The early and late differences add to the final difference before rounding.

| T | Seed | Early gap | Late incremental gap | Final gap |
|---:|---:|---:|---:|---:|
| 15 | 101 | +0.1069 ± 0.0442 | +0.1020 ± 0.0433 | +0.2088 ± 0.0520 |
| 15 | 102 | +0.1848 ± 0.0471 | -0.1459 ± 0.0438 | +0.0389 ± 0.0579 |
| 15 | 103 | -0.1628 ± 0.0600 | -0.1450 ± 0.0510 | -0.3078 ± 0.0606 |
| 15 | 104 | -0.0031 ± 0.0548 | -0.1120 ± 0.0477 | -0.1151 ± 0.0587 |
| 15 | 105 | +0.0190 ± 0.0542 | +0.0808 ± 0.0489 | +0.0998 ± 0.0582 |
| 30 | 101 | +0.3580 ± 0.0501 | -0.2653 ± 0.0468 | +0.0926 ± 0.0403 |
| 30 | 102 | -0.3015 ± 0.0543 | +0.3404 ± 0.0557 | +0.0389 ± 0.0436 |
| 30 | 103 | -0.2544 ± 0.0544 | +0.1573 ± 0.0508 | -0.0971 ± 0.0435 |
| 30 | 104 | +0.2284 ± 0.0566 | -0.1708 ± 0.0555 | +0.0577 ± 0.0448 |
| 30 | 105 | -0.2963 ± 0.0556 | +0.1431 ± 0.0515 | -0.1533 ± 0.0436 |

## What changing the router actually did

The audit reconstructed each deployed trajectory on the original 2,000 cases and retained the observed history at each decision. All 10 learned checkpoints reproduced their recorded gate weights to within 3 × 10⁻¹⁴ absolute error. At each late decision, the audit decoded the action with one router input or term changed. These are physical one-step distances in the benchmark square [−4,4]². No parameter was updated and none of the alternative actions was executed.

**History-specific movement** replaces each case’s Gaussian mean logits with the mean across all cases at that step, preserving its own exploration draw and all expert features. **Noise movement** removes only the exploration draw. **Quadratic movement** removes only the quadratic logit term and preserves the draw. Each distance compares with the actual deployed action on that same history. These are separate interventions; their distances need not add. The probe span is the maximum separation of the four feasible designs produced by favoring each expert in turn. All movement columns are medians over cases and late steps. The favorite is determined from mean logits before adding deployment noise; all four experts remain active.

| T | Seed | History-specific movement | Noise movement | Quadratic movement | Probe span | Most frequently favored expert (share) |
|---:|---:|---:|---:|---:|---:|---|
| 15 | 101 | 0.0024 | 0.0136 | 0.0000083 | 0.1203 | E3 (76.47%) |
| 15 | 102 | 0.0019 | 0.0117 | 0.0000021 | 0.1011 | E1 (62.07%) |
| 15 | 103 | 0.0039 | 0.0112 | 0.0000045 | 0.0926 | E3 (92.16%) |
| 15 | 104 | 0.0016 | 0.0113 | 0.0000065 | 0.0997 | E1 (57.70%) |
| 15 | 105 | 0.0050 | 0.0167 | 0.0000178 | 0.1513 | E1 (49.67%) |
| 30 | 101 | 0.0018 | 0.0177 | 0.0000041 | 0.1504 | E1 (54.38%) |
| 30 | 102 | 0.0031 | 0.0168 | 0.0000070 | 0.1515 | E1 (100.00%) |
| 30 | 103 | 0.0050 | 0.0209 | 0.0000077 | 0.1779 | E1 (99.88%) |
| 30 | 104 | 0.0036 | 0.0187 | 0.0000117 | 0.1658 | E3 (76.20%) |
| 30 | 105 | 0.0059 | 0.0167 | 0.0000302 | 0.1447 | E3 (99.97%) |

E1 is the source-occupancy expert, E2 predictive discrimination, E3 joint geometry, and E4 future-information prediction. A dominant expert rank measures preference and does not imply one-hot routing. At T=30 the median largest noise-free soft weight ranged from 0.257 to 0.358.

## Training saturation and coverage of the two sources

Training saturation is the mean fraction of episodes with greater than 99% probability on the true particle among 8,001 candidates, on logged updates 19,025–20,000. Evaluation saturation uses the identical threshold with 1,000,001 candidates on the canonical bank. In the direct design gradient, differentiation of the terminal score with respect to the aggregate log negative-to-true odds gives −(1 − true-particle mass). This explains why additional refinement can have little effect on the training score even while designs can still differ under the larger evaluator. The statistic alone does not identify the cause of any learned–uniform difference.

Coverage is the distance from the worse-covered true source to its closest measurement over the full episode. Near and far quartiles are computed separately for each learned policy after evaluation. Truth is used for analysis only. Correlation pairs the learned–uniform difference in coverage with the learned–uniform difference in terminal score on the same case. These associations can also reflect case difficulty; they do not establish a causal reward for approaching either source.

| T | Seed | Train saturated learned / uniform | Eval saturated learned / uniform | Learned EIG, near / far quartile | Correlation, change in distance vs EIG |
|---:|---:|---:|---:|---:|---:|
| 15 | 101 | 48.5% / 45.6% | 2.8% / 1.4% | 12.36 / 9.04 | -0.42 |
| 15 | 102 | 47.8% / 47.4% | 2.4% / 1.8% | 12.39 / 9.04 | -0.49 |
| 15 | 103 | 38.9% / 45.4% | 1.7% / 1.5% | 12.05 / 8.69 | -0.49 |
| 15 | 104 | 44.9% / 47.6% | 1.8% / 2.6% | 12.01 / 8.97 | -0.46 |
| 15 | 105 | 47.6% / 44.3% | 2.4% / 1.4% | 12.08 / 9.29 | -0.44 |
| 30 | 101 | 87.8% / 88.6% | 13.5% / 12.7% | 13.30 / 11.51 | -0.43 |
| 30 | 102 | 85.9% / 87.0% | 12.4% / 8.1% | 13.32 / 11.58 | -0.40 |
| 30 | 103 | 86.1% / 87.0% | 12.6% / 13.3% | 13.31 / 11.57 | -0.46 |
| 30 | 104 | 87.8% / 87.0% | 12.6% / 13.7% | 13.22 / 11.65 | -0.43 |
| 30 | 105 | 86.4% / 88.1% | 12.6% / 15.1% | 13.19 / 11.32 | -0.44 |

## Provenance and limits

Campaign: Sapelo2 `v6_quadratic_routing_spce_seeds101_105_1211`. The audit checked all 20 identities, completed 20,000-update statuses, uniform weights, saved terminal scores/MCSEs, and common frozen evaluation protocol within each horizon. One-step redecoding took place offline on CPU. Analysis used the saved final checkpoints, canonical curves, recorded gates, training logs, and canonical truth/noise arrays.

The final gap compares two independently trained policies. The saved results do not isolate the causal full-horizon cost of routing on fixed experts or the training effect of adding the quadratic term. A discriminating future check would keep each learned checkpoint fixed and compare its deployed router with stage-average mean logits under identical case-indexed deployment noise, regenerating every adaptive suffix. Such a check would address history dependence specifically.

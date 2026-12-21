# Why adaptive routing has not beaten independently trained uniform

Location finding, revised history encoder, seed 101 • December 21, 2026

**The router learns useful output weights, but most of the benefit of those weights survives when they depend only on the decision step.** The four experts receive nearly identical input summaries. They produce distinct features. The code passes gradients through both routing operations. There is no evidence of one-expert collapse or an inactive optimizer.

## What changed in terminal EIG

[Primary results and compute](RESULTS.md) use terminal sPCE in nats on the frozen 2,000 cases, one million prior contrasts and the true draw once. The two methods have separate fits. Differences below are learned minus independently trained uniform, with paired case SEs. They condition on the seed and bank. They do not measure training-seed variation.

| Horizon | Training contrasts | Learned | Uniform | Difference |
|---|---|---|---|---|
| 15 | 8k | 10.4128 | 10.4525 | −0.0398 ± 0.0511 |
| 15 | 16k | 10.5447 | 10.5096 | +0.0351 ± 0.0492 |
| 30 | 8k | 12.4437 | 12.6539 | −0.2103 ± 0.0345 |
| 30 | 16k | 12.8020 | 12.8229 | −0.0208 ± 0.0343 |

Only the T=30 8k deficit is clear relative to case uncertainty. At 16k the approximate 95% paired interval is −0.088 to +0.046 nats. Forcing equal routing in the trained 16k full model cost 0.3694 ± 0.0327. Shuffling across episodes cost 0.1506 ± 0.0253. Both disrupt a checkpoint that learned to rely on its weights. The independent uniform encoder, experts and decoder learned under equal weights throughout training.

## Which routing operation matters?

I held the T=30 checkpoints fixed, changed one routing operation at a time, and replayed the complete policy so decisions affected later observations. The rows below are **intervention minus unchanged learned checkpoint**, using 512 fresh paired cases and a new bank of one million prior contrasts. Fixed schedules are averages at each step over 512 separate calibration cases. Each untouched component still responds to its own resulting history. Uncertainties are paired case SEs.

| Frozen intervention | 8k change | 16k change |
|---|---|---|
| Equal history dispatch to each expert | +0.0010 ± 0.0149 | +0.0172 ± 0.0128 |
| Give all experts the same learned average dispatch within each case | +0.0188 ± 0.0148 | +0.0110 ± 0.0145 |
| Use fixed dispatch per step | +0.0133 ± 0.0108 | +0.0068 ± 0.0051 |
| Use fixed output weights per step | −0.0695 ± 0.0427 | −0.0373 ± 0.0402 |
| Fix both routing operations per step | −0.0723 ± 0.0417 | −0.0459 ± 0.0400 |
| Make all four output weights 0.25 | −0.3657 ± 0.0638 | −0.3265 ± 0.0594 |
| Make both routing operations uniform | −0.3641 ± 0.0661 | −0.3450 ± 0.0589 |

A wrong case's routing can hurt more than a fixed schedule because shuffling introduces fluctuations inappropriate for the receiving case. The shuffle and fixed-schedule tests used different banks. The fixed-schedule comparison is the direct test of extra case-specific value within this checkpoint. It cannot predict performance after retraining with fixed schedules.

The supplementary independent uniform comparison on these same fresh cases was −0.1708 ± 0.0647 at 8k and +0.0913 ± 0.0670 at 16k, expressed as learned minus uniform. The sign at 16k changes across banks. The frozen primary result remains the reported benchmark.

## Why the input summaries barely change

The [policy](../../../src/research/moe_sboed/v6/history_soft_moe.py) computes each expert input as the full current history encoding plus a correction from earlier prefix encodings. The correction is the sum of each prefix encoding times its dispatch weight minus the uniform weight. This preserves the strong current representation under equal dispatch, but it leaves little room for distinct inputs when dispatch is close to uniform.

Across decisions 2–30 at 16k, dispatch was only 0.0238 total variation from uniform. The correction averaged 1.06% of the current representation's norm. Mean pairwise input cosine was 0.99989 versus 0.138 for the output features. On identical prefixes, replacing dispatch with its step average moved the two-dimensional design by 0.0026 on average. Replacing output weights with their step averages moved it by 0.0502. These observations explain why input routing has little leverage at inference.

At 16k the weights ranged from 0.150 to 0.454 across all 60,000 primary decisions. Decomposing mean squared deviation from 0.25 gives 22.0% from overall expert preferences, 57.1% from changes in step averages and 20.9% from differences among cases at the same step. The corresponding 8k shares were 1.4%, 76.4% and 22.2%. These are shares of weight variation, not shares of EIG.

## What the optimizer sees

The two softmax operations share one matrix. On fresh training-distribution draws I separated the two derivatives at the same forward values and checked that they summed to the actual matrix gradient. Each episode uses its own 8k or 16k contrasts. The ratio is the RMS of per-case output-weight gradient norms divided by the RMS of input-dispatch gradient norms.

| T=30 | Initial ratio | Final ratio | Share of final summed gradient norms from 10 largest cases out of 512 | Final logged fraction with true-particle mass above 99% |
|---|---|---|---|---|
| 8k | 36.0× | 7.5× | 70.1% | 88.0% |
| 16k | 40.1× | 6.6× | 67.2% | 84.7% |

The final column averages the last 40 logged training batches. Near saturation the training bound often has little sensitivity to additional EIG. The independent uniform arms also saturated at 88.8% and 85.4%, so this alone cannot explain their relative advantage. Raw gradients do not give the size of Adam updates. The two gradient components were nearly orthogonal on average at the final checkpoint. These checks support unequal learning signals and concentrated gradients. They do not establish that the two paths fight one another or prove the cause of the optimization gap.

## Where the learned policy loses its early advantage

| T=30 | Gap after 5 | Extra gain on decisions 6–10 | Gap after 10 | Gap after 15 | Gap after 30 |
|---|---|---|---|---|---|
| 8k | +0.0775 | −0.4453 ± 0.0335 | −0.3678 | −0.4231 | −0.2103 |
| 16k | +0.2337 | −0.2555 ± 0.0390 | −0.0218 | −0.0048 | −0.0208 |

These are descriptive differences between complete policies. Their histories already differ by step 5. The window identifies where to investigate on independent development data. It cannot attribute the loss to the router alone. At T=15 and 16k, the gap instead improves over decisions 6–10. See the [step-level scores and weights](routing_by_step.csv).

## Next discriminating experiment

Keep the same encoder, experts, decoder, schedule and terminal objective. Compare a separately trained step-only output gate with a history-dependent output gate, both using uniform dispatch. Match initialization and training draws across seeds. Keep the independently trained uniform and full Soft MoE references. The step-only gate tests whether reacting to observations gives extra value beyond learning a schedule. The output-only variants are ablations of the full Soft MoE. No training was launched for this diagnosis.

## Reproducibility and cost

[Checkpoint and protocol hashes](summary.json) were checked on Sapelo2. The [intervention script](route_effects.py) uses seed 489224 and checks two scores per arm against the frozen likelihood within 1e−9. The [gradient script](route_gradients.py) uses seed 781608. The [summary checks](summarize_routing.py) reproduce the numerical comparisons. No checkpoints were saved or modified. The new probes used CPU only. Times cover each Python process, including inference or gradients, with no separate online latency inferred.

| Check | Job and measurements | Allocated cores | Elapsed process seconds | CPU | Peak RSS KiB |
|---|---|---|---|---|---|
| 8k interventions | [51261980](route_effects_51261980.json) | 12 | 133.42 | 818% | 1,122,908 |
| 16k interventions | [51261979](route_effects_51261979.json) | 12 | 154.03 | 761% | 1,127,368 |
| 8k gradients | [51262068](route_gradients_51262068.json) | 6 | 31.17 | 503% | 1,180,036 |
| 16k gradients | [51262067](route_gradients_51262067.json) | 6 | 47.61 | 538% | 1,761,108 |
